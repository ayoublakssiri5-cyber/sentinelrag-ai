"""Audit en lecture seule des checkpoints du pilote LoRA (notebook 07).

Ce module n'importe que la bibliothèque standard, numpy, torch et safetensors : son code source est
recopié tel quel dans le notebook 07, qui n'a donc besoin d'aucun fichier du projet sur Drive. Les
mêmes fonctions sont testées en local (``tests/test_module2_audit.py``).

Aucune fonction n'écrit dans les dossiers audités : les fichiers sont ouverts en lecture (``rb``),
les tenseurs chargés sur CPU. Chaque contrôle renvoie un statut ``ok``, ``avertissement`` ou ``échec``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any

OK, WARN, FAIL = "ok", "avertissement", "échec"
_DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
_LORA_KEY = re.compile(r"layers\.(\d+)\..*?\.(\w+_proj)\.lora_([AB])\.weight$")
TEMP_NAMES = ("last.tmp", "last.old")


def check(cid: str, status: str, detail: Any, **extra: Any) -> dict[str, Any]:
    return {"id": cid, "statut": status, "detail": detail, **extra}


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def inventory(directory: Path) -> list[dict[str, Any]]:
    """Fichiers d'un dossier (récursif) : chemin relatif, taille, SHA-256."""
    return [{"fichier": f.relative_to(directory).as_posix(), "octets": f.stat().st_size, "sha256": sha256_file(f)}
            for f in sorted(directory.rglob("*")) if f.is_file()]


def snapshot(directory: Path, exclude: Path | None = None) -> dict[str, tuple[int, int]]:
    """Taille et date de modification de chaque fichier, pour vérifier qu'aucun n'a changé."""
    out = {}
    for f in sorted(directory.rglob("*")):
        if f.is_file() and not (exclude is not None and exclude in f.parents):
            st = f.stat()
            out[f.relative_to(directory).as_posix()] = (st.st_size, st.st_mtime_ns)
    return out


def safetensors_header(path: Path) -> dict[str, Any]:
    """Lit et valide l'en-tête safetensors sans charger les tenseurs.

    Vérifie que les plages d'octets des tenseurs sont contiguës, cohérentes avec forme × type et qu'elles
    couvrent exactement le fichier : un fichier tronqué ou corrompu est détecté ici.
    """
    size = path.stat().st_size
    issues: list[str] = []
    if size < 8:
        return {"ok": False, "issues": [f"fichier trop court ({size} octets)"]}
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if n <= 0 or 8 + n > size:
            return {"ok": False, "issues": [f"longueur d'en-tête invalide ({n}) pour un fichier de {size} octets"]}
        try:
            header = json.loads(f.read(n))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            return {"ok": False, "issues": [f"en-tête JSON illisible : {e}"]}
    header.pop("__metadata__", None)
    spans, dtypes, numel = [], {}, 0
    for name, t in header.items():
        a, b = t["data_offsets"]
        k = math.prod(t["shape"])
        numel += k
        dtypes[t["dtype"]] = dtypes.get(t["dtype"], 0) + 1
        if t["dtype"] not in _DTYPE_BYTES:
            issues.append(f"{name} : type inconnu {t['dtype']}")
        elif b - a != k * _DTYPE_BYTES[t["dtype"]]:
            issues.append(f"{name} : {b - a} octets pour la forme {t['shape']} en {t['dtype']}")
        spans.append((a, b))
    spans.sort()
    pos = 0
    for a, b in spans:
        if a != pos:
            issues.append(f"plages non contiguës à l'octet {pos} (suivante : {a})")
            break
        pos = b
    if 8 + n + pos != size:
        issues.append(f"données : {pos} octets déclarés, {size - 8 - n} présents (fichier tronqué ou rallongé)")
    return {"ok": not issues, "issues": issues, "n_tenseurs": len(header), "types": dtypes, "n_elements": numel,
            "octets": size}


def load_tensors(path: Path) -> dict[str, Any]:
    from safetensors.torch import load_file

    return load_file(str(path), device="cpu")


def tensor_integrity(tensors: dict[str, Any], rank: int, target_modules: list[str]) -> dict[str, Any]:
    """Valeurs finies, rang LoRA, couverture des couches × modules cibles, matrices B non nulles."""
    import torch

    issues, warnings, layers = [], [], {}
    nonfinite = {k: int((~torch.isfinite(v.float())).sum()) for k, v in tensors.items()}
    for k, v in nonfinite.items():
        if v:
            issues.append(f"{k} : {v} valeurs non finies")
    for k, t in tensors.items():
        m = _LORA_KEY.search(k)
        if not m:
            warnings.append(f"clé hors schéma LoRA : {k}")
            continue
        layer, module, ab = int(m.group(1)), m.group(2), m.group(3)
        layers.setdefault(layer, set()).add((module, ab))
        if t.dim() != 2 or (t.shape[0] if ab == "A" else t.shape[1]) != rank:
            issues.append(f"{k} : forme {tuple(t.shape)} incompatible avec r = {rank}")
        if ab == "B" and float(t.float().abs().max()) == 0.0:
            warnings.append(f"{k} : matrice B entièrement nulle (adaptateur non entraîné ?)")
    expected = {(mod, ab) for mod in target_modules for ab in "AB"}
    incomplete = {layer: sorted(expected - got) for layer, got in layers.items() if got != expected}
    if incomplete:
        issues.append(f"couches incomplètes : {dict(list(incomplete.items())[:3])}")
    if layers and sorted(layers) != list(range(len(layers))):
        issues.append(f"numéros de couches non contigus : {sorted(layers)[:5]}…")
    return {"ok": not issues, "issues": issues, "avertissements": warnings[:10], "n_couches": len(layers),
            "n_tenseurs": len(tensors), "n_parametres": int(sum(t.numel() for t in tensors.values())),
            "norme_totale": float(math.sqrt(sum(float(t.float().pow(2).sum()) for t in tensors.values())))}


def compare_tensors(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Compare deux jeux de tenseurs : mêmes clés, formes, types, et écart maximal des valeurs."""
    import torch

    if set(a) != set(b):
        return {"identiques": False, "memes_cles": False, "cles_seulement_a": sorted(set(a) - set(b))[:5],
                "cles_seulement_b": sorted(set(b) - set(a))[:5]}
    max_diff, n_diff, mismatch = 0.0, 0, []
    for k in a:
        if a[k].shape != b[k].shape or a[k].dtype != b[k].dtype:
            mismatch.append(k)
            continue
        if not torch.equal(a[k], b[k]):
            n_diff += 1
            max_diff = max(max_diff, float((a[k].float() - b[k].float()).abs().max()))
    return {"identiques": not mismatch and n_diff == 0, "memes_cles": True, "formes_ou_types_differents": mismatch[:5],
            "tenseurs_differents": n_diff, "ecart_max": max_diff}


def compare_adapter_config(cfg: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    """Écarts entre ``adapter_config.json`` et la configuration LoRA attendue (liste vide si conforme)."""
    diffs = []
    pairs = {"r": "r", "lora_alpha": "alpha", "lora_dropout": "dropout"}
    for key, ek in pairs.items():
        if not math.isclose(float(cfg.get(key, float("nan"))), float(expected["lora"][ek]), rel_tol=1e-9):
            diffs.append(f"{key} = {cfg.get(key)} (attendu {expected['lora'][ek]})")
    if sorted(cfg.get("target_modules") or []) != sorted(expected["lora"]["target_modules"]):
        diffs.append(f"target_modules = {cfg.get('target_modules')}")
    if cfg.get("base_model_name_or_path") != expected["model_name"]:
        diffs.append(f"base_model_name_or_path = {cfg.get('base_model_name_or_path')} (attendu {expected['model_name']})")
    if (cfg.get("revision") or expected["model_revision"]) != expected["model_revision"]:
        diffs.append(f"revision = {cfg.get('revision')} (attendu {expected['model_revision']})")
    return diffs


def find_project(drive: Path, max_depth: int = 3) -> list[Path]:
    """Dossiers ``SentinelRAG-AI`` contenant ``outputs/module2/pilot``, à la racine puis plus bas."""
    root = drive / "SentinelRAG-AI"
    found = [root] if (root / "outputs" / "module2" / "pilot").is_dir() else []
    if found:
        return found
    for depth in range(1, max_depth + 1):
        for p in drive.glob("/".join(["*"] * depth) + "/SentinelRAG-AI"):
            if (p / "outputs" / "module2" / "pilot").is_dir():
                found.append(p)
    return found


def find_pilot_dirs(pilot_root: Path, model_short: str, precision: str, seed: int) -> list[Path]:
    """Dossiers de pilote correspondant au modèle, à la précision et à la graine (hors vérification locale)."""
    pat = re.compile(rf"^{re.escape(model_short)}_lora_{precision}_lr[0-9.e+-]+_seed{seed}$")
    return sorted(p for p in pilot_root.iterdir() if p.is_dir() and pat.match(p.name))


def audit_checkpoint(cdir: Path, expected: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Contrôle un dossier ``epoch_k`` ou ``last`` ; renvoie le résultat et les tenseurs chargés."""
    res: dict[str, Any] = {"dossier": cdir.name, "present": cdir.is_dir()}
    if not cdir.is_dir():
        res["checks"] = [check(f"{cdir.name}.present", FAIL, "dossier absent")]
        return res, None
    res["fichiers"] = inventory(cdir)
    checks = [check(f"{cdir.name}.present", OK, f"{len(res['fichiers'])} fichiers")]
    st, cf = cdir / "adapter_model.safetensors", cdir / "adapter_config.json"
    tensors = None
    if not st.exists():
        checks.append(check(f"{cdir.name}.safetensors", FAIL, "adapter_model.safetensors absent"))
    else:
        hdr = safetensors_header(st)
        res["entete"] = hdr
        checks.append(check(f"{cdir.name}.entete_safetensors", OK if hdr["ok"] else FAIL,
                            "en-tête et plages d'octets cohérents" if hdr["ok"] else hdr["issues"]))
        if hdr["ok"]:
            tensors = load_tensors(st)
            integ = tensor_integrity(tensors, expected["lora"]["r"], expected["lora"]["target_modules"])
            res["integrite"] = integ
            checks.append(check(f"{cdir.name}.tenseurs", OK if integ["ok"] else FAIL,
                                f"{integ['n_tenseurs']} tenseurs finis, {integ['n_couches']} couches complètes"
                                if integ["ok"] else integ["issues"]))
            if integ["avertissements"]:
                checks.append(check(f"{cdir.name}.tenseurs_avertissements", WARN, integ["avertissements"]))
            exp_n = expected.get("trainable_parameters")
            if exp_n is not None:
                checks.append(check(f"{cdir.name}.nombre_parametres", OK if integ["n_parametres"] == exp_n else FAIL,
                                    f"{integ['n_parametres']} paramètres (rapport du pilote : {exp_n})"))
            exp_l = expected.get("n_layers")
            if exp_l is not None and integ["n_couches"] != exp_l:
                checks.append(check(f"{cdir.name}.nombre_couches", FAIL, f"{integ['n_couches']} couches, attendu {exp_l}"))
    if not cf.exists():
        checks.append(check(f"{cdir.name}.adapter_config", FAIL, "adapter_config.json absent"))
    else:
        try:
            diffs = compare_adapter_config(json.loads(cf.read_text(encoding="utf-8")), expected)
            checks.append(check(f"{cdir.name}.adapter_config", OK if not diffs else FAIL,
                                "conforme à configs/module2_llm.yaml → lora" if not diffs else diffs))
        except json.JSONDecodeError as e:
            checks.append(check(f"{cdir.name}.adapter_config", FAIL, f"JSON illisible : {e}"))
    res["checks"] = checks
    return res, tensors


def audit_resume_state(adapter_dir: Path, expected: dict[str, Any]) -> list[dict[str, Any]]:
    """État de reprise : ``last/progress.json``, ``last/training_state.pt`` et fichiers temporaires."""
    import torch

    checks, last = [], adapter_dir / "last"
    temps = [n for n in TEMP_NAMES if (adapter_dir / n).exists()]
    stray = [f.relative_to(adapter_dir).as_posix() for f in adapter_dir.rglob("*")
             if f.name.endswith((".tmp", ".partial", ".incomplete")) or f.name.startswith(".~")]
    checks.append(check("reprise.fichiers_temporaires", OK if not temps and not stray else WARN,
                        "aucun last.tmp, last.old ni fichier partiel" if not temps and not stray else
                        {"dossiers": temps, "fichiers": stray[:10],
                         "lecture": "sauvegarde interrompue : last/ reste la référence s'il est complet ; rien n'est supprimé"}))
    exp = expected["training"]
    prog_file = last / "progress.json"
    if not prog_file.exists():
        checks.append(check("reprise.progress", FAIL, "last/progress.json absent"))
    else:
        prog = json.loads(prog_file.read_text(encoding="utf-8"))
        ok = prog == {"epoch": exp["epochs"], "global_step": exp["global_step"], "finished": True}
        checks.append(check("reprise.progress", OK if ok else FAIL, prog))
    st_file = last / "training_state.pt"
    if not st_file.exists():
        checks.append(check("reprise.training_state", FAIL, "last/training_state.pt absent"))
        return checks
    try:
        st = torch.load(st_file, map_location="cpu", weights_only=False)
    except Exception as e:  # noqa: BLE001 - fichier corrompu
        checks.append(check("reprise.training_state", FAIL, f"illisible : {type(e).__name__}: {e}"))
        return checks
    got = {k: st.get(k) for k in ("epoch", "global_step", "skipped_steps", "finished")}
    want = {"epoch": exp["epochs"], "global_step": exp["global_step"], "skipped_steps": exp["skipped_steps"],
            "finished": True}
    checks.append(check("reprise.training_state", OK if got == want else FAIL, {"lu": got, "attendu": want}))
    missing = [k for k in ("optimizer", "scheduler", "scaler", "loader_rng", "rng", "history") if k not in st]
    checks.append(check("reprise.etat_complet", OK if not missing else FAIL,
                        "optimiseur, scheduler, GradScaler, graines et historique présents" if not missing
                        else f"clés absentes : {missing}"))
    hist = st.get("history") or []
    keys = ("epoch", "steps", "val_nll", "val_f1_injection")
    same = len(hist) == len(exp["history"]) and all(
        all(isinstance(h.get(k), (int, float)) and math.isclose(h[k], e[k], rel_tol=1e-9, abs_tol=1e-12) for k in keys)
        for h, e in zip(hist, exp["history"]))
    checks.append(check("reprise.historique_vs_rapport", OK if same else FAIL,
                        f"{len(hist)} époques, identiques au rapport du pilote" if same else
                        {"lu": [{k: h.get(k) for k in keys} for h in hist],
                         "rapport": [{k: e[k] for k in keys} for e in exp["history"]]}))
    return checks


def compare_hashes(base: Path, reference: dict[str, str], label: str) -> list[dict[str, Any]]:
    """SHA-256 de fichiers (chemins relatifs à ``base``) comparés aux empreintes de référence."""
    checks = []
    for rel, ref in reference.items():
        p = base / rel
        if not p.exists():
            checks.append(check(f"{label}.{rel}", FAIL, "fichier absent"))
            continue
        got = sha256_file(p)
        checks.append(check(f"{label}.{rel}", OK if got == ref else FAIL,
                            "empreinte identique" if got == ref else {"sha256_lu": got, "sha256_attendu": ref}))
    return checks


def verdict(checks: list[dict[str, Any]]) -> str:
    statuses = [c["statut"] for c in checks]
    if FAIL in statuses:
        return "NON CONFORME"
    if WARN in statuses:
        return "CONFORME AVEC AVERTISSEMENTS"
    return "CONFORME"


def audit_pilot(project: Path, expected: dict[str, Any]) -> dict[str, Any]:
    """Audit complet du pilote. N'écrit rien : renvoie le rapport (dict sérialisable en JSON)."""
    pilot_root = project / "outputs" / "module2" / "pilot"
    found = find_pilot_dirs(pilot_root, expected["model_name"].split("/")[-1], expected["precision"], expected["seed"])
    rep: dict[str, Any] = {"projet": str(project), "dossiers_pilote_trouves": [p.name for p in found]}
    checks: list[dict[str, Any]] = []
    chosen = [p for p in found if p.name == expected["run_name"]]
    if not chosen:
        checks.append(check("pilote.dossier", FAIL, f"{expected['run_name']} introuvable dans {pilot_root} "
                                                    f"(trouvés : {[p.name for p in found]})"))
        rep.update(checks=checks, verdict=verdict(checks))
        return rep
    pdir = chosen[0]
    rep["dossier_pilote"] = str(pdir)
    checks.append(check("pilote.dossier", OK if len(found) == 1 else WARN,
                        pdir.name if len(found) == 1 else f"{pdir.name} retenu parmi {[p.name for p in found]}"))
    adapter_dir = pdir / "adapter"
    names = [f"epoch_{k}" for k in range(1, expected["training"]["epochs"] + 1)] + ["last"]
    extra = sorted(p.name for p in adapter_dir.glob("epoch_*") if p.name not in names) if adapter_dir.is_dir() else []
    if extra:
        checks.append(check("adapter.epoques_inattendues", WARN, extra))
    tensors, rep["checkpoints"] = {}, {}
    for n in names:
        r, t = audit_checkpoint(adapter_dir / n, expected)
        rep["checkpoints"][n] = r
        checks += r["checks"]
        tensors[n] = t
    # last == époque finale : seuls les poids sont comparés (README ou métadonnées peuvent différer)
    final = names[-2]
    if tensors.get("last") is not None and tensors.get(final) is not None:
        cmp = compare_tensors(tensors["last"], tensors[final])
        rep["last_vs_" + final] = cmp
        checks.append(check(f"poids.last_egal_{final}", OK if cmp["identiques"] else FAIL,
                            "poids identiques, tenseur par tenseur" if cmp["identiques"] else cmp))
        inv = {n: {f["fichier"]: f["sha256"] for f in rep["checkpoints"][n].get("fichiers", [])} for n in ("last", final)}
        meta = sorted(f for f in set(inv["last"]) | set(inv[final])
                      if f != "adapter_model.safetensors" and inv["last"].get(f) != inv[final].get(f))
        rep["metadonnees_differentes_last_vs_" + final] = meta
        checks.append(check("poids.metadonnees", OK, "métadonnées identiques" if not meta else
                            f"différences attendues hors poids (information) : {meta}"))
    for a, b in zip(names[:-2], names[1:-1]):  # l'entraînement a bien modifié les poids d'une époque à l'autre
        if tensors.get(a) is not None and tensors.get(b) is not None:
            cmp = compare_tensors(tensors[a], tensors[b])
            checks.append(check(f"poids.{a}_different_{b}", FAIL if cmp["identiques"] else OK,
                                "poids identiques : époque non entraînée ?" if cmp["identiques"]
                                else f"{cmp.get('tenseurs_differents')} tenseurs modifiés"))
    if adapter_dir.is_dir():
        checks += audit_resume_state(adapter_dir, expected)
    stop = pdir / "arret_garde_fou.json"
    checks.append(check("pilote.pas_d_arret_garde_fou", FAIL if stop.exists() else OK,
                        "arret_garde_fou.json présent" if stop.exists() else "aucun arrêt consigné"))
    checks += compare_hashes(pilot_root, expected["result_hashes"], "resultats")
    checks += compare_hashes(project, expected["protected_hashes"], "proteges")
    rep["checks"] = checks
    rep["verdict"] = verdict(checks)
    return rep


def summary_markdown(rep: dict[str, Any]) -> str:
    """Résumé lisible du rapport d'audit."""
    lines = [f"# Audit des checkpoints du pilote — {rep.get('session', '')}", "",
             f"**Verdict : {rep['verdict']}**", "", f"Dossier : `{rep.get('dossier_pilote', '—')}`", ""]
    counts: dict[str, int] = {}
    for c in rep["checks"]:
        counts[c["statut"]] = counts.get(c["statut"], 0) + 1
    lines += [f"Contrôles : {counts.get(OK, 0)} ok, {counts.get(WARN, 0)} avertissements, {counts.get(FAIL, 0)} échecs", "",
              "| Contrôle | Statut | Détail |", "|---|---|---|"]
    icon = {OK: "✔", WARN: "⚠", FAIL: "✘"}
    for c in rep["checks"]:
        d = c["detail"] if isinstance(c["detail"], str) else json.dumps(c["detail"], ensure_ascii=False)
        lines.append(f"| `{c['id']}` | {icon[c['statut']]} {c['statut']} | {d[:300].replace('|', '/')} |")
    for k in ("non_destructif", "nf4"):
        if k in rep:
            lines += ["", f"**{k}** : `{json.dumps(rep[k], ensure_ascii=False)[:600]}`"]
    return "\n".join(lines) + "\n"


def exclusive_write(path: Path, data: bytes) -> None:
    """Écrit un fichier **nouveau** : échoue s'il existe déjà (jamais d'écrasement)."""
    with open(path, "xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
