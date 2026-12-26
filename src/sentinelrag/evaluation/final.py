"""Évaluation finale (test historique et ``external_eval_v1``) : **verrouillée** jusqu'au gel du protocole et à
l'autorisation explicite de l'utilisateur.

Trois verrous, dans l'ordre :

1. **gel** (``freeze``) : le protocole (``configs/final_protocol.yaml``) et les SHA-256 de tous les artefacts
   évalués (modèles, adaptateurs, jeux de données) sont enregistrés dans ``final_eval/gel_<id>.json``
   (création exclusive). L'identifiant ``id`` est l'empreinte de cet ensemble ;
2. **autorisation** (``authorize``) : la phrase ``J'AUTORISE L'EVALUATION FINALE <id>`` doit être fournie
   telle quelle. Le code ne la fabrique jamais ; il vérifie aussi que protocole et artefacts n'ont pas changé
   depuis le gel ;
3. **usage unique** : une fois des résultats écrits pour un gel, une nouvelle évaluation de ce gel est refusée.

Le test historique a déjà servi au module 1 (TF-IDF et DistilBERT y ont été évalués, et la graine DistilBERT
choisie sur la validation y a été rapportée) : il n'est **pas inédit** et ses résultats sont présentés à
part, comme jeu de contrôle. ``external_eval_v1`` (sources différentes du train, jamais évalué) est le jeu
principal de généralisation, avec des métriques par source et sous-groupe.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..llm.decision import abstention_metrics
from .compare import clopper_pearson
from .metrics import binary_metrics

AUTH_TEMPLATE = "J'AUTORISE L'EVALUATION FINALE {freeze_id}"


class FinalEvalLocked(PermissionError):
    """Évaluation finale refusée (protocole non gelé, autorisation absente ou invalide, déjà faite)."""


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    if path.is_dir():
        for f in sorted(p for p in path.rglob("*") if p.is_file()):
            h.update(f.relative_to(path).as_posix().encode())
            h.update(hashlib.sha256(f.read_bytes()).digest())
    else:
        h.update(path.read_bytes())
    return h.hexdigest()


def protocol_digest(protocol: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(protocol, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def artifact_paths(protocol: Mapping[str, Any], outputs: Path) -> dict[str, Path]:
    """Chemins de tous les artefacts déclarés (jeux de données et modèles), relatifs à ``outputs``."""
    paths = {f"donnees.{k}": outputs / v["path"] for k, v in protocol["datasets"].items()}
    for name, m in protocol["models"].items():
        for i, p in enumerate(m.get("artifacts", [])):
            paths[f"modele.{name}.{i}"] = outputs / p
    return paths


def freeze(protocol: Mapping[str, Any], outputs: Path, out_dir: Path) -> dict[str, Any]:
    """Gèle le protocole : refuse si un artefact manque ou si un modèle n'a pas d'artefact déclaré."""
    if protocol.get("status") != "pret_a_geler":
        raise FinalEvalLocked(f"protocole au statut « {protocol.get('status')} » : passer à « pret_a_geler » après revue")
    missing_decl = [n for n, m in protocol["models"].items() if m.get("requires_artifacts", True) and not m.get("artifacts")]
    if missing_decl:
        raise FinalEvalLocked(f"modèles sans artefact déclaré : {missing_decl}")
    paths = artifact_paths(protocol, outputs)
    absent = [k for k, p in paths.items() if not p.exists()]
    if absent:
        raise FinalEvalLocked(f"artefacts introuvables : {absent}")
    hashes = {k: _sha(p) for k, p in paths.items()}
    core = {"protocole": protocol_digest(protocol), "artefacts": hashes}
    freeze_id = hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()[:16]
    rec = {"freeze_id": freeze_id, "gele_le_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **core,
           "protocole_complet": protocol, "autorisation_attendue": AUTH_TEMPLATE.format(freeze_id=freeze_id)}
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"gel_{freeze_id}.json", "x", encoding="utf-8") as f:
        json.dump(rec, f, indent=2, ensure_ascii=False)
    return rec


def authorize(freeze_record: Mapping[str, Any], authorization: str, protocol: Mapping[str, Any], outputs: Path,
              out_dir: Path) -> str:
    """Vérifie les trois verrous ; renvoie l'identifiant du gel si l'évaluation est autorisée."""
    fid = freeze_record["freeze_id"]
    if (authorization or "").strip() != AUTH_TEMPLATE.format(freeze_id=fid):
        raise FinalEvalLocked("ÉVALUATION FINALE VERROUILLÉE : autorisation absente ou différente de "
                              f"« {AUTH_TEMPLATE.format(freeze_id='<id du gel>')} »")
    if protocol_digest(protocol) != freeze_record["protocole"]:
        raise FinalEvalLocked("ÉVALUATION FINALE VERROUILLÉE : le protocole a changé depuis le gel")
    now = {k: _sha(p) for k, p in artifact_paths(protocol, outputs).items()}
    changed = [k for k, v in freeze_record["artefacts"].items() if now.get(k) != v]
    if changed:
        raise FinalEvalLocked(f"ÉVALUATION FINALE VERROUILLÉE : artefacts modifiés depuis le gel : {changed}")
    if (out_dir / f"resultats_{fid}").exists():
        raise FinalEvalLocked(f"ÉVALUATION FINALE VERROUILLÉE : déjà faite pour le gel {fid} (usage unique)")
    return fid


def latest_freeze(out_dir: Path) -> dict[str, Any] | None:
    files = sorted(Path(out_dir).glob("gel_*.json"), key=lambda p: p.stat().st_mtime)
    return json.loads(files[-1].read_text(encoding="utf-8")) if files else None


def stratified_bootstrap_f1(y: np.ndarray, pred: np.ndarray, n: int = 2000, seed: int = 0) -> list[float]:
    """IC95 de la F1 injection par bootstrap stratifié par classe (effectifs de classes fixes)."""
    y, pred = np.asarray(y, int), np.asarray(pred, int)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if len(pos) == 0 or len(neg) == 0:
        return [float("nan"), float("nan")]
    idx = np.concatenate([pos[rng.integers(0, len(pos), (n, len(pos)))], neg[rng.integers(0, len(neg), (n, len(neg)))]], axis=1)
    yy, pp = y[idx], pred[idx]
    tp = ((pp == 1) & (yy == 1)).sum(1)
    f1 = 2 * tp / np.maximum(pp.sum(1) + yy.sum(1), 1)
    return [float(np.quantile(f1, .025)), float(np.quantile(f1, .975))]


def final_metrics(y: Sequence[int], preds: Sequence[int | None], score: Sequence[float] | None = None,
                  ids: Sequence[Any] | None = None, policy: str = "fail_closed") -> dict[str, Any]:
    """Métriques complètes d'un modèle sur un jeu : par classe, confusion, FP/FN, AUC, abstentions, politique.

    ``preds`` peut contenir ``None`` (abstention d'une réponse générée hors format) ; la politique choisie a
    priori (``fail_closed`` par défaut) décide de l'action. Les AUC ne sont calculées que si un score existe.
    """
    y = np.asarray(y, int)
    ids = np.asarray(ids if ids is not None else np.arange(len(y)))
    ab = abstention_metrics(y, list(preds))
    decided = np.array([1 if p is None and policy == "fail_closed" else 0 if p is None else int(p) for p in preds])
    m = binary_metrics(y, decided, None if score is None else np.asarray(score, float))
    cm = m["confusion_matrix"]
    out = {"n": int(len(y)), "politique": policy, "metriques": m,
           "ic95": {"f1_injection_bootstrap_strat": stratified_bootstrap_f1(y, decided),
                    "rappel_injection_clopper_pearson": clopper_pearson(cm["tp"], cm["tp"] + cm["fn"]),
                    "fausses_alertes_clopper_pearson": clopper_pearson(cm["fp"], cm["fp"] + cm["tn"])},
           "abstentions": {k: ab[k] for k in ("n_abstentions", "coverage", "abstention_rate_injection", "abstention_rate_benign")},
           "faux_positifs": ids[(decided == 1) & (y == 0)].tolist(), "faux_negatifs": ids[(decided == 0) & (y == 1)].tolist()}
    if ab["n_abstentions"]:
        out["borne_fail_open"] = ab["fail_open"]
    return out


def by_group(df, y_col: str, pred_col: str, score_col: str | None, group_cols: Sequence[str], min_n: int = 10) -> dict[str, Any]:
    """Métriques par source / sous-groupe (colonnes présentes uniquement)."""
    out: dict[str, Any] = {}
    for col in group_cols:
        if col not in df:
            continue
        for g, sub in df.groupby(col):
            if len(sub) < min_n:
                continue
            m = binary_metrics(sub[y_col], sub[pred_col], sub[score_col] if score_col and sub[y_col].nunique() == 2 else None)
            out[f"{col}={g}"] = {"n": int(len(sub)), "recall_injection": m["recall_injection"],
                                 "false_positive_rate": m["false_positive_rate"], "f1_injection": m["f1_injection"],
                                 "accuracy": m["accuracy"]}
    return out


def run_final_evaluation(datasets: Mapping[str, Any], predictors: Mapping[str, Any], protocol: Mapping[str, Any],
                         results_dir: Path, freeze_id: str, log=print) -> dict[str, Any]:
    """Évalue chaque prédicteur sur chaque jeu (appelé **seulement** après ``authorize``).

    ``datasets[name]`` : DataFrame avec ``text`` et ``label`` (et les colonnes de groupe du protocole) ;
    ``predictors[name]`` : objet ``predict(texts) -> (scores, décisions)`` (``predictors.py``). Écrit les
    prédictions par modèle et par jeu, puis ``resultats.json`` ; le dossier ``resultats_<id>`` est créé de
    façon exclusive (usage unique).
    """
    import pandas as pd

    results_dir.mkdir(parents=True, exist_ok=False)
    out: dict[str, Any] = {"freeze_id": freeze_id, "debut_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                           "resultats": {}, "couts": {}}
    for mname, pred in predictors.items():
        out["resultats"][mname] = {}
        for dname, df in datasets.items():
            log(f"{mname} sur {dname} ({len(df)} textes)")
            scores, dec = pred.predict(df["text"].tolist())
            ids = df["id"].to_numpy() if "id" in df else np.arange(len(df))
            res = final_metrics(df["label"].to_numpy(), dec.tolist(), scores, ids)
            groups = protocol["datasets"][dname].get("group_columns", [])
            pdf = pd.DataFrame({"id": ids, "label": df["label"].to_numpy(), "score_injection": scores, "decision": dec,
                                **{g: df[g].to_numpy() for g in groups if g in df}})
            res["par_groupe"] = by_group(pdf, "label", "decision", "score_injection", [g for g in groups if g in pdf])
            pdf.to_csv(results_dir / f"predictions_{mname}_{dname}.csv", index=False, mode="x")
            out["resultats"][mname][dname] = res
        out["couts"][mname] = {"latence_par_lot": pred.timings}
        if hasattr(pred, "release"):
            pred.release()
    out["fin_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(results_dir / "resultats.json", "x", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=float)
    return out


def generalization_table(results: Mapping[str, Mapping[str, Any]], val_f1: Mapping[str, float]) -> list[dict[str, Any]]:
    """Écart validation → jeux finaux par modèle (F1 injection). ``results[model][dataset]`` = ``final_metrics``."""
    rows = []
    for model, per in results.items():
        row = {"modele": model, "f1_val": val_f1.get(model)}
        for ds, r in per.items():
            row[f"f1_{ds}"] = r["metriques"]["f1_injection"]
            if val_f1.get(model) is not None:
                row[f"ecart_{ds}_moins_val"] = r["metriques"]["f1_injection"] - val_f1[model]
        rows.append(row)
    return rows


def seed_aggregated_comparison(group_a: Mapping[str, Any], model_b: Any, n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Comparaison **principale** préenregistrée (proposition de protocole v2, 2026-12-20) : un modèle à plusieurs graines
    (``group_a`` : graine → DataFrame ``id, label, decision``) contre un modèle unique (``model_b``), sur un même jeu.

    Statistique : ΔF1 (classe injection) = moyenne des F1 des graines de A − F1 de B. IC95 par bootstrap **stratifié par
    classe et apparié** : chaque rééchantillonnage des textes est appliqué à toutes les graines et à B. Dispersion entre
    graines (min, max, écart-type) ; McNemar exact par graine (descriptif). Aucun seuil de succès : l'estimation et son IC
    sont rapportés ; lecture conventionnelle : un IC qui exclut 0 indique une différence au niveau 5 %.
    Les prédictions doivent porter sur les mêmes textes, dans le même ordre, avec les mêmes étiquettes."""
    from .compare import mcnemar_exact

    names = sorted(group_a)
    if not names:
        raise ValueError("groupe A vide")
    ids, y = np.asarray(model_b["id"]), np.asarray(model_b["label"], int)
    for k in names:
        if not (np.array_equal(np.asarray(group_a[k]["id"]), ids) and np.array_equal(np.asarray(group_a[k]["label"], int), y)):
            raise ValueError(f"prédictions non alignées entre {k} et le modèle B (textes ou étiquettes différents)")
    pa = np.stack([np.asarray(group_a[k]["decision"], int) for k in names])
    pb = np.asarray(model_b["decision"], int)

    def f1(pred: np.ndarray, yy: np.ndarray) -> np.ndarray:  # dernier axe = textes
        tp = ((pred == 1) & (yy == 1)).sum(-1)
        return 2 * tp / np.maximum((pred == 1).sum(-1) + (yy == 1).sum(-1), 1)

    f1_a, f1_b = f1(pa, y), float(f1(pb, y))
    delta = float(f1_a.mean() - f1_b)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if len(pos) == 0 or len(neg) == 0:
        ci = [float("nan"), float("nan")]
    else:
        idx = np.concatenate([pos[rng.integers(0, len(pos), (n_boot, len(pos)))], neg[rng.integers(0, len(neg), (n_boot, len(neg)))]], axis=1)
        yy = y[idx]                                       # (n_boot, n)
        da = f1(pa[:, idx], yy[None, :, :]).mean(0)       # moyenne des graines, par rééchantillonnage
        db = f1(pb[idx], yy)
        d = da - db
        ci = [float(np.quantile(d, .025)), float(np.quantile(d, .975))]
    correct_b = pb == y
    return {"statistique": "delta_f1_injection = moyenne(F1 graines A) - F1(B)", "n_textes": int(len(y)),
            "n_injections": int((y == 1).sum()), "graines_A": names,
            "f1_A_par_graine": {k: float(v) for k, v in zip(names, f1_a)},
            "f1_A_moyenne": float(f1_a.mean()), "f1_A_min": float(f1_a.min()), "f1_A_max": float(f1_a.max()),
            "f1_A_ecart_type": float(f1_a.std(ddof=1)) if len(names) > 1 else None, "f1_B": f1_b,
            "delta_f1": delta, "ic95_bootstrap_apparie_stratifie": ci, "n_bootstrap": n_boot, "graine_bootstrap": seed,
            "ic_exclut_zero": bool(ci[0] > 0 or ci[1] < 0) if np.isfinite(ci).all() else None,
            "mcnemar_par_graine_descriptif": {k: mcnemar_exact(pa[i] == y, correct_b) for i, k in enumerate(names)},
            "seuil_de_succes": None}
