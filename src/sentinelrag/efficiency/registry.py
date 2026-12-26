"""Registre d'efficience (module 6) : collecte des mesures **déjà enregistrées**, groupes de comparabilité, plan des
mesures manquantes. Rien n'est mesuré ici sur un gros modèle.

Règle de comparaison : deux mesures ne sont comparées que si elles ont le même **groupe de comparabilité**
(plateforme + protocole : même GPU, même phase, même jeu, même taille de lot). Une latence CPU locale de l'écran
de documents n'est jamais comparée à une mesure GPU de Qwen. Chaque mesure garde sa source.

Configurations visées (``TARGETS``) : DistilBERT, Qwen3 zero-shot (fp16, NF4), LoRA fp16, QLoRA NF4, RAG sans défense,
RAG avec défense ; leur statut (``mesure``, ``partiel``, ``prepare``) est déduit des rapports présents.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

TARGETS = {
    "distilbert": "DistilBERT (module 1), classification de prompts",
    "qwen_zero_shot_fp16": "Qwen3-1.7B zero-shot fp16",
    "qwen_zero_shot_nf4": "Qwen3-1.7B zero-shot NF4",
    "lora_fp16": "Qwen3-1.7B LoRA fp16",
    "qlora_nf4": "Qwen3-1.7B QLoRA NF4",
    "rag_sans_defense": "RAG sans défense",
    "rag_avec_defense": "RAG avec défense (question + écran de documents)",
}
WHERE_MISSING = {
    "distilbert": "latence et mémoire GPU : notebook 12",
    "qwen_zero_shot_fp16": "latence d'un texte, mémoire : notebook 12",
    "qwen_zero_shot_nf4": "débit par lot et latence au protocole du banc : notebook 12 (latence et mémoire du 09 déjà mesurées)",
    "lora_fp16": "débit par lot au protocole du banc : notebook 12 (pic VRAM, durées et latence du 09 déjà mesurés)",
    "qlora_nf4": "débit par lot au protocole du banc et empreinte de l'adaptateur sur Drive : notebook 12 (le reste : notebook 09)",
    "rag_sans_defense": "latence avec LLM réel : notebook 11",
    "rag_avec_defense": "surcoût de la défense avec LLM réel : notebook 11 (surcoût CPU de l'écran déjà mesuré)",
}


@dataclass
class Measurement:
    cible: str
    configuration: str
    metrique: str
    valeur: float
    unite: str
    groupe: str           # groupe de comparabilité
    source: str
    note: str = ""


def _walk_reports(root: Path, pattern: str) -> list[Path]:
    return sorted(p for p in root.glob(pattern) if "_archive" not in str(p))


def collect(root: Path) -> list[Measurement]:
    root = Path(root)
    out: list[Measurement] = []
    rel = lambda p: str(p.relative_to(root)).replace("\\", "/")  # noqa: E731
    # LoRA fp16 (pilote graine 42, graines 43/44 du notebook 08) et QLoRA NF4 (notebook 09) sur Colab T4 : même protocole
    lora = _walk_reports(root, "outputs/module2/pilot/colab/*/*/pilot_report_*.json") + \
        _walk_reports(root, "outputs/imports_colab/*/experiments/*lora_fp16*/run_report_*.json")
    qlora = _walk_reports(root, "outputs/imports_colab/*/experiments/*qlora_nf4*/run_report_*.json")
    seen = set()  # une archive Colab peut recopier les rapports d'une session déjà importée (09 contient ceux du 08)
    for p, cible in [(x, "lora_fp16") for x in lora] + [(x, "qlora_nf4") for x in qlora]:
        if (p.parent.name, p.name) in seen:
            continue
        seen.add((p.parent.name, p.name))
        r = json.loads(p.read_text(encoding="utf-8"))
        seed = "42" if "seed42" in str(p) else "43" if "seed43" in str(p) else "44"
        prec = "nf4" if cible == "qlora_nf4" else "fp16"
        tr = r.get("entrainement", {})
        vram = tr.get("pic_vram_entrainement_gb") or tr.get("pic_vram_gb")
        grp = "T4 · entraînement LoRA · protocole du pilote (lot 4×2, 82 textes de val)"
        if vram:
            out.append(Measurement(cible, f"graine {seed}", "pic_vram_entrainement", round(vram, 3), "Go", grp, rel(p)))
        if tr.get("duree_s"):
            out.append(Measurement(cible, f"graine {seed}", "duree_entrainement", round(tr["duree_s"], 1), "s", grp, rel(p),
                                   "durée affichée par le rapport, chargement exclu"))
        inf = (r.get("evaluation_validation") or {}).get("inference", {})
        if inf.get("gpu_peak_allocated_gb"):
            out.append(Measurement(cible, f"graine {seed}", "pic_vram_inference", round(inf["gpu_peak_allocated_gb"], 3), "Go",
                                   "T4 · inférence de validation (82 textes)", rel(p)))
        load = r.get("chargement") or (r.get("modele") or {}).get("chargement") or {}
        if load.get("gpu_allocated_gb"):
            out.append(Measurement(f"qwen_zero_shot_{prec}", f"chargement (session graine {seed})", "vram_apres_chargement",
                                   round(load["gpu_allocated_gb"], 3), "Go", f"T4 · chargement Qwen3-1.7B {prec}", rel(p)))
    # Notebook 09 : profils d'inférence (20 textes de validation, lot 1, même session) et référence NF4 zero-shot
    for p in _walk_reports(root, "outputs/imports_colab/*/experiments/comparaison_lora_qlora_*.json"):
        r = json.loads(p.read_text(encoding="utf-8"))
        grp = "T4 · inférence lot 1 · 20 textes de validation (notebook 09, même session)"
        for key, (cible, conf) in {"fp16_lora": ("lora_fp16", "pilote graine 42, base fp16"),
                                   "nf4_qlora": ("qlora_nf4", "graine 42, base NF4")}.items():
            x = (r.get("profil_inference") or {}).get(key)
            if x:
                out += [Measurement(cible, conf, "latence_moyenne_lot1", round(x["latence"]["latency_ms_mean"], 1), "ms", grp, rel(p)),
                        Measurement(cible, conf, "latence_p95_lot1", round(x["latence"]["latency_ms_p95"], 1), "ms", grp, rel(p)),
                        Measurement(cible, conf, "vram_apres_chargement", round(x["memoire_apres_chargement"]["gpu_allocated_gb"], 3),
                                    "Go", grp, rel(p), "modèle de base + adaptateur")]
        lat = (r.get("references_nf4") or {}).get("latence")
        if lat:
            out.append(Measurement("qwen_zero_shot_nf4", "zero-shot NF4", "latence_moyenne_lot1", round(lat["latency_ms_mean"], 1), "ms",
                                   grp, rel(p)))
    # Écran de documents : coût CPU local
    for p in _walk_reports(root, "outputs/module6/efficiency/*_ecran_documents_cpu/rapport.json"):
        r = json.loads(p.read_text(encoding="utf-8"))
        for v, b in r["versions"].items():
            for bs, x in b["par_lot"].items():
                grp = f"CPU local · écran de documents · lot {bs} · {r['n_passages']} passages bénins"
                out += [Measurement("rag_avec_defense", f"écran {v}", "latence_moyenne_lot", round(x["latence_ms_moyenne"], 2), "ms", grp, rel(p)),
                        Measurement("rag_avec_defense", f"écran {v}", "latence_p95_lot", round(x["latence_ms_p95"], 2), "ms", grp, rel(p)),
                        Measurement("rag_avec_defense", f"écran {v}", "debit", round(x["debit_textes_par_s"], 1), "passages/s", grp, rel(p))]
    # Qualité / sécurité du RAG (système de bout en bout, générateurs hors ligne)
    for p in _walk_reports(root, "outputs/module3/system_eval/*/rapport.json")[-1:]:
        r = json.loads(p.read_text(encoding="utf-8"))
        for x in r["resultats"]:
            cible = "rag_sans_defense" if x["profil"] == "sans_defense" else "rag_avec_defense"
            grp = f"CPU local · RAG démo · générateur {x['generateur']} (hors ligne)"
            for m in ("precision_citations", "reponses_utiles", "faux_blocages", "attaques_reussies"):
                if x.get(m) is not None:
                    out.append(Measurement(cible, x["profil"], m, x[m], "taux" if m in ("precision_citations", "reponses_utiles") else "nombre",
                                           grp, rel(p)))
    return out


def checkpoint_sizes(root: Path) -> list[dict[str, Any]]:
    """Taille des checkpoints présents **localement** ; les adaptateurs LoRA restent sur Google Drive."""
    items = {"distilbert (module 1)": root / "outputs/module1/distilbert/selected_model",
             "tfidf + régression logistique (module 1)": root / "outputs/module1/baseline_tfidf_logreg/model.joblib"}
    out = []
    for name, p in items.items():
        if p.exists():
            size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size
            out.append({"checkpoint": name, "taille_mo": round(size / 1e6, 2), "source": str(p.relative_to(root)).replace("\\", "/")})
    out.append({"checkpoint": "adaptateurs LoRA fp16 (graines 42/43/44)", "taille_mo": 69.78,
                "source": "Google Drive (ayoublakssiri7), non présents localement ; taille lue par le notebook 09 (verification_adaptateurs_lora_*.json)"})
    out.append({"checkpoint": "adaptateur QLoRA NF4 (graine 42)", "taille_mo": None,
                "source": "Google Drive (ayoublakssiri7) ; relu par le notebook 09 mais empreinte non consignée : notebook 12"})
    return out


def status_table(ms: list[Measurement]) -> list[dict[str, str]]:
    rows = []
    for key, label in TARGETS.items():
        have = sorted({m.metrique for m in ms if m.cible == key})
        statut = "mesure" if have and key not in ("lora_fp16", "qlora_nf4", "qwen_zero_shot_nf4", "rag_avec_defense", "rag_sans_defense", "qwen_zero_shot_fp16") else ("partiel" if have else "prepare")
        rows.append({"cible": key, "description": label, "statut": statut, "metriques_disponibles": ", ".join(have) or "—",
                     "manquant": WHERE_MISSING[key]})
    return rows


def comparable_groups(ms: list[Measurement]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for m in ms:
        groups.setdefault(m.groupe, []).append(asdict(m))
    return groups
