"""Module 6 — mesures du banc d'efficience du notebook 12 (archives Colab importées), pour ``tools/efficiency_report.py``.

Lu depuis ``outputs/imports_colab/efficience_*/<session>/benchmark_efficience.json`` ; les sessions ``dry_run`` sont
ignorées. Intégré à ``src/`` le 2026-12-20 (auparavant ``tools/efficiency_notebook12.py``, conservé comme relais).

Groupes de comparabilité distincts (jamais mélangés) :
- qualité de validation (82 textes, seuil 0,5) : même jeu, toutes configurations ;
- latence / débit des détecteurs Qwen sur GPU T4, par taille de lot ;
- VRAM allouée après chargement (GPU) ;
- TF-IDF : latence vue du notebook (sous-processus isolé, CPU de la VM Colab) et RSS du sous-processus — **pas**
  comparables à la VRAM ni aux latences GPU ;
- durée de chargement : effets de cache (le premier chargement télécharge le modèle), indicative seulement.
"""

from __future__ import annotations

import json
from pathlib import Path

from .benchmark import pareto
from .registry import Measurement

CIBLES = {"qwen_zero_shot_fp16": "qwen_zero_shot_fp16", "qwen_zero_shot_nf4": "qwen_zero_shot_nf4",
          "lora_fp16_s42": "lora_fp16", "qlora_nf4_s42": "qlora_nf4", "tfidf_logreg": "tfidf_logreg",
          "distilbert_s44": "distilbert"}
TFIDF_TARGET = ("tfidf_logreg", "TF-IDF + régression logistique (module 1), environnement scikit-learn isolé")


def reports(root: Path) -> list[Path]:
    out = []
    for p in sorted(Path(root).glob("outputs/imports_colab/efficience_*/*/benchmark_efficience.json")):
        if "_archive" not in str(p) and not json.loads(p.read_text(encoding="utf-8")).get("dry_run", True):
            out.append(p)
    return out


def collect_notebook12(root: Path) -> list[Measurement]:
    root = Path(root)
    rel = lambda p: str(p.relative_to(root)).replace("\\", "/")  # noqa: E731
    out: list[Measurement] = []
    for p in reports(root):
        r = json.loads(p.read_text(encoding="utf-8"))
        s = r["session"]
        for conf, d in r["details"].items():
            cible = CIBLES.get(conf, conf)
            q = d["qualite_validation"]
            grp_q = "T4 · notebook 12 · qualité de validation (82 textes, seuil 0,5)"
            for m in ("f1_injection", "recall_injection", "false_positive_rate", "roc_auc"):
                if q.get(m) is not None:
                    out.append(Measurement(cible, conf, m, round(q[m], 4), "taux", grp_q, rel(p), f"session {s}"))
            tfidf = cible == "tfidf_logreg"
            for bs, x in d["benchmark"]["par_lot"].items():
                grp = (f"CPU Colab · notebook 12 · TF-IDF en sous-processus isolé · lot {bs} (82 textes)" if tfidf
                       else f"T4 · notebook 12 · inférence lot {bs} (82 textes, {x['repetitions']} répétitions)")
                note = "inclut l'échange avec le sous-processus" if tfidf else f"session {s}"
                out += [Measurement(cible, conf, "latence_p50", round(x["latence_ms_p50"], 1 if not tfidf else 3), "ms", grp, rel(p), note),
                        Measurement(cible, conf, "latence_p95", round(x["latence_ms_p95"], 1 if not tfidf else 3), "ms", grp, rel(p), note),
                        Measurement(cible, conf, "debit", round(x["debit_textes_par_s"], 2), "textes/s", grp, rel(p), note)]
            mem = d["memoire_apres_chargement"]
            if tfidf:
                if mem.get("process_rss_gb") is not None:
                    out.append(Measurement(cible, conf, "rss_sous_processus", round(mem["process_rss_gb"], 3), "Go",
                                           "CPU Colab · notebook 12 · RAM du sous-processus TF-IDF", rel(p),
                                           "RAM du processus, non comparable à une VRAM"))
            elif mem.get("gpu_allocated_gb") is not None:
                out.append(Measurement(cible, conf, "vram_apres_chargement", round(mem["gpu_allocated_gb"], 3), "Go",
                                       "T4 · notebook 12 · VRAM allouée après chargement", rel(p),
                                       "base seule" if "zero_shot" in conf else "base + adaptateur"))
            if not tfidf:
                out.append(Measurement(cible, conf, "duree_chargement", round(d["chargement_s"], 1), "s",
                                       "T4 · notebook 12 · durée de chargement (cache compris)", rel(p),
                                       "indicatif : le 1er chargement de la session inclut le téléchargement"))
    return out


def adapters(root: Path) -> list[dict]:
    """Empreintes des adaptateurs relues sur Drive par le notebook 12 (``verification_adaptateurs.json``)."""
    rows = []
    for p in reports(root):
        v = json.loads((p.parent / "verification_adaptateurs.json").read_text(encoding="utf-8"))
        for name, a in v["adaptateurs"].items():
            rows.append({"configuration": name, "fichier": a["fichier"], "sha256": a.get("sha256"), "octets": a.get("octets"),
                         "parametres": a.get("parametres"), "ok": a.get("ok"),
                         "identique_notebook09": a.get("sha256_identique_notebook09"), "session": v["session"]})
    return rows


def gpu_pareto(root: Path) -> list[dict]:
    """Front de Pareto recalculé **entre détecteurs GPU seulement** (la VRAM et la RAM du TF-IDF ne sont pas comparables)."""
    out = []
    for p in reports(root):
        rows = [x for x in json.loads(p.read_text(encoding="utf-8"))["tableau"] if x["configuration"] != "tfidf_logreg"]
        flags = pareto(rows, ["latence_ms_p50_lot1", "memoire_go", "fausses_alertes"], ["rappel_injection"])
        out += [{"session": p.parent.name, "configuration": x["configuration"], "non_domine_gpu": f} for x, f in zip(rows, flags)]
    return out


def update_status(status: list[dict], ms: list[Measurement], root: Path) -> list[dict]:
    """Statut après le notebook 12 : une configuration mesurée au banc (qualité + latence + débit + mémoire) passe à « mesure »."""
    have = {m.cible for m in ms if m.metrique == "debit" and "notebook 12" in m.groupe}
    sessions = [p.parent.name for p in reports(root)]
    out = []
    for r in status:
        r = dict(r)
        if r["cible"] in have:
            r["statut"] = "mesure"
            r["manquant"] = ("latence au sein du RAG avec LLM réel : notebook 11" if r["cible"].startswith("qwen") else "—") \
                if r["cible"] != "qlora_nf4" else "variance entre graines (une seule graine QLoRA)"
        elif r["cible"] == "distilbert" and sessions:
            r["manquant"] = (f"non mesuré au notebook 12 (session {sessions[-1]}) : checkpoint introuvable sur Drive "
                             "(sentinelrag_module1_model.zip absente ou mal nommée) ; à relancer seul avec "
                             "CONFIGURATIONS_A_MESURER = [\"distilbert_s44\"]")
        out.append(r)
    if "tfidf_logreg" in have:
        out.append({"cible": TFIDF_TARGET[0], "description": TFIDF_TARGET[1], "statut": "mesure",
                    "metriques_disponibles": ", ".join(sorted({m.metrique for m in ms if m.cible == "tfidf_logreg"})),
                    "manquant": "latence sans le sous-processus (durée de calcul seule : partiel_tfidf_logreg.json)"})
    return out
