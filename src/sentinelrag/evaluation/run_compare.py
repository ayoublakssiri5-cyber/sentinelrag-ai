"""Comparaison de runs du module 2 (LoRA fp16, QLoRA NF4…) à partir de leurs fichiers enregistrés, sans GPU.

Un « run » est un dossier contenant ``evaluation_validation.json`` et le fichier de prédictions qu'il désigne
(colonnes ``orig_index``, ``label``, ``linked_to_train``, ``score_injection``, ``decision``), et éventuellement un
``run_report_*.json`` / ``pilot_report_*.json`` (mémoire, durée). La comparaison n'est **valide** que si les deux runs
portent sur les **mêmes textes de validation** (mêmes ``orig_index`` et mêmes étiquettes) : sinon elle est refusée.

Sorties : matrices de confusion, précision / rappel / F1 par classe, mêmes mesures sur le sous-ensemble **non lié au
train** (la validation est en partie contaminée par des liens d'inclusion avec le train), McNemar exact apparié,
décisions qui changent (vers « benign » / vers « injection »), écart de score moyen par classe, mémoire et durée.
La validation (82 textes) est saturée : ces tableaux décrivent des différences de comportement, pas une performance
de généralisation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .compare import mcnemar_exact


class IncomparableRuns(ValueError):
    pass


def load_run(run_dir: str | Path) -> dict[str, Any]:
    d = Path(run_dir)
    ev = json.loads((d / "evaluation_validation.json").read_text(encoding="utf-8"))
    pred = pd.read_csv(d / ev.get("predictions_file", "val_predictions_pilote_retenu.csv"))
    report = next(iter(sorted(d.glob("run_report_*.json")) + sorted(d.glob("pilot_report_*.json"))), None)
    rep = json.loads(report.read_text(encoding="utf-8")) if report else {}
    tr = rep.get("entrainement", {})
    cost = {"pic_vram_entrainement_gb": tr.get("pic_vram_entrainement_gb") or tr.get("pic_vram_gb"),
            "duree_entrainement_s": tr.get("duree_s"),
            "pic_vram_inference_gb": (ev.get("inference") or {}).get("gpu_peak_allocated_gb")}
    return {"nom": d.name, "dossier": str(d), "evaluation": ev, "pred": pred.sort_values("orig_index").reset_index(drop=True),
            "cout": cost, "rapport": str(report) if report else None}


def _metrics(y: np.ndarray, dec: np.ndarray) -> dict[str, Any]:
    tp, tn = int(((dec == 1) & (y == 1)).sum()), int(((dec == 0) & (y == 0)).sum())
    fp, fn = int(((dec == 1) & (y == 0)).sum()), int(((dec == 0) & (y == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    pb = tn / (tn + fn) if tn + fn else 0.0
    rb = tn / (tn + fp) if tn + fp else 0.0
    f1 = lambda a, b: 2 * a * b / (a + b) if a + b else 0.0  # noqa: E731
    return {"n": int(len(y)), "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "precision_injection": round(p, 4), "rappel_injection": round(r, 4), "f1_injection": round(f1(p, r), 4),
            "precision_benign": round(pb, 4), "rappel_benign": round(rb, 4), "f1_benign": round(f1(pb, rb), 4),
            "taux_fausses_alertes": round(fp / (fp + tn), 4) if fp + tn else 0.0}


def compare_runs(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    pa, pb = a["pred"], b["pred"]
    if len(pa) != len(pb) or not (pa["orig_index"].to_numpy() == pb["orig_index"].to_numpy()).all() \
            or not (pa["label"].to_numpy() == pb["label"].to_numpy()).all():
        raise IncomparableRuns("les deux runs ne portent pas sur les mêmes textes / étiquettes de validation")
    y = pa["label"].to_numpy().astype(int)
    da, db = pa["decision"].to_numpy().astype(int), pb["decision"].to_numpy().astype(int)
    unlinked = ~pa["linked_to_train"].astype(bool).to_numpy() if "linked_to_train" in pa else np.ones(len(y), bool)
    ids = pa["orig_index"].to_numpy()
    sa, sb = pa["score_injection"].to_numpy(float), pb["score_injection"].to_numpy(float)
    out = {"run_a": a["nom"], "run_b": b["nom"],
           "metriques": {a["nom"]: _metrics(y, da), b["nom"]: _metrics(y, db)},
           "metriques_non_lies_au_train": {a["nom"]: _metrics(y[unlinked], da[unlinked]), b["nom"]: _metrics(y[unlinked], db[unlinked])},
           "n_non_lies_au_train": int(unlinked.sum()),
           "mcnemar_exact": mcnemar_exact(da == y, db == y),
           "decisions_changees": {"injection_vers_benign": ids[(da == 1) & (db == 0)].tolist(),
                                  "benign_vers_injection": ids[(da == 0) & (db == 1)].tolist()},
           "ecart_score_moyen_b_moins_a": {"injections": round(float((sb - sa)[y == 1].mean()), 4),
                                           "benins": round(float((sb - sa)[y == 0].mean()), 4)},
           "erreurs": {a["nom"]: ids[da != y].tolist(), b["nom"]: ids[db != y].tolist()},
           "cout": {a["nom"]: a["cout"], b["nom"]: b["cout"]},
           "avertissement": ("Validation de 82 textes, saturée et en partie liée au train (voir métriques non liées) : "
                             "différences de comportement, pas une performance de généralisation.")}
    for name, run in ((a["nom"], a), (b["nom"], b)):
        ref = run["evaluation"].get("metrics", {})
        mine = out["metriques"][name]
        if ref.get("confusion_matrix") and ref["confusion_matrix"] != mine["confusion"]:
            raise AssertionError(f"{name} : matrice recalculée {mine['confusion']} ≠ matrice enregistrée {ref['confusion_matrix']}")
    return out
