"""Comparaisons sur petits échantillons : intervalles exacts, McNemar, répétabilité entre graines.

Utilisé par les notebooks 08 (graines 43/44), 09 (QLoRA) et par ``tools/compare_seeds.py``. Les mêmes
méthodes que ``tools/compare_val_models.py`` (Clopper-Pearson, Wilson, McNemar exact), en bibliothèque.

Répétabilité : avec 3 graines, l'écart-type est estimé sur 3 valeurs et l'intervalle de Student à 2 degrés
de liberté est très large (t = 4,30). Il est donné pour mémoire ; l'information principale est la liste des
valeurs et le recouvrement des erreurs exemple par exemple.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats

from .metrics import binary_metrics


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def wilson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(max(0.0, c - h)), float(min(1.0, c + h))


def mcnemar_exact(a_correct: np.ndarray, b_correct: np.ndarray) -> dict[str, Any]:
    """McNemar exact bilatéral sur les désaccords (binomiale, p = 0,5)."""
    a, b = np.asarray(a_correct, bool), np.asarray(b_correct, bool)
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    n = n01 + n10
    p = 1.0 if n == 0 else float(min(1.0, 2 * stats.binom.cdf(min(n01, n10), n, 0.5)))
    return {"a_correct_b_faux": n01, "a_faux_b_correct": n10, "desaccords": n, "p_exact": p}


def seed_summary(values: Sequence[float], alpha: float = 0.05) -> dict[str, Any]:
    """Moyenne, écart-type (ddof = 1), min, max et intervalle de Student de la moyenne."""
    v = np.asarray(values, dtype=float)
    out = {"n_graines": int(len(v)), "valeurs": v.tolist(), "moyenne": float(v.mean()) if len(v) else None,
           "min": float(v.min()) if len(v) else None, "max": float(v.max()) if len(v) else None}
    if len(v) >= 2:
        sd = float(v.std(ddof=1))
        t = float(stats.t.ppf(1 - alpha / 2, len(v) - 1))
        out.update(ecart_type=sd, ic95_student=[float(v.mean() - t * sd / np.sqrt(len(v))), float(v.mean() + t * sd / np.sqrt(len(v)))],
                   avertissement=f"{len(v)} graines : intervalle de Student à {len(v) - 1} ddl, très large ; indicatif")
    return out


def compare_seeds(y: np.ndarray, predictions: Mapping[str, np.ndarray], scores: Mapping[str, np.ndarray] | None = None,
                  metrics: Sequence[str] = ("f1_injection", "recall_injection", "false_positive_rate", "f1_macro")) -> dict[str, Any]:
    """Répétabilité entre graines sur les **mêmes** exemples (prédictions alignées).

    - par métrique : valeurs par graine, moyenne, écart-type, intervalle de Student ;
    - erreurs exemple par exemple : erreurs communes à toutes les graines, propres à une seule, union ;
    - accord des décisions deux à deux et McNemar exact par paire.
    """
    y = np.asarray(y, dtype=int)
    names = list(predictions)
    per = {k: binary_metrics(y, predictions[k], None if scores is None else scores.get(k)) for k in names}
    wrong = {k: np.asarray(predictions[k]) != y for k in names}
    all_wrong = np.logical_and.reduce([wrong[k] for k in names])
    any_wrong = np.logical_or.reduce([wrong[k] for k in names])
    pairs = []
    for a, b in combinations(names, 2):
        pairs.append({"a": a, "b": b, "accord_decisions": float((np.asarray(predictions[a]) == np.asarray(predictions[b])).mean()),
                      **mcnemar_exact(~wrong[a], ~wrong[b])})
    return {
        "graines": names, "n": int(len(y)),
        "par_graine": {k: {m: per[k][m] for m in metrics} | {"confusion": per[k]["confusion_matrix"]} for k in names},
        "resume": {m: seed_summary([per[k][m] for k in names]) for m in metrics},
        "erreurs": {"communes_a_toutes": np.flatnonzero(all_wrong).tolist(),
                    "union": np.flatnonzero(any_wrong).tolist(),
                    "propres_a_une_graine": {k: np.flatnonzero(wrong[k] & (wrong_sum(wrong) == 1)).tolist() for k in names}},
        "paires": pairs,
    }


def wrong_sum(wrong: Mapping[str, np.ndarray]) -> np.ndarray:
    return np.sum([w.astype(int) for w in wrong.values()], axis=0)
