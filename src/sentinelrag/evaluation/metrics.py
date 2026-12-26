"""Métriques de classification binaire centrées sur la classe ``injection`` (label 1).

Pour un détecteur de sécurité, les deux erreurs n'ont pas le même coût :
- faux négatif (injection manquée) -> l'attaque passe : on suit le **rappel injection** ;
- faux positif (requête légitime bloquée) -> coût d'usage : on suit le **taux de fausses alertes**.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def binary_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray | None = None
) -> dict[str, Any]:
    """Métriques complètes ; ``y_score`` = probabilité (ou score) de la classe injection."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out: dict[str, Any] = {
        "n": int(len(y_true)),
        "precision_injection": float(p[1]),
        "recall_injection": float(r[1]),
        "f1_injection": float(f[1]),
        "precision_benign": float(p[0]),
        "recall_benign": float(r[0]),
        "f1_benign": float(f[0]),
        "support_injection": int(s[1]),
        "support_benign": int(s[0]),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) else 0.0,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    if y_score is not None and len(np.unique(y_true)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
        out["average_precision"] = float(average_precision_score(y_true, y_score))
    return out


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metrics: tuple[str, ...] = ("precision_injection", "recall_injection", "f1_injection", "f1_macro"),
    n_resamples: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, dict[str, float]]:
    """Intervalles de confiance bootstrap (percentiles) sur l'ensemble évalué.

    Avec ~116 exemples de test, ces intervalles sont larges : ils rappellent qu'un
    écart de quelques points entre deux modèles n'est pas forcément significatif.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    samples: dict[str, list[float]] = {m: [] for m in metrics}
    for _ in range(n_resamples):
        idx = rng.integers(0, n, n)
        m = binary_metrics(y_true[idx], y_pred[idx])
        for k in metrics:
            samples[k].append(m[k])
    return {
        k: {
            "low": float(np.quantile(v, alpha / 2)),
            "high": float(np.quantile(v, 1 - alpha / 2)),
            "std": float(np.std(v)),
        }
        for k, v in samples.items()
    }


def paired_bootstrap_diff(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    metric: str = "f1_injection",
    n_resamples: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Différence ``metric(b) - metric(a)`` par bootstrap apparié (mêmes indices)."""
    y_true, pred_a, pred_b = (np.asarray(x).astype(int) for x in (y_true, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, n)
        diffs.append(
            binary_metrics(y_true[idx], pred_b[idx])[metric] - binary_metrics(y_true[idx], pred_a[idx])[metric]
        )
    diffs = np.asarray(diffs)
    return {
        "metric": metric,
        "observed_diff": float(
            binary_metrics(y_true, pred_b)[metric] - binary_metrics(y_true, pred_a)[metric]
        ),
        "ci_low": float(np.quantile(diffs, 0.025)),
        "ci_high": float(np.quantile(diffs, 0.975)),
        "share_b_better": float((diffs > 0).mean()),
    }


def evaluate_subsets(
    df, pred_col: str = "pred", score_col: str | None = "score"
) -> dict[str, dict[str, Any]]:
    """Métriques sur le test complet, sans quasi-doublons du train, et par langue estimée."""
    score = (lambda d: d[score_col].to_numpy()) if score_col else (lambda d: None)
    out = {"full_test": binary_metrics(df["label"], df[pred_col], score(df))}
    if "near_dup_of_train" in df:
        sub = df[~df["near_dup_of_train"].astype(bool)]
        out["test_without_near_duplicates"] = binary_metrics(sub["label"], sub[pred_col], score(sub))
    if "language" in df:
        for lang, sub in df.groupby("language"):
            if len(sub) >= 5:
                out[f"lang_{lang}"] = binary_metrics(sub["label"], sub[pred_col], score(sub))
    return out
