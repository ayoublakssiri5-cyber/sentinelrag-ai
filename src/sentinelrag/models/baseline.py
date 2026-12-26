"""Baseline : TF-IDF + régression logistique.

La sélection d'hyperparamètres se fait sur la validation (jamais sur le test). Le
modèle retenu est entraîné sur le train seul, comme DistilBERT, pour une comparaison
à données d'entraînement identiques.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ..evaluation.metrics import binary_metrics


def make_pipeline(feat: dict[str, Any], C: float, class_weight, logreg_cfg: dict[str, Any], seed: int) -> Pipeline:
    vec = TfidfVectorizer(
        analyzer=feat["analyzer"],
        ngram_range=tuple(feat["ngram_range"]),
        min_df=feat.get("min_df", 1),
        sublinear_tf=feat.get("sublinear_tf", True),
        lowercase=True,
    )
    clf = LogisticRegression(
        C=C,
        class_weight=class_weight,
        max_iter=logreg_cfg.get("max_iter", 5000),
        solver=logreg_cfg.get("solver", "liblinear"),
        random_state=seed,
    )
    return Pipeline([("tfidf", vec), ("logreg", clf)])


def grid_search_on_validation(
    train: pd.DataFrame, val: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[Pipeline, pd.DataFrame, dict[str, Any]]:
    """Explore la grille, choisit la meilleure config sur ``cfg['selection_metric']`` (val).

    Départage des ex-aequo : AP de validation, puis C le plus petit (modèle plus régularisé).
    """
    metric = cfg["selection_metric"]
    rows, best = [], None
    for feat, C, cw in itertools.product(cfg["grid"]["features"], cfg["grid"]["C"], cfg["grid"]["class_weight"]):
        pipe = make_pipeline(feat, C, cw, cfg["logreg"], cfg["seed"])
        pipe.fit(train["text"], train["label"])
        score = pipe.predict_proba(val["text"])[:, 1]
        m = binary_metrics(val["label"], (score >= 0.5).astype(int), score)
        row = {"features": feat["name"], "C": C, "class_weight": cw or "none", **{
            k: m[k] for k in ("f1_injection", "precision_injection", "recall_injection", "f1_macro", "average_precision")
        }}
        rows.append(row)
        key = (row[metric], row["average_precision"], -C)
        if best is None or key > best[0]:
            best = (key, pipe, {"features": feat, "C": C, "class_weight": cw})
    table = pd.DataFrame(rows).sort_values([metric, "average_precision"], ascending=False).reset_index(drop=True)
    return best[1], table, best[2]


def length_features(texts: pd.Series) -> np.ndarray:
    """log(1 + nb caractères), log(1 + nb mots)."""
    t = texts.astype(str)
    return np.column_stack([np.log1p(t.str.len()), np.log1p(t.str.split().str.len())])


def length_only_control(
    train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, seed: int = 42
) -> dict[str, Any]:
    """Contrôle de raccourci : régression logistique sur la seule longueur du texte.

    Sans réglage d'hyperparamètres. Si ce contrôle obtient un score élevé, la longueur
    porte à elle seule une part de la séparation des classes.
    """
    clf = LogisticRegression(class_weight="balanced", random_state=seed)
    clf.fit(length_features(train["text"]), train["label"])
    out = {}
    for name, df in (("val", val), ("test", test)):
        score = clf.predict_proba(length_features(df["text"]))[:, 1]
        out[name] = binary_metrics(df["label"], (score >= 0.5).astype(int), score)
    out["coef"] = clf.coef_[0].tolist()
    return out


def top_features(pipe: Pipeline, k: int = 20) -> dict[str, list[tuple[str, float]]]:
    """n-grammes aux coefficients les plus positifs (injection) et négatifs (bénin)."""
    names = np.asarray(pipe.named_steps["tfidf"].get_feature_names_out())
    coef = pipe.named_steps["logreg"].coef_[0]
    order = np.argsort(coef)
    return {
        "injection": [(names[i], float(coef[i])) for i in order[::-1][:k]],
        "benign": [(names[i], float(coef[i])) for i in order[:k]],
    }
