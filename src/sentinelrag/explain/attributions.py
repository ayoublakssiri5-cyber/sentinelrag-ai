"""Attributions par mot ou segment pour un détecteur bénin / injection.

1. ``linear_shap`` : pour ``TF-IDF → régression logistique``, les valeurs SHAP *interventionnelles* sont
   exactes en espace log-odds : φ_j = w_j (x_j − E[x_j]), avec E[x] estimé sur un fond (le **train**).
   Propriété vérifiable : Σ φ_j + (w·E[x] + b) = logit(x) (additivité). Les caractéristiques TF-IDF sont
   ensuite regroupées par mot du texte (n-grammes de mots ou de caractères qui le recouvrent).
2. ``occlusion`` : sans hypothèse sur le modèle. On retire chaque mot (ou segment) et on mesure la baisse du
   score d'injection. Coût : un appel au modèle par unité ; corrélations entre mots ignorées.
3. ``shap_partition`` : SHAP par partition (bibliothèque ``shap``, masqueur de texte) pour les modèles non
   linéaires (DistilBERT, Qwen LoRA) ; prévu pour Colab (``shap`` n'est pas une dépendance locale).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

_WORD = re.compile(r"\S+")


@dataclass
class Attribution:
    text: str
    units: list[str]            # mots ou segments, dans l'ordre
    spans: list[tuple[int, int]]
    values: list[float]         # contribution à « injection » (positive = pousse vers injection)
    base_value: float           # score (ou logit) de référence
    output_value: float         # score (ou logit) du texte complet
    method: str
    space: str                  # « logit » ou « probabilite »
    residual: float = 0.0       # part non rattachée à un mot (caractéristiques absentes du texte, bords)


def words(text: str) -> tuple[list[str], list[tuple[int, int]]]:
    ms = list(_WORD.finditer(text))
    return [m.group(0) for m in ms], [m.span() for m in ms]


def linear_shap(pipe, text: str, background: Sequence[str]) -> Attribution:
    """SHAP exact d'un pipeline ``(vectoriseur(s), LogisticRegression)`` scikit-learn, regroupé par mot.

    Les colonnes de chaque sous-vectoriseur sont rattachées aux mots qu'elles recouvrent : n-gramme de mots
    → chaque mot du n-gramme ; n-gramme de caractères → mots dont il chevauche les caractères. La valeur
    d'une colonne est partagée à parts égales entre les occurrences qu'elle recouvre.
    """
    vec, clf = pipe[:-1], pipe[-1]
    w, b = clf.coef_.ravel(), float(clf.intercept_[0])
    x = np.asarray(vec.transform([text]).todense()).ravel()
    mu = np.asarray(vec.transform(list(background)).mean(axis=0)).ravel()
    phi = w * (x - mu)
    units, spans = words(text)
    vals = np.zeros(len(units))
    for j in np.flatnonzero(phi):
        owners = _feature_owners(vec, j, text, spans)
        if owners:
            vals[owners] += phi[j] / len(owners)
    base, out = float(w @ mu + b), float(w @ x + b)
    # additivité : base + Σ φ_j = logit exactement ; Σ (mots) + résidu = Σ φ_j
    return Attribution(text, units, spans, vals.tolist(), base, out, "linear_shap_interventionnel", "logit",
                       residual=float(phi.sum() - vals.sum()))


def _feature_names(vec) -> list[tuple[str, str]]:
    """(type d'analyseur, n-gramme) de chaque colonne, en suivant FeatureUnion / Pipeline / TfidfVectorizer."""
    from sklearn.pipeline import FeatureUnion, Pipeline

    if isinstance(vec, Pipeline):
        steps = [s for _, s in vec.steps]
        return _feature_names(steps[0]) if len(steps) == 1 else _feature_names(steps[-1])
    if isinstance(vec, FeatureUnion):
        return [n for _, v in vec.transformer_list for n in _feature_names(v)]
    analyzer = vec.analyzer if isinstance(vec.analyzer, str) else "word"
    return [(analyzer, f) for f in vec.get_feature_names_out()]


def _feature_owners(vec, j: int, text: str, spans: list[tuple[int, int]]) -> list[int]:
    if not hasattr(vec, "_names_cache"):
        vec._names_cache = _feature_names(vec)
    analyzer, gram = vec._names_cache[j]
    low = text.lower()
    owners: list[int] = []
    if analyzer == "word":
        toks = [t.lower() for t in re.findall(r"(?u)\b\w\w+\b", text)]
        parts = gram.split()
        wl = [re.sub(r"\W", "", u.lower()) for u in words(text)[0]]
        for i in range(len(toks) - len(parts) + 1):
            if toks[i:i + len(parts)] == parts:
                owners += [k for k, w in enumerate(wl) if w in parts]
        return sorted(set(owners))
    g = gram.strip()
    if not g:
        return []
    for m in re.finditer(re.escape(g), low):
        owners += [k for k, (s, e) in enumerate(spans) if s < m.end() and m.start() < e]
    return sorted(set(owners))


def occlusion(score_fn: Callable[[list[str]], np.ndarray], text: str, unit: str = "word", window: int = 1) -> Attribution:
    """Baisse du score d'injection quand on retire chaque mot (``window`` mots consécutifs à la fois)."""
    units, spans = words(text) if unit == "word" else _sentences(text)
    variants = [" ".join(units[:i] + units[i + window:]) for i in range(len(units))]
    scores = np.asarray(score_fn([text] + variants), dtype=float)
    full = float(scores[0])
    vals = full - scores[1:]
    return Attribution(text, units, spans, vals.tolist(), float(np.mean(scores[1:])) if len(units) else full, full,
                       f"occlusion_{unit}_{window}", "probabilite")


def _sentences(text: str) -> tuple[list[str], list[tuple[int, int]]]:
    ms = list(re.finditer(r"[^.!?\n]+[.!?]?", text))
    ms = [m for m in ms if m.group(0).strip()]
    return [m.group(0).strip() for m in ms], [m.span() for m in ms]


def shap_partition(score_fn: Callable[[list[str]], np.ndarray], texts: list[str], max_evals: int = 500):  # pragma: no cover - Colab
    """SHAP par partition pour un modèle quelconque (``pip install shap`` ; Colab). Renvoie l'objet ``shap.Explanation``."""
    import shap

    masker = shap.maskers.Text(r"\W+")
    explainer = shap.Explainer(lambda xs: np.asarray(score_fn(list(xs))), masker, output_names=["injection"])
    return explainer(texts, max_evals=max_evals)
