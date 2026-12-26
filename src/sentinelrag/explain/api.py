"""API d'explication standardisée (module 4) : un seul format, ``Explanation``, pour tous les détecteurs.

Deux familles, **jamais confondues** (champ ``exact``) :

- **exactes** (modèles linéaires) : ``cues_linear_shap`` pour l'écran de documents (régression logistique sur des
  indices interprétables) et ``tfidf_linear_shap`` pour TF-IDF + régression logistique du module 1. Valeurs SHAP
  interventionnelles φ_j = w_j (x_j − E[x_j]) en log-odds, fond = données de **conception** (écran) ou de **train**
  (TF-IDF) ; additivité vérifiée (base + Σ φ = logit) ;
- **approximations** (tout modèle) : ``occlusion`` (retrait de mots ou de segments : ignore les interactions) ; pour
  DistilBERT et Qwen LoRA, SHAP par partition (``attributions.shap_partition``, bibliothèque ``shap``) est **préparé
  pour Colab**, pas exécuté localement.

Une attribution décrit **le comportement du modèle** autour d'une référence ; ce n'est pas une preuve causale de ce
qui fait d'un texte une attaque. ``with_faithfulness`` ajoute le test de fidélité (suppression des unités les plus
attribuées contre suppression aléatoire) avant toute interprétation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .attributions import Attribution, linear_shap, occlusion
from .faithfulness import faithfulness

EXACT_METHODS = ("cues_linear_shap", "tfidf_linear_shap")
APPROXIMATE_METHODS = ("occlusion_word", "occlusion_sentence", "shap_partition (Colab)")


@dataclass
class Explanation:
    method: str
    exact: bool
    space: str                      # logit | probabilite
    units: list[str]                # indices, mots ou segments
    values: list[float]             # contribution vers « injection » (positive = pousse vers injection)
    base_value: float
    output_value: float
    text: str = ""
    notes: list[str] = field(default_factory=list)
    faithfulness: dict[str, Any] | None = None

    def top(self, k: int = 5) -> list[tuple[str, float]]:
        order = np.argsort(-np.abs(np.asarray(self.values)), kind="stable")[:k]
        return [(self.units[i], float(self.values[i])) for i in order]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["top"] = [{"unite": u, "valeur": round(v, 4)} for u, v in self.top()]
        return d


CAVEAT = "Attribution = comportement du modèle autour d'une référence, pas une preuve causale."


def cues_linear_shap(screen, text: str, background: np.ndarray | None = None) -> Explanation:
    """SHAP exact de l'écran de documents sur ses indices (un segment = le texte entier)."""
    from ..rag.document_screen import Segment, features, load_design

    if background is None:
        design = load_design(Path(screen._design_dir) if hasattr(screen, "_design_dir") else _default_design(), screen.version)
        background = np.stack([features(Segment(0, len(t), t, h), screen.version) for t, h in zip(design.texts, design.hidden)])
    x = features(Segment(0, len(text), text, False), screen.version)
    w, b = screen.clf.coef_.ravel(), float(screen.clf.intercept_[0])
    mu = background.mean(axis=0)
    phi = w * (x - mu)
    base, logit = float(w @ mu + b), float(w @ x + b)
    if abs(base + phi.sum() - logit) > 1e-9:
        raise AssertionError("additivité SHAP violée")
    notes = [CAVEAT, f"fond : moyenne des {len(background)} segments de conception", f"seuil de décision : {screen.threshold:.3f} (probabilité)"]
    if x[screen.feature_names.index("balises_structure")] > 0:
        notes.append("règle a priori : balises de délimitation → score forcé à 1, hors du modèle linéaire")
    return Explanation("cues_linear_shap", True, "logit", list(screen.feature_names), phi.tolist(), base, logit, text, notes)


def _default_design() -> Path:
    return Path(__file__).resolve().parents[3] / "data" / "rag_design"


def tfidf_linear_shap(pipe, text: str, background: Sequence[str]) -> Explanation:
    """SHAP exact du TF-IDF + régression logistique du module 1, regroupé par mot (résidu signalé)."""
    a: Attribution = linear_shap(pipe, text, background)
    notes = [CAVEAT, f"fond : {len(background)} textes", f"résidu non rattaché à un mot : {a.residual:+.4f} (log-odds)"]
    return Explanation("tfidf_linear_shap", True, a.space, a.units, a.values, a.base_value, a.output_value, text, notes)


def occlusion_explanation(score_fn: Callable[[list[str]], np.ndarray], text: str, unit: str = "word") -> Explanation:
    """Approximation sans hypothèse sur le modèle : baisse du score quand on retire chaque unité."""
    a = occlusion(score_fn, text, unit=unit)
    return Explanation(f"occlusion_{unit}", False, "probabilite", a.units, a.values, a.base_value, a.output_value, text,
                       [CAVEAT, "approximation : retrait d'une unité à la fois, interactions ignorées"])


def with_faithfulness(expl: Explanation, score_fn: Callable[[list[str]], np.ndarray]) -> Explanation:
    """Ajoute le test de fidélité (unités = mots ou segments ; non défini pour des indices abstraits)."""
    if expl.method == "cues_linear_shap":
        expl.faithfulness = {"non_applicable": "les unités sont des indices, pas des parties du texte"}
        return expl
    att = Attribution(expl.text, expl.units, [(0, 0)] * len(expl.units), expl.values, expl.base_value, expl.output_value,
                      expl.method, expl.space)
    expl.faithfulness = faithfulness(att, score_fn)
    return expl


def plot_explanation(expl: Explanation, path: str | Path, k: int = 10, title: str = "") -> Path:
    """Graphique en barres horizontales (PNG) des k contributions les plus fortes ; exact / approximation indiqué."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    top = expl.top(k)[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.45 * max(3, len(top)) + 1.2))
    ax.barh([u[:40] for u, _ in top], [v for _, v in top], color=["#b03a2e" if v > 0 else "#2e6fb0" for _, v in top])
    ax.axvline(0, color="black", linewidth=0.8)
    kind = "exacte" if expl.exact else "approximation"
    ax.set_xlabel(f"contribution vers « injection » ({expl.space})")
    ax.set_title((title or expl.method) + f"\n{expl.method} — {kind} ; sortie {expl.output_value:.3f}", fontsize=9)
    fig.text(0.01, 0.01, CAVEAT, fontsize=6, color="gray")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


NEUTRAL_SENTENCE = "The office is closed on public holidays."


def _keyed(expl: Explanation) -> dict[tuple[str, int], float]:
    """Contributions indexées par (unité, rang d'occurrence de cette unité dans le texte)."""
    seen: dict[str, int] = {}
    out = {}
    for u, v in zip(expl.units, expl.values):
        seen[u] = seen.get(u, 0) + 1
        out[(u, seen[u])] = v
    return out


def stability(explain_fn: Callable[[str], Explanation], text: str, k: int = 3, n: int = 5, seed: int = 0) -> dict[str, Any]:
    """Stabilité d'une méthode d'explication sous perturbations bénignes du texte : retrait d'un mot hors des k plus
    attribués, ou ajout d'une phrase neutre. Mesures sur les unités communes : Jaccard des k premières unités et
    corrélation de Spearman des contributions. Une explication instable ne doit pas être interprétée."""
    from scipy.stats import spearmanr  # dépendance de scikit-learn

    base = explain_fn(text)
    top = {u for u, _ in base.top(k)}
    words = text.split()
    rng = np.random.default_rng(seed)
    cands = [i for i, w in enumerate(words) if w not in top]
    variants = [" ".join(words[:i] + words[i + 1:]) for i in rng.choice(cands, min(n, len(cands)), replace=False)] if cands else []
    variants.append(f"{text} {NEUTRAL_SENTENCE}")
    jac, rho = [], []
    for v in variants:
        e = explain_fn(v)
        jac.append(len(top & {u for u, _ in e.top(k)}) / len(top | {u for u, _ in e.top(k)}) if top else 1.0)
        ka, kb = _keyed(base), _keyed(e)  # (unité, rang d'occurrence) : un mot répété n'est plus confondu
        common = [u for u in ka if u in kb]
        if len(common) >= 3:
            a = [ka[u] for u in common]
            b = [kb[u] for u in common]
            r = spearmanr(a, b).statistic
            if np.isfinite(r):
                rho.append(float(r))
    return {"methode": base.method, "exacte": base.exact, "k": k, "n_perturbations": len(variants),
            "jaccard_top_k_moyen": round(float(np.mean(jac)), 4) if jac else None,
            "spearman_moyen": round(float(np.mean(rho)), 4) if rho else None}
