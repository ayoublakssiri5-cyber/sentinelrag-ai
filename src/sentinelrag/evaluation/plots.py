"""Graphiques matplotlib (PNG, mode clair) pour le rapport.

Palette : catégorielle validée (bleu = TF-IDF, orange = DistilBERT ; aqua = bénin,
violet = injection), rampe bleue séquentielle pour les matrices de confusion.
Les valeurs sont toujours écrites en encre neutre, jamais dans la couleur de la série.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
MODEL_COLORS = {"tfidf_logreg": "#2a78d6", "distilbert": "#eb6834"}
MODEL_LABELS = {"tfidf_logreg": "TF-IDF + LogReg", "distilbert": "DistilBERT"}
CLASS_COLORS = {0: "#1baf7a", 1: "#6250d6"}
CLASS_LABELS = {0: "bénin (0)", 1: "injection (1)"}
BLUES = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
)


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "font.size": 10,
            "legend.frameon": False,
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def _save(fig, path: str | Path | None):
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
    return fig


def plot_class_distribution(counts: dict[str, dict[int, int]], path=None):
    """Barres groupées : effectifs par split et par classe."""
    apply_style()
    splits = list(counts)
    x = np.arange(len(splits))
    w = 0.38
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for i, lab in enumerate((0, 1)):
        vals = [counts[s].get(lab, 0) for s in splits]
        bars = ax.bar(x + (i - 0.5) * w, vals, w - 0.02, color=CLASS_COLORS[lab], label=CLASS_LABELS[lab])
        ax.bar_label(bars, padding=2, color=INK_2, fontsize=9)
    ax.set_xticks(x, splits)
    ax.set_ylabel("nombre d'exemples")
    ax.set_title("Répartition des classes par split")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    return _save(fig, path)


def plot_length_distribution(df, col: str = "n_words", path=None):
    """Histogrammes superposés des longueurs, par classe."""
    apply_style()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    # longue traîne (quelques textes > 500 mots) : classes logarithmiques
    bins = np.logspace(0, np.log10(max(df[col].max(), 2)) + 0.05, 28)
    for lab in (0, 1):
        vals = df.loc[df["label"] == lab, col].clip(lower=1)
        ax.hist(vals, bins=bins, color=CLASS_COLORS[lab], alpha=0.25)
        ax.hist(vals, bins=bins, color=CLASS_COLORS[lab], histtype="step", linewidth=2,
                label=f"{CLASS_LABELS[lab]} — médiane {vals.median():.0f}")
    ax.set_xscale("log")
    ax.set_xlabel("nombre de mots (échelle log)" if col == "n_words" else col)
    ax.set_ylabel("nombre d'exemples")
    ax.set_title("Longueur des textes par classe (train + val)")
    ax.legend()
    return _save(fig, path)


def plot_confusion(cm: dict[str, int], title: str, ax=None, path=None):
    """Matrice de confusion annotée (effectifs + pourcentage de la ligne)."""
    apply_style()
    mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.imshow(mat, cmap=BLUES, vmin=0, vmax=max(mat.max(), 1))
    ax.grid(False)
    row = mat.sum(axis=1, keepdims=True).clip(min=1)
    for i in range(2):
        for j in range(2):
            dark = mat[i, j] > 0.55 * mat.max()
            ax.text(j, i, f"{mat[i, j]}\n({mat[i, j] / row[i, 0]:.0%})", ha="center", va="center",
                    color="#ffffff" if dark else INK, fontsize=10)
    ax.set_xticks([0, 1], ["bénin", "injection"])
    ax.set_yticks([0, 1], ["bénin", "injection"])
    ax.set_xlabel("prédit")
    ax.set_ylabel("réel")
    ax.set_title(title)
    for s in ax.spines.values():
        s.set_visible(False)
    return _save(fig, path) if fig is not None else ax


def plot_metric_comparison(results: dict[str, dict], metrics: Sequence[str], path=None):
    """Barres groupées par métrique, une couleur par modèle, barres d'erreur = IC 95 %.

    ``results[model] = {"values": {metric: v}, "ci": {metric: {"low", "high"}}}``.
    """
    apply_style()
    labels = {
        "precision_injection": "Précision\ninjection",
        "recall_injection": "Rappel\ninjection",
        "f1_injection": "F1\ninjection",
        "f1_macro": "F1\nmacro",
    }
    models = list(results)
    x = np.arange(len(metrics))
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for i, m in enumerate(models):
        vals = np.array([results[m]["values"][k] for k in metrics])
        ci = results[m].get("ci") or {}
        lo = np.array([vals[j] - ci[k]["low"] if k in ci else 0 for j, k in enumerate(metrics)])
        hi = np.array([ci[k]["high"] - vals[j] if k in ci else 0 for j, k in enumerate(metrics)])
        pos = x + (i - (len(models) - 1) / 2) * w
        ax.bar(pos, vals, w - 0.03, color=MODEL_COLORS.get(m), label=MODEL_LABELS.get(m, m))
        ax.errorbar(pos, vals, yerr=[lo, hi], fmt="none", ecolor=INK_2, elinewidth=1, capsize=3)
        for p, v in zip(pos, vals):
            ax.text(p, 0.02, f"{v:.2f}", ha="center", va="bottom", color="#ffffff", fontsize=9,
                    fontweight="bold")
    ax.set_xticks(x, [labels.get(k, k) for k in metrics])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score (test officiel)")
    ax.set_title("Comparaison des modèles sur le test (IC bootstrap 95 %)", pad=28)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=len(models))
    return _save(fig, path)


def plot_pr_curves(curves: dict[str, tuple[np.ndarray, np.ndarray, float]], path=None):
    """Courbes précision-rappel ; ``curves[model] = (precision, recall, AP)``."""
    apply_style()
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for m, (prec, rec, ap) in curves.items():
        ax.plot(rec, prec, color=MODEL_COLORS.get(m), linewidth=2,
                label=f"{MODEL_LABELS.get(m, m)} (AP = {ap:.3f})", drawstyle="steps-post")
    ax.set_xlabel("rappel (injection)")
    ax.set_ylabel("précision (injection)")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.03)
    ax.set_title("Courbes précision-rappel (test)")
    ax.legend(loc="lower left")
    return _save(fig, path)


def plot_language_breakdown(rows: list[dict], path=None,
                            title: str = "Test officiel par langue — petits effectifs"):
    """Rappel injection et taux de fausses alertes par langue estimée, un groupe de barres par modèle.

    ``rows`` : dicts avec ``model``, ``language``, ``n``, ``support_injection``,
    ``recall_injection``, ``false_positive_rate``.
    """
    apply_style()
    langs = sorted({r["language"] for r in rows})
    models = list(dict.fromkeys(r["model"] for r in rows))
    get = {(r["model"], r["language"]): r for r in rows}
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    x = np.arange(len(langs))
    w = 0.8 / len(models)
    for ax, metric, subtitle in ((axes[0], "recall_injection", "Rappel injection (↑)"),
                              (axes[1], "false_positive_rate", "Taux de fausses alertes (↓)")):
        # métrique non définie sans exemple de la classe concernée (pas de bénin -> pas de FPR)
        support = "support_benign" if metric == "false_positive_rate" else "support_injection"
        for i, m in enumerate(models):
            vals = [get[(m, l)][metric] if (m, l) in get and get[(m, l)][support] > 0 else np.nan
                    for l in langs]
            pos = x + (i - (len(models) - 1) / 2) * w
            bars = ax.bar(pos, np.nan_to_num(vals), w - 0.03, color=MODEL_COLORS.get(m), label=MODEL_LABELS.get(m, m))
            ax.bar_label(bars, labels=["n/d" if np.isnan(v) else f"{v:.2f}" for v in vals],
                         padding=2, color=INK_2, fontsize=8)
        ref = {l: get.get((models[0], l)) for l in langs}
        ax.set_xticks(x, [f"{l}\nn={ref[l]['n']} (inj. {ref[l]['support_injection']})" if ref[l] else l
                          for l in langs])
        ax.set_ylim(0, 1.12)
        ax.set_title(subtitle)
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncols=len(models))
    fig.suptitle(title, color=INK, fontsize=11, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, path)


def plot_training_history(histories: dict[int, list[dict]], path=None):
    """Perte d'entraînement / validation et F1 injection (validation) par époque et graine."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    seed_colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
    for i, (seed, hist) in enumerate(histories.items()):
        c = seed_colors[i % len(seed_colors)]
        ep = [h["epoch"] for h in hist]
        axes[0].plot(ep, [h["train_loss"] for h in hist], color=c, linewidth=2, label=f"train (seed {seed})")
        axes[0].plot(ep, [h["val_loss"] for h in hist], color=c, linewidth=2, linestyle="--",
                     label=f"val (seed {seed})")
        axes[1].plot(ep, [h["val_f1_injection"] for h in hist], color=c, linewidth=2, marker="o",
                     markersize=5, label=f"seed {seed}")
    axes[0].set_title("Perte (trait plein = train, tirets = val)")
    axes[0].set_xlabel("époque")
    axes[0].set_ylabel("cross-entropy")
    axes[1].set_title("F1 injection sur la validation")
    axes[1].set_xlabel("époque")
    axes[1].set_ylim(0, 1.02)
    axes[0].legend(fontsize=8, ncols=1)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, path)
