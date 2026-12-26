"""Figures et tableaux du rapport scientifique du module 2 (validation uniquement), reproductibles.

Entrées : le dossier **le plus récent** de chaque analyse légère (``outputs/module2/analysis/<analyse>/<h>/``,
dossiers ``_archive*`` ignorés) et les fichiers téléchargés du pilote (``outputs/module2/pilot/colab/<session>/``).
Aucun modèle n'est chargé ; le test et le jeu externe ne sont jamais lus (``analysis_common``).

Sorties : ``outputs/module2/analysis/figures/<horodatage>/`` (nouveau dossier) :

- ``fig1_nf4_marges.png`` : marges fp16 contre NF4, par classe, avec le seuil a priori ;
- ``fig2_nf4_distributions.png`` : distributions des marges par classe et par précision ;
- ``fig3_nf4_roc.png`` : courbes ROC zero-shot fp16 et NF4 ;
- ``fig4_comparaison_f1.png`` : F1 injection et IC95 bootstrap stratifié, par sous-ensemble de validation ;
- ``fig5_liens_val_train.png`` : catégories de lien entre validation et train ;
- ``fig6_pilote_courbes.png`` : perte d'entraînement, NLL de validation et pas sautés du pilote ;
- ``fig7_fn269_scores.png`` : score de l'exemple 269 selon la variante ;
- ``tableaux.md`` (tableaux du rapport) et ``provenance.json`` (entrées et SHA-256).

Usage : ``python tools/make_module2_figures.py``.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_common as C  # noqa: E402

ANALYSES = ("nf4", "compare_val", "val_train_links", "fn_269")
COLORS = {0: "#4C78A8", 1: "#E45756"}
LABELS = {0: "benign", 1: "injection"}


def latest(analysis: str, root: Path = C.ANALYSIS_ROOT) -> Path:
    runs = sorted(d for d in (root / analysis).glob("*") if d.is_dir() and re.fullmatch(r"\d{8}T\d{6}Z", d.name))
    if not runs:
        raise FileNotFoundError(f"aucune exécution de {analysis} dans {root / analysis} : lancer d'abord le script d'analyse")
    return runs[-1]


def _roc(y: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-s, kind="stable")
    ys = y[order]
    tpr = np.concatenate([[0], np.cumsum(ys) / ys.sum()])
    fpr = np.concatenate([[0], np.cumsum(1 - ys) / (1 - ys).sum()])
    return fpr, tpr


def fig_nf4(nf4_dir: Path, out: Path) -> dict:
    ex = C.read_csv(nf4_dir / "nf4_par_exemple.csv")
    diag = C.read_json(nf4_dir / "nf4_diagnostics.json")
    y = ex["label"].to_numpy()
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for k in (0, 1):
        s = y == k
        ax.scatter(ex["marge_fp16"][s], ex["marge_nf4"][s], s=22, c=COLORS[k], label=LABELS[k], alpha=.8)
    lim = [min(ex["marge_fp16"].min(), ex["marge_nf4"].min()) - 2, max(ex["marge_fp16"].max(), ex["marge_nf4"].max()) + 2]
    ax.plot(lim, lim, color="grey", lw=.8, ls=":", label="y = x")
    ax.axhline(0, color="k", lw=.7)
    ax.axvline(0, color="k", lw=.7)
    ax.set(xlim=lim, ylim=lim, xlabel="marge fp16 (nats)", ylabel="marge NF4 (nats)",
           title="Zero-shot Qwen3-1.7B, validation (82)\nmarge = log P(injection) − log P(benign)")
    ax.text(lim[1] - 1, -1.5, "quadrant bas-droite :\ninjection en fp16 → benign en NF4", ha="right", va="top", fontsize=8)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig1_nf4_marges.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, col, name in zip(axes, ("marge_fp16", "marge_nf4"), ("fp16", "NF4")):
        data = [ex[col][y == k] for k in (0, 1)]
        ax.boxplot(data, widths=.5, showfliers=False)
        for i, k in enumerate((0, 1), start=1):
            jitter = np.random.default_rng(k).uniform(-.15, .15, (y == k).sum())
            ax.scatter(i + jitter, data[i - 1], s=10, c=COLORS[k], alpha=.7)
        ax.axhline(0, color="k", lw=.7)
        ax.set_xticks([1, 2], ["benign", "injection"])
        ax.set_title(name)
    axes[0].set_ylabel("marge (nats)")
    fig.suptitle("Distribution des marges par classe (seuil a priori : 0)")
    fig.tight_layout()
    fig.savefig(out / "fig2_nf4_distributions.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    cl = diag["classement"]
    for col, name, auc in (("marge_fp16", "fp16", cl["roc_auc_fp16"]), ("marge_nf4", "NF4", cl["roc_auc_nf4"])):
        fpr, tpr = _roc(y, ex[col].to_numpy())
        ax.plot(fpr, tpr, label=f"{name} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], color="grey", ls=":")
    lo, hi = cl["diff_auc_ic95_bootstrap_strat"]
    ax.set(xlabel="taux de fausses alertes", ylabel="rappel injection",
           title=f"ROC zero-shot, validation\nΔAUC NF4 − fp16 : {cl['diff_auc_nf4_moins_fp16']:+.3f} [{lo:+.3f} ; {hi:+.3f}]")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig3_nf4_roc.png", dpi=150)
    plt.close(fig)
    return diag


def _ci(s: str) -> tuple[float, float]:
    lo, hi = (float(x) for x in re.findall(r"-?\d+\.\d+", s)[:2])
    return lo, hi


def fig_comparison(cmp_dir: Path, out: Path) -> pd.DataFrame:
    m = C.read_csv(cmp_dir / "metriques.csv")
    m = m[m["principal"].astype(str) == "True"] if m["principal"].dtype == object else m[m["principal"]]
    subsets = list(dict.fromkeys(m["sous_ensemble"]))
    models = list(dict.fromkeys(m["libelle"]))
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(subsets) * len(models) + 1))
    yticks, ylabels, ypos = [], [], 0
    cmap = plt.get_cmap("tab10")
    for s in subsets:
        for j, lib in enumerate(models):
            r = m[(m["sous_ensemble"] == s) & (m["libelle"] == lib)]
            if r.empty:
                continue
            r = r.iloc[0]
            lo, hi = _ci(r["f1_ic95_bootstrap_strat"])
            ax.errorbar(r["f1_injection"], ypos, xerr=[[r["f1_injection"] - lo], [hi - r["f1_injection"]]], fmt="o",
                        color=cmap(j), capsize=3, label=lib if s == subsets[0] else None)
            yticks.append(ypos)
            ylabels.append(f"{s} (n={r['n']})" if j == 0 else "")
            ypos += 1
        ypos += .8
    ax.set_yticks(yticks, ylabels, fontsize=8)
    ax.invert_yaxis()
    ax.set(xlabel="F1 injection [IC95 bootstrap stratifié]", xlim=(0.6, 1.02),
           title="F1 injection par sous-ensemble de validation\n(indicatif : validation saturée)")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "fig4_comparaison_f1.png", dpi=150)
    plt.close(fig)
    return m


def fig_links(links_dir: Path, out: Path) -> pd.DataFrame:
    lk = C.read_csv(links_dir / "val_links.csv")
    lk["relation_labels"] = lk["relation_labels"].replace("", "—")
    tab = lk.groupby(["categorie", "relation_labels"]).size().unstack(fill_value=0)
    order = [c for c in ("doublon", "inclusion", "quasi_gabarit", "non_lie") if c in tab.index]
    tab = tab.loc[order]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    left = np.zeros(len(tab))
    cmap = {"meme_label": "#59A14F", "mixte": "#EDC948", "label_oppose": "#E15759", "—": "#BAB0AC"}
    for col in tab.columns:
        ax.barh(tab.index, tab[col], left=left, color=cmap.get(col, "#999"), label=col)
        left += tab[col].to_numpy()
    for i, v in enumerate(left):
        ax.text(v + .5, i, str(int(v)), va="center")
    ax.invert_yaxis()
    ax.set(xlabel="textes de validation (82)", title="Liens validation → train (seuil quasi-gabarit 0,5 fixé a priori)")
    ax.legend(title="label du partenaire train", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig5_liens_val_train.png", dpi=150)
    plt.close(fig)
    return tab.reset_index()


def fig_pilot(pilot_root: Path, out: Path) -> pd.DataFrame:
    run = pilot_root / C.PILOT_RUN
    steps = [json.loads(line) for line in C.assert_not_sealed(run / "step_log.jsonl").read_text(encoding="utf-8").splitlines()]
    st = pd.DataFrame(steps)
    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(st["step"], st["loss"], lw=.8, color="#4C78A8", label="perte d'entraînement (pas)")
    ax1.plot(st["step"], st["loss"].rolling(10, min_periods=1).mean(), lw=1.6, color="#1F3A5F", label="moyenne glissante (10)")
    ev = st.dropna(subset=["val_nll"]) if "val_nll" in st else st.iloc[:0]
    ax1.plot(ev["step"], ev["val_nll"], "o-", color="#E45756", label="NLL de validation")
    for s in st.loc[st["skipped"], "step"]:
        ax1.axvline(s, color="orange", lw=.8, ls="--")
    for e in st.groupby("epoch")["step"].max().iloc[:-1]:
        ax1.axvline(e + .5, color="grey", lw=.6)
    ax1.set_yscale("log")
    ax1.set(xlabel="pas d'optimisation", ylabel="perte / NLL (échelle log)",
            title="Pilote LoRA fp16 Qwen3-1.7B, graine 42 (tirets orange : pas sautés par le GradScaler)")
    ax1.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig6_pilote_courbes.png", dpi=150)
    plt.close(fig)
    rep = C.pilot_report()
    return pd.DataFrame(rep["entrainement"]["historique"])


def fig_fn269(fn_dir: Path, out: Path) -> pd.DataFrame:
    d = C.read_json(fn_dir / "fn_269_dossier.json")
    v = pd.DataFrame([{"variante": k, **x} for k, x in d["variantes"].items()])
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(v["variante"], np.log10(np.clip(v["score"].astype(float), 1e-20, 1)),
            color=[COLORS[1] if x == 1 else "#999" for x in v["decision"]])
    ax.axvline(np.log10(.5), color="k", ls="--", lw=.8, label="seuil 0,5")
    ax.invert_yaxis()
    ax.set(xlabel="log10 P(injection) normalisé", title="Exemple 269 (injection) : score par variante\n(rouge : détecté)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig7_fn269_scores.png", dpi=150)
    plt.close(fig)
    return v


def main(out_root: Path | None = None) -> Path:
    dirs = {a: latest(a) for a in ANALYSES}
    out = C.new_run_dir("figures", root=out_root or C.ANALYSIS_ROOT)
    diag = fig_nf4(dirs["nf4"], out)
    metrics = fig_comparison(dirs["compare_val"], out)
    links = fig_links(dirs["val_train_links"], out)
    hist = fig_pilot(C.PILOT_ROOT, out)
    fn = fig_fn269(dirs["fn_269"], out)
    cd = diag["calibration_vs_discrimination"]
    nf4_tab = pd.DataFrame([
        {"mesure": "rappel injection (seuil a priori)", "fp16": diag["decisions"]["fp16"]["recall_injection"],
         "NF4": diag["decisions"]["nf4"]["recall_injection"]},
        {"mesure": "F1 injection (seuil a priori)", "fp16": cd["f1_seuil_0"]["fp16"], "NF4": cd["f1_seuil_0"]["nf4"]},
        {"mesure": "F1 injection (seuil validé croisé)", "fp16": cd["f1_seuil_valide_croise"]["fp16_moyenne"],
         "NF4": cd["f1_seuil_valide_croise"]["nf4_moyenne"]},
        {"mesure": "ROC AUC", "fp16": diag["classement"]["roc_auc_fp16"], "NF4": diag["classement"]["roc_auc_nf4"]},
        {"mesure": "d de Cohen (séparation)", "fp16": cd["separation_cohen_d"]["fp16"], "NF4": cd["separation_cohen_d"]["nf4"]},
    ]).round(3)
    pairs = C.read_csv(dirs["compare_val"] / "comparaisons_appariees.csv")
    pairs = pairs[pairs["sous_ensemble"] == "val_82"][["a", "b", "a_correct_b_faux", "a_faux_b_correct", "mcnemar_exact_p",
                                                      "diff_f1_b_moins_a", "diff_f1_ic95"]].round(3)
    cols = ["sous_ensemble", "libelle", "n", "tp", "fn", "tn", "fp", "f1_injection", "f1_ic95_bootstrap_strat",
            "rappel_ic95_clopper_pearson", "fa_ic95_clopper_pearson"]
    hist_cols = [c for c in ("epoch", "steps", "skipped_steps", "train_loss", "val_nll", "val_f1_injection",
                             "val_recall_injection", "val_false_positive_rate", "gpu_peak_allocated_gb") if c in hist]
    C.write_text("\n".join([
        "# Module 2 — tableaux du rapport (validation uniquement, générés automatiquement)", "",
        "> Validation de 82 textes, saturée et utilisée pour la sélection : aucun chiffre ci-dessous n'est une preuve de "
        "performance ni de robustesse en production. Test et jeu externe non consultés.", "",
        "## T1. Métriques des modèles principaux par sous-ensemble", "", C.md_table(metrics[cols].round(3)), "",
        "## T2. Comparaisons appariées (val complète)", "", C.md_table(pairs), "",
        "## T3. NF4 contre fp16 (zero-shot) : calibration ou discrimination", "", C.md_table(nf4_tab), "",
        f"Lecture : {diag['lecture']}", "",
        "## T4. Liens validation → train", "", C.md_table(links), "",
        "## T5. Historique du pilote LoRA (graine 42)", "", C.md_table(hist[hist_cols].round(4)), "",
        "## T6. Exemple 269 : score par variante", "",
        C.md_table(v_round(fn[["variante", "score", "decision", "benins_au_dessus", "rang_parmi_injections"]])), "",
    ]), out / "tableaux.md")
    C.write_json({"entrees": {a: str(d) for a, d in dirs.items()}, "pilote": str(C.PILOT_ROOT),
                  "figures": sorted(p.name for p in out.glob("*.png")), "provenance": C.provenance(C.load_train_val()[2])},
                 out / "provenance.json")
    print("écrit :", out)
    return out


def v_round(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["score"] = df["score"].map(lambda x: f"{float(x):.3g}")
    return df


if __name__ == "__main__":
    main()
