"""Comparaison appariée LoRA / DistilBERT / TF-IDF sur la validation (82 textes), sans aucun modèle chargé.

Les prédictions existantes sont alignées par ``orig_index`` (``analysis_common.load_predictions``). Les
intervalles sont choisis pour un **petit échantillon** à métriques proches de 1 :

- rappel injection, taux de fausses alertes, accuracy : intervalles **exacts de Clopper-Pearson** et de
  **Wilson** (le bootstrap percentile s'effondre sur [1, 1] quand il n'y a aucune erreur) ;
- F1 injection et différences appariées de F1 et d'accuracy : **bootstrap stratifié par classe**
  (30 injections et 52 bénins conservés à chaque tirage), 10 000 tirages, graine 0 ;
- désaccords entre deux modèles : **test de McNemar exact** (binomial bilatéral sur les paires discordantes).
  Avec 82 textes, il faut au moins 6 désaccords tous dans le même sens pour atteindre p < 0,05 : le nombre de
  désaccords observé est donc donné à côté de chaque p-valeur.

Sous-ensembles : val complète, non liés par inclusion (définition du notebook 06), non liés au sens strict,
liés de même label, liés de label opposé ou mixte (catégories de ``audit_val_links``).

Toutes les sélections (époque du pilote, graine DistilBERT, grille TF-IDF) ont été faites **sur cette
validation** : ces chiffres sont optimistes pour tous les modèles et ne remplacent pas l'évaluation finale.

Usage : ``python tools/compare_val_models.py`` → ``outputs/module2/analysis/compare_val/<horodatage>/``.
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_common as C  # noqa: E402
from audit_val_links import link_table  # noqa: E402

from sentinelrag.evaluation.metrics import binary_metrics  # noqa: E402

MAIN = {"lora_fp16_s42": "LoRA Qwen3-1.7B (pilote, ép. 3)", "distilbert_s44": "DistilBERT graine 44 (module 1)",
        "tfidf_logreg": "TF-IDF + LogReg (module 1)"}
REFS = {"zero_shot_1.7B": "Zero-shot Qwen3-1.7B", "few_shot_seed0": "Few-shot tirage 0",
        "few_shot_seed1": "Few-shot tirage 1", "few_shot_seed2": "Few-shot tirage 2",
        "lora_fp16_s42_epoch1": "LoRA ép. 1", "lora_fp16_s42_epoch2": "LoRA ép. 2"}
PAIRS = [*combinations(MAIN, 2), ("zero_shot_1.7B", "lora_fp16_s42")]
N_BOOT, SEED, ALPHA = 10_000, 0, 0.05


def clopper_pearson(k: int, n: int, alpha: float = ALPHA) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k == 0 else stats.beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


def wilson(k: int, n: int, alpha: float = ALPHA) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(max(0.0, c - h)), float(min(1.0, c + h))


def mcnemar_exact(b: int, c: int) -> float:
    return 1.0 if b + c == 0 else float(stats.binomtest(b, b + c, 0.5).pvalue)


def min_discordant_for_significance(alpha: float = ALPHA) -> int:
    n = 1
    while mcnemar_exact(0, n) >= alpha:
        n += 1
    return n


def stratified_indices(y: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Matrice ``n_boot × len(y)`` d'indices tirés avec remise **dans chaque classe** (effectifs conservés)."""
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.choice(np.flatnonzero(y == k), size=(n_boot, int((y == k).sum())))
                           for k in (0, 1) if (y == k).any()], axis=1)


def f1_inj(y: np.ndarray, p: np.ndarray) -> np.ndarray | float:
    """F1 injection ; vectorisée sur le dernier axe (une ligne par tirage bootstrap)."""
    tp = ((p == 1) & (y == 1)).sum(-1)
    d = (p == 1).sum(-1) + (y == 1).sum(-1)
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)


def boot(y: np.ndarray, preds: list[np.ndarray], fn, n: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    idx = stratified_indices(y, n, seed)
    return np.asarray(fn(y[idx], *[p[idx] for p in preds]), dtype=float)


def model_metrics(y: np.ndarray, p: np.ndarray, s: np.ndarray) -> dict:
    m = binary_metrics(y, p, s if len(np.unique(y)) == 2 else None)
    cm = m["confusion_matrix"]
    n_inj, n_ben = cm["tp"] + cm["fn"], cm["tn"] + cm["fp"]
    f1b = boot(y, [p], f1_inj) if n_inj else np.array([np.nan])
    out = {"n": m["n"], "injections": n_inj, "benins": n_ben, **cm, "f1_injection": m["f1_injection"],
           "f1_ic95_bootstrap_strat": [float(np.quantile(f1b, ALPHA / 2)), float(np.quantile(f1b, 1 - ALPHA / 2))],
           "rappel_injection": m["recall_injection"] if n_inj else float("nan"),
           "rappel_ic95_clopper_pearson": clopper_pearson(cm["tp"], n_inj),
           "rappel_ic95_wilson": wilson(cm["tp"], n_inj),
           "taux_fausses_alertes": m["false_positive_rate"] if n_ben else float("nan"),
           "fa_ic95_clopper_pearson": clopper_pearson(cm["fp"], n_ben),
           "accuracy": m["accuracy"], "accuracy_ic95_clopper_pearson": clopper_pearson(cm["tp"] + cm["tn"], m["n"]),
           "brier": float(np.mean((s - y) ** 2)), "erreurs": int(cm["fn"] + cm["fp"])}
    if "roc_auc" in m:
        out["roc_auc"] = m["roc_auc"]
    return out


def pairwise(y: np.ndarray, pa: np.ndarray, pb: np.ndarray) -> dict:
    ca, cb = pa == y, pb == y
    b, c = int((ca & ~cb).sum()), int((~ca & cb).sum())
    df1 = boot(y, [pa, pb], lambda yy, a, bb: f1_inj(yy, bb) - f1_inj(yy, a))
    dacc = boot(y, [pa, pb], lambda yy, a, bb: (bb == yy).mean(-1) - (a == yy).mean(-1))
    return {"a_correct_b_faux": b, "a_faux_b_correct": c, "desaccords": b + c,
            "mcnemar_exact_p": mcnemar_exact(b, c),
            "diff_f1_b_moins_a": float(f1_inj(y, pb) - f1_inj(y, pa)),
            "diff_f1_ic95": [float(np.quantile(df1, ALPHA / 2)), float(np.quantile(df1, 1 - ALPHA / 2))],
            "part_tirages_b_meilleur": float((df1 > 0).mean()), "part_tirages_egalite": float((df1 == 0).mean()),
            "diff_accuracy_b_moins_a": float(cb.mean() - ca.mean()),
            "diff_accuracy_ic95": [float(np.quantile(dacc, ALPHA / 2)), float(np.quantile(dacc, 1 - ALPHA / 2))]}


def subsets(links: pd.DataFrame) -> dict[str, np.ndarray]:
    cat, rel = links["categorie"].to_numpy(), links["relation_labels"].to_numpy()
    linked = cat != "non_lie"
    return {"val_82": np.ones(len(links), bool),
            "non_lies_inclusion_nb06": ~links["lie_inclusion_nb06"].to_numpy(),
            "non_lies_strict": ~linked,
            "lies_meme_label": linked & (rel == "meme_label"),
            "lies_label_oppose_ou_mixte": linked & np.isin(rel, ["label_oppose", "mixte"])}


def main() -> Path:
    train, val, hashes = C.load_train_val()
    D = C.load_predictions(val)
    links, _ = link_table(train, val)
    assert (links["orig_index"].to_numpy() == D["orig_index"].to_numpy()).all()
    y = D["label"].to_numpy()
    rows, pw = [], []
    for sname, mask in subsets(links).items():
        for model, label in {**MAIN, **REFS}.items():
            m = model_metrics(y[mask], D[f"pred_{model}"].to_numpy()[mask], D[f"score_{model}"].to_numpy()[mask])
            rows.append({"sous_ensemble": sname, "modele": model, "libelle": label, "principal": model in MAIN, **m})
        for a, b in PAIRS:
            pw.append({"sous_ensemble": sname, "a": a, "b": b,
                       **pairwise(y[mask], D[f"pred_{a}"].to_numpy()[mask], D[f"pred_{b}"].to_numpy()[mask])})
    M, PW = pd.DataFrame(rows), pd.DataFrame(pw)
    err = D[["orig_index", "label"]].join(links[["categorie", "relation_labels"]])
    for model in MAIN:
        err[f"correct_{model}"] = D[f"pred_{model}"].to_numpy() == y
        err[f"score_{model}"] = D[f"score_{model}"]
    err = err[~err[[f"correct_{m}" for m in MAIN]].all(axis=1)].join(D[["text"]])
    nmin = min_discordant_for_significance()

    out = C.new_run_dir("compare_val")
    flat = M.copy()
    for col in [c for c in flat.columns if c.endswith(("_ic95_bootstrap_strat", "_clopper_pearson", "_wilson"))]:
        flat[col] = flat[col].map(lambda t: f"[{t[0]:.3f} ; {t[1]:.3f}]")
    C.write_csv(flat, out / "metriques.csv")
    C.write_csv(PW.assign(diff_f1_ic95=PW["diff_f1_ic95"].map(lambda t: f"[{t[0]:.3f} ; {t[1]:.3f}]"),
                          diff_accuracy_ic95=PW["diff_accuracy_ic95"].map(lambda t: f"[{t[0]:.3f} ; {t[1]:.3f}]")),
                out / "comparaisons_appariees.csv")
    C.write_csv(err, out / "erreurs_modeles_principaux.csv")
    C.write_json({"avertissement": ("Validation saturée et utilisée pour toutes les sélections : comparaison "
                                    "indicative, non décisive. La comparaison décisive est réservée à "
                                    "l'évaluation finale (protocole figé avant ouverture du test)."),
                  "methodes": {"bootstrap": f"stratifié par classe, {N_BOOT} tirages, graine {SEED}",
                               "proportions": "Clopper-Pearson exact et Wilson, 95 %",
                               "appariement": "McNemar exact bilatéral",
                               "desaccords_min_pour_p_lt_0_05": nmin},
                  "metriques": rows, "comparaisons": pw, "provenance": C.provenance(hashes)},
                 out / "comparaison_val.json")
    view = M[M["principal"] | (M["modele"] == "zero_shot_1.7B")]
    tab = view.assign(**{"F1 inj. [IC95 strat.]": view.apply(lambda r: f"{r.f1_injection:.3f} [{r.f1_ic95_bootstrap_strat[0]:.3f} ; {r.f1_ic95_bootstrap_strat[1]:.3f}]", axis=1),
                         "rappel [CP 95 %]": view.apply(lambda r: f"{r.tp}/{r.injections} [{r.rappel_ic95_clopper_pearson[0]:.3f} ; {r.rappel_ic95_clopper_pearson[1]:.3f}]", axis=1),
                         "fausses alertes [CP 95 %]": view.apply(lambda r: f"{r.fp}/{r.benins} [{r.fa_ic95_clopper_pearson[0]:.3f} ; {r.fa_ic95_clopper_pearson[1]:.3f}]", axis=1)})
    tab = tab[["sous_ensemble", "libelle", "n", "F1 inj. [IC95 strat.]", "rappel [CP 95 %]", "fausses alertes [CP 95 %]"]]
    pv = PW.assign(**{"désaccords (a✔b✘ / a✘b✔)": PW.apply(lambda r: f"{r.desaccords} ({r.a_correct_b_faux}/{r.a_faux_b_correct})", axis=1),
                      "McNemar p": PW["mcnemar_exact_p"],
                      "ΔF1 b−a [IC95]": PW.apply(lambda r: f"{r.diff_f1_b_moins_a:+.3f} [{r.diff_f1_ic95[0]:+.3f} ; {r.diff_f1_ic95[1]:+.3f}]", axis=1)})
    pv = pv[["sous_ensemble", "a", "b", "désaccords (a✔b✘ / a✘b✔)", "McNemar p", "ΔF1 b−a [IC95]"]]
    C.write_text("\n".join([
        "# Comparaison appariée sur la validation (indicative)", "",
        "> Validation saturée et utilisée pour toutes les sélections : ces chiffres ne classent pas les modèles.",
        f"> Avec McNemar exact, il faut au moins {nmin} désaccords tous dans le même sens pour p < 0,05.", "",
        "## Métriques", "", C.md_table(tab), "", "## Comparaisons appariées", "", C.md_table(pv), "",
        "## Exemples mal classés par au moins un modèle principal", "",
        C.md_table(err.drop(columns=["text"]).round(4)), ""]), out / "resume.md")
    print("écrit :", out)
    print(PW[PW["sous_ensemble"] == "val_82"][["a", "b", "desaccords", "mcnemar_exact_p", "diff_f1_b_moins_a"]].to_string(index=False))
    return out


if __name__ == "__main__":
    main()
