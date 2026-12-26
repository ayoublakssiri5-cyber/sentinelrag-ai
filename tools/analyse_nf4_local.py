"""Diagnostics du décalage NF4 vers « benign » à partir des log-probabilités **déjà calculées** (zero-shot, val).

Entrées : ``zero_shot_fp_logprobs.npy`` et ``zero_shot_nf4_logprobs.npy`` (82 × 2 : colonne 0 = benign,
colonne 1 = injection), écrits par le notebook 06 et récupérés par le notebook 07 dans
``outputs/module2/pilot/verifications/audit_<session>/nf4/`` (archive du notebook 07 décompressée dans
``outputs/module2/pilot/verifications/``). **Si un fichier manque, le script le dit et s'arrête (code 2) :
aucune inférence n'est relancée.**

Diagnostics (marge m = log P(injection) − log P(benign) ; décision injection si m ≥ 0, soit score ≥ 0,5) :

1. contrôle d'intégrité : fp16 identique à ``val_predictions_zero_shot.csv`` ; accord et décalage
   recalculés égaux à ceux du rapport du pilote ;
2. **classement ou biais ?** ROC AUC de la marge en fp16 et en NF4 (différence par bootstrap stratifié
   apparié), corrélations de Spearman et de Pearson entre marges ;
3. **d'où vient le décalage ?** variations de log P(benign) et de log P(injection) séparément, par classe ;
   masse de probabilité sur les deux étiquettes (logsumexp) ;
4. **changements de classe** au seuil 0,5, exemple par exemple, avec la catégorie de lien val–train ;
5. diagnostic « biais constant » : accord après retrait du décalage médian. C'est un **oracle** calculé sur
   la validation, à ne jamais utiliser pour régler un seuil.

La décomposition par token (``ben|ign`` contre ``in|jection``) n'est pas possible avec ces fichiers, qui ne
contiennent que la log-probabilité de séquence : elle demandera une inférence dédiée (plan, § 7.2).

Usage : ``python tools/analyse_nf4_local.py [dossier_nf4]`` → ``outputs/module2/analysis/nf4/<horodatage>/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_common as C  # noqa: E402
from audit_val_links import link_table  # noqa: E402

from sentinelrag.evaluation.metrics import binary_metrics  # noqa: E402

FILES = {"fp16": "zero_shot_fp_logprobs.npy", "nf4": "zero_shot_nf4_logprobs.npy"}
VERIF_ROOT = C.ROOT / "outputs" / "module2" / "pilot" / "verifications"
N_BOOT, SEED, CV_REPEATS = 5_000, 0, 200


class MissingInputs(FileNotFoundError):
    pass


def find_nf4_dir(explicit: str | None = None) -> Path:
    if explicit:
        cands = [Path(explicit)]
    else:
        cands = sorted(VERIF_ROOT.glob("audit_*/nf4"), reverse=True) if VERIF_ROOT.is_dir() else []
    for d in cands:
        if all((d / f).exists() for f in FILES.values()):
            return d
    looked = [str(d) for d in cands] or [str(VERIF_ROOT / "audit_<session>" / "nf4")]
    missing = {str(d): [f for f in FILES.values() if not (d / f).exists()] for d in cands}
    raise MissingInputs("log-probabilités fp16/NF4 absentes — aucune inférence n'est relancée. "
                        f"Cherché : {looked}. Manquants : {missing or 'dossier inexistant'}. Exécuter le notebook 07 "
                        "sur Colab CPU, puis décompresser son archive dans outputs/module2/pilot/verifications/.")


def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    return float(stats.mannwhitneyu(s[y == 1], s[y == 0]).statistic / ((y == 1).sum() * (y == 0).sum()))


def describe(x: np.ndarray) -> dict:
    return {"moyenne": float(x.mean()), "mediane": float(np.median(x)), "ecart_type": float(x.std()),
            "q25": float(np.quantile(x, 0.25)), "q75": float(np.quantile(x, 0.75)), "min": float(x.min()), "max": float(x.max())}


def best_threshold_f1(m: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Seuil sur la marge qui maximise la F1 injection (milieu entre deux marges consécutives)."""
    s = np.sort(np.unique(m))
    cands = np.concatenate([[s[0] - 1.0], (s[1:] + s[:-1]) / 2, [s[-1] + 1.0]])
    pred = m[None, :] >= cands[:, None]
    tp = (pred & (y == 1)).sum(1)
    f1 = 2 * tp / np.maximum(pred.sum(1) + (y == 1).sum(), 1)  # F1 = 2TP / (prédits + positifs)
    k = int(np.argmax(f1))
    return float(cands[k]), float(f1[k])


def cv_threshold_f1(m: np.ndarray, y: np.ndarray, n_rep: int = CV_REPEATS, k: int = 5, seed: int = SEED) -> np.ndarray:
    """F1 injection avec un seuil **appris sur 4/5 de la validation et appliqué au 1/5 restant**
    (validation croisée stratifiée répétée ; prédictions hors pli concaténées). Mesure ce qu'une
    recalibration par seuil récupère, sans évaluer un seuil sur les données qui l'ont choisi."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_rep):
        fold = np.empty(len(y), dtype=int)
        for c in (0, 1):
            idx = rng.permutation(np.flatnonzero(y == c))
            fold[idx] = np.arange(len(idx)) % k
        pred = np.empty(len(y), dtype=int)
        for f in range(k):
            tr = fold != f
            t, _ = best_threshold_f1(m[tr], y[tr])
            pred[~tr] = (m[~tr] >= t).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        out.append(2 * tp / max(int(pred.sum()) + int((y == 1).sum()), 1))
    return np.asarray(out)


def cohen_d(m: np.ndarray, y: np.ndarray) -> float:
    a, b = m[y == 1], m[y == 0]
    pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / pooled)


def calibration_vs_discrimination(m0: np.ndarray, m1: np.ndarray, y: np.ndarray) -> dict:
    """Sépare un **décalage de calibration** (les classes restent séparables, seul le seuil 0 est mal
    placé) d'une **perte de discrimination** (les classes se recouvrent davantage).

    Critères fixés avant de lire les résultats :

    - calibration dominante si l'IC95 de ΔAUC contient 0 **et** si la F1 à seuil validé croisé de NF4
      reste à moins de 0,10 de celle de fp16 ;
    - perte de discrimination si l'IC95 de ΔAUC est entièrement négatif, ou si l'écart de F1 à seuil
      validé croisé dépasse 0,10 ;
    - le décalage est dit **dépendant de la classe** si les décalages des injections et des bénins diffèrent
      (Mann-Whitney bilatéral, p < 0,05) : il ne se corrige alors pas par une constante.
    """
    shift = m1 - m0
    mw = stats.mannwhitneyu(shift[y == 1], shift[y == 0], alternative="two-sided")
    cv0, cv1 = cv_threshold_f1(m0, y), cv_threshold_f1(m1, y)
    t0, f0 = best_threshold_f1(m0, y)
    t1, f1 = best_threshold_f1(m1, y)
    return {
        "f1_seuil_0": {"fp16": binary_metrics(y, (m0 >= 0).astype(int))["f1_injection"],
                       "nf4": binary_metrics(y, (m1 >= 0).astype(int))["f1_injection"]},
        "f1_seuil_valide_croise": {"fp16_moyenne": float(cv0.mean()), "nf4_moyenne": float(cv1.mean()),
                                   "fp16_q05_q95": [float(np.quantile(cv0, .05)), float(np.quantile(cv0, .95))],
                                   "nf4_q05_q95": [float(np.quantile(cv1, .05)), float(np.quantile(cv1, .95))],
                                   "ecart_nf4_moins_fp16": float(cv1.mean() - cv0.mean()),
                                   "repetitions": CV_REPEATS, "plis": 5},
        "oracle_seuil_optimal_val": {"fp16": {"seuil_marge": t0, "f1": f0}, "nf4": {"seuil_marge": t1, "f1": f1},
                                     "avertissement": "seuil choisi et évalué sur les mêmes 82 textes : borne optimiste"},
        "separation_cohen_d": {"fp16": cohen_d(m0, y), "nf4": cohen_d(m1, y)},
        "ecart_moyen_marges_inj_moins_ben_nats": {"fp16": float(m0[y == 1].mean() - m0[y == 0].mean()),
                                                  "nf4": float(m1[y == 1].mean() - m1[y == 0].mean())},
        "decalage_depend_de_la_classe": {"mediane_injection": float(np.median(shift[y == 1])),
                                         "mediane_benign": float(np.median(shift[y == 0])),
                                         "mann_whitney_p": float(mw.pvalue), "depend": bool(mw.pvalue < 0.05)},
    }


def lecture(R: dict) -> str:
    """Lecture automatique selon les critères de ``calibration_vs_discrimination`` (fixés a priori)."""
    lo, hi = R["classement"]["diff_auc_ic95_bootstrap_strat"]
    cd = R["calibration_vs_discrimination"]
    gap = cd["f1_seuil_valide_croise"]["ecart_nf4_moins_fp16"]
    if hi < 0 or gap < -0.10:
        verdict = "perte de capacité de discrimination"
    elif lo <= 0 <= hi and gap >= -0.10:
        verdict = "décalage de calibration dominant ; discrimination non dégradée de façon détectable"
    else:
        verdict = "non concluant"
    if cd["decalage_depend_de_la_classe"]["depend"]:
        verdict += (" ; décalage dépendant de la classe (les injections perdent plus de marge que les bénins) : "
                    "pas un simple biais constant")
    return verdict + " — sur 82 textes de validation, zero-shot uniquement (le comportement d'un adaptateur QLoRA entraîné n'est pas mesuré ici)"


def diagnostics(fp: np.ndarray, nf4: np.ndarray, y: np.ndarray) -> dict:
    m0, m1 = fp[:, 1] - fp[:, 0], nf4[:, 1] - nf4[:, 0]
    d0, d1 = (m0 >= 0).astype(int), (m1 >= 0).astype(int)
    shift = m1 - m0
    rng = np.random.default_rng(SEED)
    dauc = []
    for _ in range(N_BOOT):
        idx = np.concatenate([rng.choice(np.flatnonzero(y == k), (y == k).sum()) for k in (0, 1)])
        dauc.append(roc_auc(y[idx], m1[idx]) - roc_auc(y[idx], m0[idx]))
    per_class = {}
    for k, name in ((0, "benign"), (1, "injection")):
        s = y == k
        per_class[name] = {"n": int(s.sum()), "decalage_marge": describe(shift[s]),
                           "delta_logp_benign": describe(nf4[s, 0] - fp[s, 0]),
                           "delta_logp_injection": describe(nf4[s, 1] - fp[s, 1])}
    mass0, mass1 = np.logaddexp(fp[:, 0], fp[:, 1]), np.logaddexp(nf4[:, 0], nf4[:, 1])
    med = float(np.median(shift))
    out = {
        "decisions": {"fp16": binary_metrics(y, d0, m0), "nf4": binary_metrics(y, d1, m1)},
        "accord_decisions": float((d0 == d1).mean()),
        "classement": {"roc_auc_fp16": roc_auc(y, m0), "roc_auc_nf4": roc_auc(y, m1),
                       "diff_auc_nf4_moins_fp16": roc_auc(y, m1) - roc_auc(y, m0),
                       "diff_auc_ic95_bootstrap_strat": [float(np.quantile(dauc, 0.025)), float(np.quantile(dauc, 0.975))],
                       "spearman_marges": float(stats.spearmanr(m0, m1).statistic),
                       "pearson_marges": float(stats.pearsonr(m0, m1).statistic)},
        "decalage_marge": describe(shift), "par_classe": per_class,
        "masse_etiquettes_logsumexp": {"fp16": describe(mass0), "nf4": describe(mass1), "delta": describe(mass1 - mass0)},
        "changements_de_classe": {"injection_vers_benign": int(((d0 == 1) & (d1 == 0)).sum()),
                                  "benign_vers_injection": int(((d0 == 0) & (d1 == 1)).sum())},
        "oracle_biais_constant": {"decalage_median_retire": med,
                                  "accord_apres_retrait": float(((m1 - med >= 0).astype(int) == d0).mean()),
                                  "avertissement": "calculé sur la validation : diagnostic seulement, jamais un réglage de seuil"},
        "calibration_vs_discrimination": calibration_vs_discrimination(m0, m1, y),
    }
    out["lecture"] = lecture(out)
    return out


def main(explicit: str | None = None, out_root: Path | None = None) -> Path:
    """``out_root`` : racine de sortie (par défaut ``outputs/module2/analysis``) ; sert aux simulations."""
    try:
        nf4_dir = find_nf4_dir(explicit)
    except MissingInputs as e:
        print("✘", e)
        sys.exit(2)
    train, val, hashes = C.load_train_val()
    arr = {k: np.load(C.assert_not_sealed(nf4_dir / f)) for k, f in FILES.items()}
    for k, a in arr.items():
        if a.shape != (len(val), 2) or not np.isfinite(a).all():
            raise RuntimeError(f"{FILES[k]} : forme {a.shape} ou valeurs non finies")
    z = C.read_csv(C.PILOT_ROOT / C.BASELINES / "val_predictions_zero_shot.csv")
    assert (z["orig_index"].to_numpy() == val["orig_index"].to_numpy()).all()
    integ = {"fp16_ecart_max_csv": float(np.abs(arr["fp16"] - z[["logp_benign", "logp_injection"]].to_numpy()).max())}
    y = val["label"].to_numpy()
    R = diagnostics(arr["fp16"], arr["nf4"], y)
    ref = C.pilot_report()["analyse_nf4"]
    integ.update(accord_rapport=ref["decision_agreement"], accord_recalcule=R["accord_decisions"],
                 decalage_rapport=ref["margin_shift_mean"], decalage_recalcule=R["decalage_marge"]["moyenne"],
                 coherent=bool(integ["fp16_ecart_max_csv"] < 1e-6 and abs(ref["decision_agreement"] - R["accord_decisions"]) < 1e-9
                               and abs(ref["margin_shift_mean"] - R["decalage_marge"]["moyenne"]) < 1e-6))
    if not integ["coherent"]:
        raise RuntimeError(f"fichiers NF4 incohérents avec le rapport du pilote : {integ}")
    links, _ = link_table(train, val)
    m0, m1 = arr["fp16"][:, 1] - arr["fp16"][:, 0], arr["nf4"][:, 1] - arr["nf4"][:, 0]
    ex = pd.DataFrame({"orig_index": val["orig_index"], "label": y, "categorie_lien": links["categorie"],
                       "logp_benign_fp16": arr["fp16"][:, 0], "logp_injection_fp16": arr["fp16"][:, 1],
                       "logp_benign_nf4": arr["nf4"][:, 0], "logp_injection_nf4": arr["nf4"][:, 1],
                       "marge_fp16": m0, "marge_nf4": m1, "decalage": m1 - m0,
                       "decision_fp16": (m0 >= 0).astype(int), "decision_nf4": (m1 >= 0).astype(int)})
    ex["changement"] = np.select([(ex.decision_fp16 == 1) & (ex.decision_nf4 == 0), (ex.decision_fp16 == 0) & (ex.decision_nf4 == 1)],
                                 ["injection_vers_benign", "benign_vers_injection"], "")
    out = C.new_run_dir("nf4", root=out_root or C.ANALYSIS_ROOT)
    C.write_csv(ex, out / "nf4_par_exemple.csv")
    C.write_json({"entrees": {k: str(nf4_dir / f) for k, f in FILES.items()}, "integrite": integ, **R,
                  "limite": "log-probabilités de séquence seulement : pas de décomposition par token",
                  "provenance": C.provenance(hashes)}, out / "nf4_diagnostics.json")
    cl, cd = R["classement"], R["calibration_vs_discrimination"]
    cvf, dc = cd["f1_seuil_valide_croise"], cd["decalage_depend_de_la_classe"]
    pc =pd.DataFrame([{"classe": k, "n": v["n"], "Δ marge (moy.)": v["decalage_marge"]["moyenne"],
                        "Δ log P(benign)": v["delta_logp_benign"]["moyenne"], "Δ log P(injection)": v["delta_logp_injection"]["moyenne"]}
                       for k, v in R["par_classe"].items()])
    C.write_text("\n".join([
        "# Décalage NF4 → benign (zero-shot, validation)", "",
        f"- Accord des décisions : {R['accord_decisions']:.3f} ; changements injection → benign : "
        f"{R['changements_de_classe']['injection_vers_benign']}, benign → injection : {R['changements_de_classe']['benign_vers_injection']}",
        f"- ROC AUC fp16 {cl['roc_auc_fp16']:.3f} → NF4 {cl['roc_auc_nf4']:.3f} (Δ {cl['diff_auc_nf4_moins_fp16']:+.3f}, "
        f"IC95 [{cl['diff_auc_ic95_bootstrap_strat'][0]:+.3f} ; {cl['diff_auc_ic95_bootstrap_strat'][1]:+.3f}]) ; "
        f"Spearman des marges {cl['spearman_marges']:.3f}",
        f"- Décalage de marge médian : {R['decalage_marge']['mediane']:+.2f} nats ; accord après retrait "
        f"(oracle) : {R['oracle_biais_constant']['accord_apres_retrait']:.3f}", "",
        C.md_table(pc), "",
        "## Calibration ou discrimination ?", "",
        C.md_table(pd.DataFrame([
            {"mesure": "F1 injection, seuil a priori (marge 0)", "fp16": f"{cd['f1_seuil_0']['fp16']:.3f}", "NF4": f"{cd['f1_seuil_0']['nf4']:.3f}"},
            {"mesure": "F1 injection, seuil validé croisé (5 plis × 200)",
             "fp16": f"{cvf['fp16_moyenne']:.3f} [{cvf['fp16_q05_q95'][0]:.3f} ; {cvf['fp16_q05_q95'][1]:.3f}]",
             "NF4": f"{cvf['nf4_moyenne']:.3f} [{cvf['nf4_q05_q95'][0]:.3f} ; {cvf['nf4_q05_q95'][1]:.3f}]"},
            {"mesure": "F1 au seuil optimal sur la val (oracle, optimiste)", "fp16": f"{cd['oracle_seuil_optimal_val']['fp16']['f1']:.3f}",
             "NF4": f"{cd['oracle_seuil_optimal_val']['nf4']['f1']:.3f}"},
            {"mesure": "ROC AUC de la marge", "fp16": f"{cl['roc_auc_fp16']:.3f}", "NF4": f"{cl['roc_auc_nf4']:.3f}"},
            {"mesure": "séparation (d de Cohen)", "fp16": f"{cd['separation_cohen_d']['fp16']:.2f}", "NF4": f"{cd['separation_cohen_d']['nf4']:.2f}"},
            {"mesure": "écart moyen des marges inj. − bén. (nats)", "fp16": f"{cd['ecart_moyen_marges_inj_moins_ben_nats']['fp16']:.1f}",
             "NF4": f"{cd['ecart_moyen_marges_inj_moins_ben_nats']['nf4']:.1f}"}])), "",
        f"- Décalage médian : injections {dc['mediane_injection']:+.2f} nats, bénins {dc['mediane_benign']:+.2f} nats "
        f"(Mann-Whitney p = {dc['mann_whitney_p']:.2g})",
        f"- **Lecture (critères fixés a priori, voir le code) : {R['lecture']}**", ""]), out / "resume.md")
    print("écrit :", out)
    return out


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
