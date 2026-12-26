"""Module 2 — tableaux et figures de l'**évaluation finale unique** (gel ``ee03fcc19dbb5cf4``), à partir des seuls fichiers
enregistrés et importés (``outputs/imports_colab/resultats_ee03fcc19dbb5cf4-*/``) : ``resultats.json``,
``rapport_final_*.json``, prédictions (identifiants, étiquettes, scores, décisions ; aucun texte des jeux).

Contrôles : la comparaison principale et les F1 sont recalculées depuis les prédictions et doivent être identiques aux
rapports enregistrés. Rien n'est réévalué ni réglé. Sortie : ``docs/pfe/evaluation_finale.md``, ``evaluation_finale.tex``,
``figures/m2_final_*.png`` ; ``outputs/module2/final_eval_analyse/<horodatage>/controles.json``.
Usage : ``python tools/final_eval_report.py``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from pfe_tables import to_md, to_tex  # noqa: E402
from sentinelrag.evaluation.final import seed_aggregated_comparison  # noqa: E402
from sentinelrag.evaluation.metrics import binary_metrics  # noqa: E402

FID = "ee03fcc19dbb5cf4"
LABELS = {"tfidf_logreg": "TF-IDF + LogReg", "distilbert_s44": "DistilBERT s44", "qwen3_zero_shot": "Qwen3 zero-shot",
          "qwen3_few_shot_seed0": "Qwen3 few-shot (tirage 0)", "qwen3_few_shot_seed1": "Qwen3 few-shot (tirage 1)",
          "qwen3_few_shot_seed2": "Qwen3 few-shot (tirage 2)", "lora_fp16_Qwen3-1.7B_lora_fp16_lr2e-05_seed42": "LoRA fp16 s42",
          "lora_fp16_Qwen3-1.7B_lora_fp16_lr2e-05_seed43": "LoRA fp16 s43", "lora_fp16_Qwen3-1.7B_lora_fp16_lr2e-05_seed44": "LoRA fp16 s44",
          "qlora_nf4_Qwen3-1.7B_qlora_nf4_lr2e-05_seed42": "QLoRA NF4 s42"}


def main() -> Path:
    d = sorted(ROOT.glob(f"outputs/imports_colab/resultats_{FID}-*/resultats_{FID}"))[-1]
    res = json.loads((d / "resultats.json").read_text(encoding="utf-8"))
    reports = sorted(d.glob("rapport_final_*.json"))
    assert res["freeze_id"] == FID and len(reports) == 1, "un seul rapport final attendu"
    rep = json.loads(reports[0].read_text(encoding="utf-8"))
    pred = lambda k, ds: pd.read_csv(d / f"predictions_{k}_{ds}.csv")  # noqa: E731

    # contrôles de reproductibilité
    p1 = rep["analyse_principale"]
    again = seed_aggregated_comparison({k: pred(k, p1["definition"]["dataset"]) for k in p1["graines_A"]},
                                       pred(p1["definition"]["model_b"], p1["definition"]["dataset"]),
                                       p1["n_bootstrap"], p1["graine_bootstrap"])
    same_primary = abs(again["delta_f1"] - p1["delta_f1"]) < 1e-12 and again["ic95_bootstrap_apparie_stratifie"] == p1["ic95_bootstrap_apparie_stratifie"]
    f1_gaps = sum(abs(binary_metrics(pred(m, ds)["label"], pred(m, ds)["decision"])["f1_injection"] - x["metriques"]["f1_injection"]) > 1e-12
                  for m, per in res["resultats"].items() for ds, x in per.items())
    assert same_primary and f1_gaps == 0, "résultats enregistrés non reproduits"

    T = []
    for ds, cap in (("external_eval_v1", "jeu principal, 1 400 textes (600 injections), jamais évalué auparavant"),
                    ("test_historique", "jeu de contrôle, 116 textes, déjà utilisé au module 1 (pas inédit)")):
        rows = []
        for m, per in res["resultats"].items():
            x, mm = per[ds], per[ds]["metriques"]
            ic, rc, fc = x["ic95"]["f1_injection_bootstrap_strat"], x["ic95"]["rappel_injection_clopper_pearson"], x["ic95"]["fausses_alertes_clopper_pearson"]
            rows.append({"modèle": LABELS.get(m, m), "F1 injection [IC95]": f"{mm['f1_injection']:.3f} [{ic[0]:.3f} ; {ic[1]:.3f}]",
                         "rappel [IC95]": f"{mm['recall_injection']:.3f} [{rc[0]:.3f} ; {rc[1]:.3f}]",
                         "fausses alertes [IC95]": f"{mm['false_positive_rate']:.3f} [{fc[0]:.3f} ; {fc[1]:.3f}]",
                         "ROC AUC": f"{mm['roc_auc']:.3f}" if mm.get("roc_auc") is not None else "—"})
        T.append((f"tab:final_{ds}", f"Évaluation finale (gel {FID}) — {ds} : {cap}", pd.DataFrame(rows)))
    seeds = p1["f1_A_par_graine"]
    prim = pd.DataFrame([
        {"élément": "F1 LoRA fp16 (moyenne de 3 graines)", "valeur": f"{p1['f1_A_moyenne']:.4f} (min {p1['f1_A_min']:.4f}, max {p1['f1_A_max']:.4f}, é.-t. {p1['f1_A_ecart_type']:.4f})"},
        {"élément": "F1 DistilBERT s44", "valeur": f"{p1['f1_B']:.4f}"},
        {"élément": "ΔF1 = LoRA − DistilBERT", "valeur": f"{p1['delta_f1']:+.4f}"},
        {"élément": "IC95 bootstrap stratifié apparié (2 000)", "valeur": "[{:+.4f} ; {:+.4f}]".format(*p1["ic95_bootstrap_apparie_stratifie"])},
        {"élément": "IC excluant 0 (règle préenregistrée)", "valeur": "non" if not p1["ic_exclut_zero"] else "oui"},
        *[{"élément": f"McNemar {LABELS[k]} vs DistilBERT (descriptif)", "valeur": f"{v['a_correct_b_faux']} contre {v['a_faux_b_correct']}, p = {v['p_exact']:.3f}"}
          for k, v in p1["mcnemar_par_graine_descriptif"].items()]])
    T.append(("tab:final_principale", f"Comparaison principale préregistrée — external_eval_v1, F1 injection (gel {FID})", prim))
    src_rows = []
    for m in ("tfidf_logreg", "distilbert_s44", "lora_fp16_Qwen3-1.7B_lora_fp16_lr2e-05_seed42", "lora_fp16_Qwen3-1.7B_lora_fp16_lr2e-05_seed43",
              "lora_fp16_Qwen3-1.7B_lora_fp16_lr2e-05_seed44", "qlora_nf4_Qwen3-1.7B_qlora_nf4_lr2e-05_seed42"):
        g = res["resultats"][m]["external_eval_v1"]["par_groupe"]
        p = pred(m, "external_eval_v1")
        row = {"modèle": LABELS[m]}
        for s in ("dolly", "gandalf", "spml"):
            v, sub = g.get(f"source={s}"), p[p["source"] == s]
            n_pos, n_neg = int((sub["label"] == 1).sum()), int((sub["label"] == 0).sum())
            if not v:
                row[s] = "—"
            elif n_pos == 0:   # bénins seulement : seul le taux de fausses alertes est défini
                row[s] = f"FA {v['false_positive_rate']:.3f} ({n_neg} bénins)"
            elif n_neg == 0:   # injections seulement : seul le rappel est défini
                row[s] = f"rappel {v['recall_injection']:.3f} ({n_pos} injections)"
            else:
                row[s] = f"F1 {v['f1_injection']:.3f}, rappel {v['recall_injection']:.3f}, FA {v['false_positive_rate']:.3f}"
        src_rows.append(row)
    T.append(("tab:final_sources", "external_eval_v1 par source (exploratoire) — FA = taux de fausses alertes ; dolly : bénins seulement, "
              "gandalf : injections seulement, spml : 400 + 400", pd.DataFrame(src_rows)))

    # figure : F1 et IC95 sur external_eval_v1
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = ROOT / "docs/pfe/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    order = list(res["resultats"])
    f1 = [res["resultats"][m]["external_eval_v1"]["metriques"]["f1_injection"] for m in order]
    ci = [res["resultats"][m]["external_eval_v1"]["ic95"]["f1_injection_bootstrap_strat"] for m in order]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.errorbar(f1, range(len(order)), xerr=[[f - c[0] for f, c in zip(f1, ci)], [c[1] - f for f, c in zip(f1, ci)]], fmt="o", color="#3d6b8e", capsize=3)
    ax.set_yticks(range(len(order)), [LABELS[m] for m in order], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("F1 de la classe injection (IC95 bootstrap stratifié)")
    ax.set_title(f"Évaluation finale — external_eval_v1 (1 400 textes), gel {FID}", fontsize=9)
    fig.text(0.01, 0.01, "Seuil 0,5 fixé a priori ; une seule évaluation ; anglais uniquement.", fontsize=7, color="gray")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(fig_dir / "m2_final_f1_external.png", dpi=150)
    plt.close(fig)

    md = [f"# Évaluation finale du module 2 — tableaux (gel `{FID}`, générés par `tools/final_eval_report.py`)", "",
          f"> Résultats **réels**, évaluation unique ({res['debut_utc']} → {res['fin_utc']}), protocole v2 approuvé. "
          "Contrôles : comparaison principale et 20 F1 recalculées depuis les prédictions, identiques aux rapports enregistrés.", ""]
    tex = ["% Généré par tools/final_eval_report.py — nécessite \\usepackage{booktabs}", ""]
    for label, cap, df in T:
        md += [f"## {cap}", "", to_md(df), ""]
        tex.append(to_tex(df, cap, label))
    md += ["Figure : `figures/m2_final_f1_external.png`"]
    (ROOT / "docs/pfe/evaluation_finale.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (ROOT / "docs/pfe/evaluation_finale.tex").write_text("\n".join(tex), encoding="utf-8")
    out = ROOT / "outputs/module2/final_eval_analyse" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out.mkdir(parents=True, exist_ok=False)
    (out / "controles.json").write_text(json.dumps({"freeze_id": FID, "source": str(d.relative_to(ROOT)), "rapport": reports[0].name,
                                                    "principale_reproduite": same_primary, "f1_ecarts": int(f1_gaps)}, indent=2, ensure_ascii=False),
                                        encoding="utf-8")
    print("\n".join(md))
    return out


if __name__ == "__main__":
    main()
