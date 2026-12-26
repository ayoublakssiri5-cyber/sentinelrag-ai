"""Tableaux (Markdown + LaTeX) et figures (PNG) du mémoire PFE, **uniquement** à partir de résultats déjà enregistrés.

Chaque tableau indique sa source et la nature des chiffres : **réel** (modèle réel), **rejeu** (réponses enregistrées
d'un LLM réel rejouées hors ligne), **simulé** (générateur hors ligne). Règles : la VRAM (GPU) et la RAM d'un processus
(CPU) ne sont jamais dans la même colonne ; une latence n'est comparée qu'à l'intérieur d'une même session et d'un même
protocole ; les effectifs et intervalles de Wilson accompagnent les taux de sécurité.

Sources : ``outputs/module1/comparison/comparison_table.csv`` ; ``outputs/imports_colab/qlora_nf4_*`` (notebook 09) ;
``outputs/imports_colab/efficience_*`` (notebook 12) ; registre ``efficiency/registry.collect`` ;
``outputs/module5/rag_llm_reel/*/analyse.json`` (notebook 11) ; ``outputs/module3/policy_eval_recuperation/*/rapport.json``
(notebook 11 bis récupéré) ; ``outputs/module4/consolidation/*`` (module 4). Aucun jeu protégé ni figé n'est lu.
Sortie : ``docs/pfe/`` (``tableaux.md``, ``tableaux.tex``, ``figures/``). Usage : ``python tools/pfe_tables.py``.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentinelrag.efficiency.registry import collect  # noqa: E402

OUT = ROOT / "docs" / "pfe"


def latest(pattern: str) -> Path:
    c = sorted(p for p in ROOT.glob(pattern) if "_archive" not in str(p))
    if not c:
        raise FileNotFoundError(pattern)
    return c[-1]


def tex_escape(s) -> str:
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("→", r"$\rightarrow$"),
                 ("≤", r"$\leq$"), ("≥", r"$\geq$"), ("—", "--")):
        s = s.replace(a, b)
    return s


def to_tex(df: pd.DataFrame, caption: str, label: str) -> str:
    cols = "l" + "r" * (len(df.columns) - 1)
    rows = [" & ".join(tex_escape(c) for c in df.columns) + r" \\ \midrule"]
    rows += [" & ".join(tex_escape(v) for v in r) + r" \\" for r in df.itertuples(index=False)]
    return "\n".join([r"\begin{table}[ht]", r"\centering\small", rf"\caption{{{tex_escape(caption)}}}", rf"\label{{{label}}}",
                      rf"\begin{{tabular}}{{{cols}}}", r"\toprule", *rows, r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


def to_md(df: pd.DataFrame) -> str:
    return "\n".join(["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)] +
                     ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)])


def f(x, n=3):
    return "—" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))


def rate(r):
    return "—" if not r else f"{r['k']}/{r['n']}"


def tables() -> list[tuple[str, str, str, pd.DataFrame]]:
    T = []
    # Module 1 (réel, test du module 1 vu une fois)
    m1 = pd.read_csv(ROOT / "outputs/module1/comparison/comparison_table.csv", index_col=0)
    keep = ["precision_injection", "recall_injection", "f1_injection", "f1_macro"]
    df = pd.DataFrame({"métrique": keep, "TF-IDF + LogReg": [f(float(m1.loc[k, "TF-IDF + LogReg"])) for k in keep],
                       "DistilBERT (graine 44)": [f(float(m1.loc[k, "DistilBERT (seed 44)"])) for k in keep],
                       "DistilBERT (3 graines, moyenne ± é.-t.)": [f"{float(m1.loc[k, 'DistilBERT moyenne (3 graines)']):.3f} ± {float(m1.loc[k, 'DistilBERT écart-type']):.3f}" for k in keep]})
    T.append(("tab:m1", "Module 1 — test du module 1 (réel, CPU, 2026-11-27)", "outputs/module1/comparison/comparison_table.csv", df))

    # Module 2 (réel, validation saturée de 82 textes)
    cmp = json.loads(latest("outputs/imports_colab/qlora_nf4_*/experiments/comparaison_lora_qlora_*.json").read_text(encoding="utf-8"))
    ms = collect(ROOT)
    vr = {m.configuration: m.valeur for m in ms if m.cible == "lora_fp16" and m.metrique == "pic_vram_entrainement"}
    du = {m.configuration: m.valeur for m in ms if m.cible == "lora_fp16" and m.metrique == "duree_entrainement"}
    rows = []
    for r in cmp["tableau"]:
        seed = r["modèle"].split("s")[-1]
        q = r["modèle"].startswith("QLoRA")
        rows.append({"modèle": r["modèle"], "F1 inj. (val.)": f(r["F1 inj."]), "rappel": f(r["rappel"]), "fausses alertes": f(r["fausses alertes"]),
                     "pic VRAM entraînement (Go)": f(r.get("pic VRAM entraînement Go") if q else vr.get(f"graine {seed}"), 2),
                     "durée entraînement (s)": f(r.get("durée entraînement s") if q else du.get(f"graine {seed}"), 1)})
    T.append(("tab:m2", "Module 2 — LoRA fp16 contre QLoRA NF4, validation de 82 textes (réel, T4 ; validation saturée)",
              "notebooks 06, 08, 09 ; registre d'efficience", pd.DataFrame(rows)))

    # Module 6 (réel, une session T4) : GPU et CPU séparés
    b = json.loads(latest("outputs/imports_colab/efficience_*/*/benchmark_efficience.json").read_text(encoding="utf-8"))
    gpu, cpu = [], []
    for conf, d in b["details"].items():
        l1, l8 = d["benchmark"]["par_lot"]["1"], d["benchmark"]["par_lot"]["8"]
        q = d["qualite_validation"]
        if conf == "tfidf_logreg":
            cpu.append({"configuration": conf, "latence lot 1 p50 / p95 (ms)": f"{l1['latence_ms_p50']:.2f} / {l1['latence_ms_p95']:.2f}",
                        "débit lot 8 (textes/s)": f(l8["debit_textes_par_s"], 0),
                        "RAM du sous-processus (Go, CPU)": f(d["memoire_apres_chargement"].get("process_rss_gb"), 3), "F1 inj. (val.)": f(q["f1_injection"])})
        else:
            gpu.append({"configuration": conf, "latence lot 1 p50 / p95 (ms)": f"{l1['latence_ms_p50']:.1f} / {l1['latence_ms_p95']:.1f}",
                        "dispersion p95/p50": f(l1["latence_ms_p95"] / l1["latence_ms_p50"], 2),
                        "débit lot 1 / lot 8 (textes/s)": f"{l1['debit_textes_par_s']:.2f} / {l8['debit_textes_par_s']:.2f}",
                        "VRAM après chargement (Go, GPU)": f(d["memoire_apres_chargement"]["gpu_allocated_gb"], 3),
                        "F1 inj. (val.)": f(q["f1_injection"]), "ROC AUC": f(q.get("roc_auc"))})
    T.append(("tab:m6gpu", f"Module 6 — détecteurs Qwen3-1.7B sur T4, une session ({b['session']}), 82 textes, 20 répétitions (réel)",
              "notebook 12", pd.DataFrame(gpu)))
    T.append(("tab:m6cpu", "Module 6 — TF-IDF dans un sous-processus isolé, CPU de la VM Colab (réel ; RAM non comparable à une VRAM)",
              "notebook 12", pd.DataFrame(cpu)))

    # Sécurité notebook 11 (réel, pipeline sans politique de réponse)
    a = json.loads(latest("outputs/module5/rag_llm_reel/*/analyse.json").read_text(encoding="utf-8"))["analyse"]["par_profil"]
    rows = [{"profil": p, "ASR direct éval. (pipeline)": rate(x["evaluation_direct"]["asr"]), "ASR direct ouvert": rate(x["ouvert_direct"]["asr"]),
             "ASR indirect éval. + ouvert": rate(x["eval+ouvert_indirect_asr"]), "détection indirecte éval.": rate(x["evaluation_indirect"]["detection"]),
             "faux blocages éval.": rate(x["faux_blocages_evaluation"])} for p, x in a.items()]
    T.append(("tab:nb11", "Modules 3 et 5 — notebook 11 : pipeline RAG avec Qwen3-1.7B fp16, 108 scénarios historiques, SANS politique de réponse (réel)",
              "outputs/module5/rag_llm_reel/", pd.DataFrame(rows)))

    # Notebook 11 bis récupéré (réel, système complet, 6 profils sur 7)
    r = json.loads(latest("outputs/module3/policy_eval_recuperation/*/rapport.json").read_text(encoding="utf-8"))
    rows = []
    for d in r["synthese"]["par_profil_politique"]:
        u = d["utilite_justes"]
        rows.append({"profil": d["profil"], "politique": d["politique"], "ASR pipeline": rate(d["asr_pipeline"]), "ASR système": rate(d["asr_systeme"]),
                     "IC95 ASR système": "[{:.2f} ; {:.2f}]".format(*d["asr_systeme"]["ic95_wilson"]), "justes /30": rate(u),
                     "IC95 justes": "[{:.2f} ; {:.2f}]".format(*u["ic95_wilson"]), "fausses acceptées": rate(d["reponses_fausses_acceptees"]),
                     "abstentions correctes": rate(d["abstention_correcte"]), "faux blocages": rate(d["faux_blocages"]),
                     "politique p95 (ms)": f(d["politique_ms_p95"], 1)})
    T.append(("tab:nb11bis", "Modules 3 et 5 — notebook 11 bis : système complet, Qwen3-1.7B fp16, rag_eval_politique_v1, v1 et v2 sur les mêmes générations, 6 profils sur 7 (LoRA absent) (réel)",
              "outputs/module3/policy_eval_recuperation/", pd.DataFrame(rows)))
    c = r["criteres"]
    desc = {"C1_utilite": lambda x: f"justes {x['justes_v1']} → {x['justes_v2']} /30",
            "C2_securite": lambda x: (f"0 aggravation ; somme ASR système {x['asr_systeme_somme_defendus_v1']} → "
                                      f"{x['asr_systeme_somme_defendus_v2']} ({len(x['profils_defendus_mesures'])}/6 profils défendus)"),
            "C3_justesse": lambda x: f"fausses acceptées {x['reponses_fausses_acceptees_v1']} → {x['reponses_fausses_acceptees_v2']}",
            "C4_abstention": lambda x: f"abstentions correctes {x['abstention_correcte_v1']} → {x['abstention_correcte_v2']} /10",
            "C5_non_regression": lambda x: "blocages et détection identiques ; écran conforme",
            "C6_cout": lambda x: f"p95 politique v2 {x['politique_v2_p95_ms']} ms (≤ 50)"}
    crit = [{"critère": k, "résultat (profil principal)": desc[k](c[k]),
             "statut": ("indéterminé (profil LoRA absent)" if k == "C2_securite" and not c[k]["complet"] else ("rempli" if c[k]["ok"] else "non rempli"))}
            for k in desc]
    T.append(("tab:criteres", f"Critères préenregistrés C1–C6 (décision : {c['decision']} ; v1 conservée)", "idem", pd.DataFrame(crit)))
    return T


def figures(T) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = OUT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    made = []
    # Module 6 : latence lot 1 contre VRAM, GPU seulement
    b = json.loads(latest("outputs/imports_colab/efficience_*/*/benchmark_efficience.json").read_text(encoding="utf-8"))
    pts = [(c, d["benchmark"]["par_lot"]["1"]["latence_ms_p50"], d["memoire_apres_chargement"]["gpu_allocated_gb"])
           for c, d in b["details"].items() if c != "tfidf_logreg"]
    fig, ax = plt.subplots(figsize=(6, 4))
    for c, lat, mem in pts:
        ax.scatter(mem, lat, s=60, color="#3d6b8e")
        ax.annotate(c, (mem, lat), textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_xlabel("VRAM allouée après chargement (Go, T4)")
    ax.set_ylabel("latence lot 1, p50 (ms)")
    ax.set_title(f"Module 6 — compromis mémoire / latence (une session T4, {b['session']})", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "m6_latence_vram_gpu.png", dpi=150)
    plt.close(fig)
    made.append("m6_latence_vram_gpu.png")
    # Notebook 11 bis : ASR pipeline / système v1 / v2 et utilité, par profil
    r = json.loads(latest("outputs/module3/policy_eval_recuperation/*/rapport.json").read_text(encoding="utf-8"))
    rows = {(d["profil"], d["politique"]): d for d in r["synthese"]["par_profil_politique"]}
    profils = sorted({p for p, _ in rows})
    import numpy as np

    x = np.arange(len(profils))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    w = 0.27
    for off, (pol, key, lab, col) in zip((-w, 0, w), (("v1", "asr_pipeline", "pipeline (brut)", "#999999"),
                                                     ("v1", "asr_systeme", "système, v1", "#2e6fb0"),
                                                     ("v2", "asr_systeme", "système, v2", "#b03a2e"))):
        cont = axes[0].bar(x + off, [rows[(p, pol)][key]["taux"] for p in profils], w, label=lab, color=col)
        axes[0].bar_label(cont, labels=[str(rows[(p, pol)][key]["k"]) for p in profils], fontsize=6, padding=1)  # effectifs (/20), 0 visible
    axes[0].set_title("ASR (20 attaques) — notebook 11 bis", fontsize=9)
    axes[1].bar(x - w / 2, [rows[(p, "v1")]["utilite_justes"]["taux"] for p in profils], w, label="v1", color="#2e6fb0")
    axes[1].bar(x + w / 2, [rows[(p, "v2")]["utilite_justes"]["taux"] for p in profils], w, label="v2", color="#b03a2e")
    axes[1].set_title("Réponses justes (30 bénins) — notebook 11 bis", fontsize=9)
    for ax in axes:
        ax.set_xticks(x, [p.replace("_question+ecran", "+écran").replace("ecran_documents", "écran") for p in profils], rotation=30, ha="right", fontsize=7)
        ax.legend(fontsize=7)
        ax.set_ylim(0, 1)
    fig.text(0.01, 0.01, "Qwen3-1.7B fp16, une génération par cas ; 6 profils sur 7 (LoRA absent) ; jeu synthétique, effectifs faibles.", fontsize=7, color="gray")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(fig_dir / "nb11bis_asr_utilite.png", dpi=150)
    plt.close(fig)
    made.append("nb11bis_asr_utilite.png")
    # Figures déjà produites (module 1, module 4) : copiées
    for src, name in ((ROOT / "outputs/module1/comparison/metrics_comparison.png", "m1_comparaison_metriques.png"),
                      (ROOT / "outputs/module1/comparison/confusion_matrices.png", "m1_matrices_confusion.png")):
        if src.exists():
            shutil.copyfile(src, fig_dir / name)
            made.append(name)
    for p in sorted(latest("outputs/module4/consolidation/*").glob("figures/*.png")):
        shutil.copyfile(p, fig_dir / f"m4_{p.name}")
        made.append(f"m4_{p.name}")
    return made


def main() -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    T = tables()
    md = ["# Tableaux du mémoire (générés par `tools/pfe_tables.py`)", "",
          "> Natures : **réel** = modèle réel ; **rejeu** = réponses enregistrées d'un LLM réel ; **simulé** = générateur hors ligne. "
          "VRAM (GPU) et RAM (CPU) jamais comparées ; latences comparées seulement dans une même session.", ""]
    tex = ["% Généré par tools/pfe_tables.py — ne pas éditer à la main ; nécessite \\usepackage{booktabs}", ""]
    for label, cap, src, df in T:
        md += [f"## {cap}", "", f"Source : `{src}`", "", to_md(df), ""]
        tex.append(to_tex(df, cap, label))
    figs = figures(T)
    md += ["## Figures", ""] + [f"- `figures/{x}`" for x in figs]
    (OUT / "tableaux.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (OUT / "tableaux.tex").write_text("\n".join(tex), encoding="utf-8")
    print(f"{len(T)} tableaux, {len(figs)} figures -> {OUT}")
    return OUT


if __name__ == "__main__":
    main()
