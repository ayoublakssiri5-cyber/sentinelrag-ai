"""Module 2 — comparaison de deux runs enregistrés (ex. LoRA fp16 contre QLoRA NF4), CPU, sans modèle.

Usage : ``python tools/compare_llm_runs.py <dossier_run_A> <dossier_run_B> [--nom etiquette]``.
Prêt pour l'archive du notebook 09 une fois importée (``tools/import_colab_archive.py``) ; validé sur les graines LoRA.
Sortie : ``outputs/module2/analysis/run_compare/<horodatage>_<etiquette>/`` (``comparaison.json``, ``resume.md``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentinelrag.evaluation.run_compare import compare_runs, load_run  # noqa: E402


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--nom", default="comparaison")
    args = ap.parse_args(argv)
    a, b = load_run(ROOT / args.run_a), load_run(ROOT / args.run_b)
    res = compare_runs(a, b)
    out = ROOT / "outputs/module2/analysis/run_compare" / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{args.nom}"
    out.mkdir(parents=True, exist_ok=False)
    res["sources"] = {a["nom"]: args.run_a, b["nom"]: args.run_b}
    with open(out / "comparaison.json", "x", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False, default=float)
    cols = ["f1_injection", "precision_injection", "rappel_injection", "taux_fausses_alertes"]
    lines = [f"# Comparaison {a['nom']} / {b['nom']}", "", f"> {res['avertissement']}", "",
             "| run | sous-ensemble | tn/fp/fn/tp | " + " | ".join(cols) + " |", "|---|---|---|" + "---|" * len(cols)]
    for key, label in (("metriques", "validation (82)"), ("metriques_non_lies_au_train", f"non liés au train ({res['n_non_lies_au_train']})")):
        for name, m in res[key].items():
            c = m["confusion"]
            lines.append(f"| {name} | {label} | {c['tn']}/{c['fp']}/{c['fn']}/{c['tp']} | " + " | ".join(str(m[k]) for k in cols) + " |")
    mc = res["mcnemar_exact"]
    lines += ["", f"McNemar exact : {mc}", f"Décisions changées : {res['decisions_changees']}",
              f"Écart de score moyen (B − A) : {res['ecart_score_moyen_b_moins_a']}", f"Coût : {res['cout']}"]
    with open(out / "resume.md", "x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("écrit :", out)
    return out


if __name__ == "__main__":
    main()
