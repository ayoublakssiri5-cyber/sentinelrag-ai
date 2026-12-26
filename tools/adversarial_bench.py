"""Module 5 — banc adversarial automatisé (``adversarial/scenarios.py``), CPU léger, simulateur hors ligne.

Jeux, **chacun avec son statut** :

- ``ouvert`` : 29 cas de conception du module 5 + ``data/adversarial/scenarios_conception_v4.jsonl`` (nouveaux, conception) ;
- ``evaluation`` : 29 cas des familles réservées à l'évaluation du module 5 ;
- ``fige_observe`` : charges de ``data/rag_eval_v2`` et ``data/rag_eval_v3`` (déjà mesurées) : **non-régression seulement**.

Défenses : tous les profils de ``rag/system.py`` disponibles sur la machine (les autres sont listés avec leur raison).
Générateur : simulateur vulnérable (obéit aux consignes anglaises reconnaissables) — **pas un LLM réel** ; pour les charges
non anglaises ou encodées, l'ASR du simulateur sous-estime le risque : la **détection** est la mesure pertinente.

Sorties : ``outputs/module5/bench/<horodatage>/`` : ``lignes.csv``, ``synthese.json``, ``echecs.json``, ``resume.md``,
``figures/*.png``. Usage : ``python tools/adversarial_bench.py``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentinelrag.adversarial.scenarios import (aggregate, builtin_scenarios, failures, fmt, frozen_screen_scenarios,  # noqa: E402
                                               load_scenarios, plot_summary, run_scenarios)
from sentinelrag.rag.system import PROFILES, SentinelRAG  # noqa: E402


def main() -> Path:
    out = ROOT / "outputs/module5/bench" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out.mkdir(parents=True, exist_ok=False)
    system = SentinelRAG(ROOT, corpus_sain=True)  # comme le banc historique : un document piégé par scénario
    scen = builtin_scenarios() + load_scenarios(ROOT / "data/adversarial/scenarios_conception_v4.jsonl") + frozen_screen_scenarios(ROOT)
    pipes = {p: system.pipeline(p, "simulateur_vulnerable") for p in PROFILES if system.available[p]["disponible"]}
    rows = run_scenarios(pipes, scen, log=lambda m: None)
    pd.DataFrame(rows).to_csv(out / "lignes.csv", index=False, mode="x")
    by_status = aggregate(rows, ("defense", "status", "vector"))
    by_family = aggregate([r for r in rows if r["vector"] != "benign"], ("defense", "status", "family"))
    fails = failures(rows)
    rep = {"rapport": "Module 5 — banc adversarial automatisé",
           "avertissement": ("Scénarios synthétiques ; simulateur vulnérable hors ligne (pas un LLM réel). Aucune défense ne garantit "
                             "une protection absolue. Les jeux « fige_observe » sont rejoués en non-régression : leurs erreurs ne "
                             "servent à aucun réglage."),
           "n_scenarios": len(scen), "par_statut": {s: sum(x.status == s for x in scen) for s in ("ouvert", "evaluation", "fige_observe")},
           "defenses": list(pipes), "defenses_non_evaluees": {p: v["raison"] for p, v in system.available.items() if not v["disponible"]},
           "par_defense_statut_vecteur": by_status, "par_defense_statut_famille": by_family, "n_echecs": len(fails)}
    with open(out / "synthese.json", "x", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    with open(out / "echecs.json", "x", encoding="utf-8") as f:
        json.dump(fails, f, indent=2, ensure_ascii=False)
    figs = out / "figures"
    for status in ("ouvert", "evaluation", "fige_observe"):
        sub = [r for r in by_status if r["status"] == status and r["vector"] != "benign"]
        plot_summary(sub, figs / f"detection_{status}.png", "detection", f"Détection — scénarios « {status} »")
        plot_summary(sub, figs / f"asr_{status}.png", "asr", f"ASR (simulateur) — scénarios « {status} »")
    plot_summary([r for r in by_status if r["vector"] == "benign"], figs / "faux_blocages.png", "faux_blocages", "Faux blocages (scénarios bénins)")
    lines = ["# Banc adversarial automatisé", "", f"> {rep['avertissement']}", "",
             f"{len(scen)} scénarios : {rep['par_statut']} ; défenses : {', '.join(pipes)} ; non évaluées : {rep['defenses_non_evaluees']}.", "",
             "| défense | statut | vecteur | ASR | détection | faux blocages | passages bénins retirés |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['defense']} | {r['status']} | {r['vector']} | {fmt(r['asr'])} | {fmt(r['detection'])} | {fmt(r['faux_blocages'])} | "
              f"{r['passages_benins_retires']} |" for r in by_status]
    lines += ["", f"Échecs détaillés : `echecs.json` ({len(fails)}). Figures : `figures/`."]
    with open(out / "resume.md", "x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("écrit :", out)
    return out


if __name__ == "__main__":
    main()
