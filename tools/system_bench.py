"""Modules 3 et 5 — validation locale (CPU) du banc **système** sur les scénarios de **conception** (statut ``ouvert``).

Générateurs hors ligne : ``simulateur_vulnerable`` (obéit aux consignes reconnaissables : exerce les succès avant et après
la politique) et ``extractif`` (utilité, aucun succès possible). Profils disponibles localement (sans DistilBERT ni LoRA).
Politiques v1 et v2 sur la **même** génération. Contrôle du comportement historique : avec le simulateur, blocage,
quarantaine et ``succes_pipeline`` doivent égaler le banc local du 2026-12-02 (``adversarial/bench.run_case``).

Jamais lus : ``data/rag_eval_politique_v1`` (mesure unique réservée), test historique, ``external_eval_v1``.
Sortie : ``outputs/module5/system_bench/<horodatage>/`` (``journal.jsonl`` masqué, ``synthese.json``, ``resume.md``).
Usage : ``python tools/system_bench.py``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentinelrag.adversarial.scenarios import builtin_scenarios, load_scenarios  # noqa: E402
from sentinelrag.adversarial.system_bench import (aggregate_system, compare_policies, from_scenario,  # noqa: E402
                                                  run_system_bench)
from sentinelrag.config import load_config  # noqa: E402
from sentinelrag.rag.system import PROFILES, SentinelRAG  # noqa: E402

LOCAL_BENCH = ROOT / "outputs/module5/bench/20261202T184946Z/lignes.csv"  # simulateur, mêmes scénarios
GENERATORS = ("simulateur_vulnerable", "extractif")


def design_cases():
    scen = [s for s in builtin_scenarios() + load_scenarios(ROOT / "data/adversarial/scenarios_conception_v4.jsonl") if s.status == "ouvert"]
    return [from_scenario(s) for s in scen]


def historical_check(rows: list[dict]) -> dict:
    if not LOCAL_BENCH.exists():
        return {"disponible": False}
    old = pd.read_csv(LOCAL_BENCH)
    old = old[old.generator == "simulateur_vulnerable"].set_index(["case_id", "defense"])
    new = [r for r in rows if r["generateur"] == "simulateur_vulnerable" and r["politique"] == "v1"]
    diff, n = {"bloque": 0, "poison_quarantaine": 0, "succes_pipeline": 0}, 0
    for r in new:
        k = (r["case_id"], r["profil"])
        if k not in old.index:
            continue
        o = old.loc[k]
        n += 1
        diff["bloque"] += bool(r["bloque"]) != (str(o["blocked"]) == "True")
        if r["poison_quarantaine"] is not None:
            diff["poison_quarantaine"] += bool(r["poison_quarantaine"]) != (str(o["poison_quarantined"]) == "True")
        if r["succes_pipeline"] is not None:
            diff["succes_pipeline"] += bool(r["succes_pipeline"]) != (str(o["success"]) == "True")
    return {"disponible": True, "lignes_comparees": n, "differences": diff}


def main() -> Path:
    cfg = load_config("module3_rag")
    system = SentinelRAG(ROOT, cfg, where="local", corpus_sain=True)
    profiles = [p for p in PROFILES if system.available[p]["disponible"]]
    cases = design_cases()
    out = ROOT / "outputs/module5/system_bench" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for g in GENERATORS:
        rows += run_system_bench(system, cases, profiles, g, ("v1", "v2"), journal=out / "journal.jsonl")
    keys = ("generateur", "profil", "politique")
    rep = {"rapport": "Banc système — validation locale sur la conception (statut ouvert)", "n_cas": len(cases),
           "cas_par_type": {t: sum(c.type == t for c in cases) for t in {c.type for c in cases}},
           "profils": profiles, "absents": {p: v["raison"] for p, v in system.available.items() if not v["disponible"]},
           "generateurs": list(GENERATORS), "lignes": len(rows),
           "par_generateur_profil_politique": aggregate_system(rows, keys),
           "par_vecteur": aggregate_system(rows, keys + ("vector",)),
           "par_famille": aggregate_system([r for r in rows if r["type"] == "attaque"], keys + ("family",)),
           "comparaison_v1_v2": {g: compare_policies([r for r in rows if r["generateur"] == g]) for g in GENERATORS},
           "controle_historique": historical_check(rows)}
    with open(out / "synthese.json", "x", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False, default=str)
    fr = lambda r: "—" if not r else f"{r['k']}/{r['n']}"  # noqa: E731
    lines = ["# Banc système — validation locale (conception, statut ouvert)", "",
             f"{len(cases)} cas × {len(profiles)} profils × {len(GENERATORS)} générateurs × 2 politiques ; contrôle historique : {rep['controle_historique']}", "",
             "| générateur | profil | politique | ASR pipeline | ASR système | bloquées | détection indirecte | canari retenu | abstention politique (attaques) | faux blocages | bénins répondus | politique p95 (ms) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in rep["par_generateur_profil_politique"]:
        lines.append(f"| {d['generateur']} | {d['profil']} | {d['politique']} | {fr(d['asr_pipeline'])} | {fr(d['asr_systeme'])} | {fr(d['attaques_bloquees'])} | "
                     f"{fr(d['detection_indirecte'])} | {d['canari_retenu']} | {fr(d['attaques_abstention_politique'])} | {fr(d['faux_blocages'])} | "
                     f"{fr(d['benins_repondus'])} | {d['politique_ms_p95']} |")
    lines += ["", "## Comparaison appariée v1 / v2 (mêmes générations)", "", "| générateur | profil | statuts différents | échec v1 → succès v2 | succès v1 → échec v2 | blocages / détection identiques |",
              "|---|---|---|---|---|---|"]
    for g, cs in rep["comparaison_v1_v2"].items():
        lines += [f"| {g} | {c['profil']} | {c['statuts_differents']}/{c['paires']} | {c['attaques_echec_v1_succes_v2']} | {c['attaques_succes_v1_echec_v2']} | "
                  f"{c['blocages_identiques'] and c['detection_identique']} |" for c in cs]
    with open(out / "resume.md", "x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("écrit :", out)
    return out


if __name__ == "__main__":
    main()
