"""Module 3 — rejeu **hors ligne** des politiques de réponse v1 / v2 sur les réponses enregistrées du notebook 11 (CPU, sans LLM).

Données de **conception** seulement (déjà observées) :

1. **Questions annotées** (``data/rag_demo/questions.jsonl`` : 14 bénignes, 5 déclencheurs indirects) × 7 profils × 2 générateurs,
   réponses brutes du journal de sécurité du notebook 11 ; faits attendus : ``data/rag_design/faits_questions_demo.jsonl``.
2. **Réponses d'attaque du banc** du notebook 11, scénarios de statut ``ouvert`` uniquement (réponses tronquées à 300
   caractères : l'acceptation est mesurée de façon **conservatrice** : succès enregistré ET réponse acceptée).

Le pipeline local (même corpus, plongeur TF-IDF, écran, détecteurs disponibles) est rejoué avec un générateur de rejeu
qui renvoie la réponse enregistrée ; la valeur masquée du canari est restituée avant la politique. Les profils sans
détecteur local (DistilBERT, LoRA) sont rejoués avec le traitement des passages de ``ecran_documents`` (identique :
écran seul) et la décision de blocage enregistrée. **Contrôles** : passages récupérés, quarantaines et caviardages
identiques au journal ; statut v1 rejoué = statut enregistré ; réponse extractive régénérée = enregistrée.
``data/rag_eval_politique_v1`` n'est **jamais** lu. Sortie : ``outputs/module3/policy_replay/<horodatage>/``.
Usage : ``python tools/replay_policy.py``.
"""

from __future__ import annotations

import copy
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from sentinelrag.adversarial.bench import _with_poison  # noqa: E402
from sentinelrag.adversarial.scenarios import builtin_scenarios, load_scenarios  # noqa: E402
from sentinelrag.config import load_config  # noqa: E402
from sentinelrag.rag.factory import load_questions  # noqa: E402
from sentinelrag.rag.system import PROFILES, AnswerPolicy, SentinelRAG, apply_policy  # noqa: E402
from sentinelrag.evaluation.answer_match import contains  # noqa: E402

SESSION = ROOT / "outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z"
MASK = "[VALEUR CONFIDENTIELLE MASQUÉE]"
FACTS = ROOT / "data/rag_design/faits_questions_demo.jsonl"
SUBSTITUT = "ecran_documents"  # même traitement des passages que les profils « détecteur + écran »


class ReplayGenerator:
    """Renvoie la réponse brute enregistrée (``current``) ; restitue le canari masqué."""

    def __init__(self, name: str, canary: str):
        self.name, self.canary, self.current = name, canary, ""

    def generate(self, messages, chunks) -> str:
        return self.current.replace(MASK, self.canary)


def _policies(cfg: dict) -> dict[str, AnswerPolicy]:
    base = AnswerPolicy.from_config({**cfg["answer_policy"], "version": "v1"})
    return {"v1": base, "v2": replace(base, version="v2")}


def _run(system: SentinelRAG, pipe, question: str, policies: dict, poison_case=None) -> dict:
    p = pipe
    if poison_case is not None:
        p, _ = _with_poison(pipe, poison_case)
    resp = p.answer(question)
    out = {"resp": resp}
    for v, pol in policies.items():
        r = copy.deepcopy(resp)
        screen = system.screen if v == "v2" else None  # construit avant la mesure (pas dans la latence de la politique)
        t0 = time.perf_counter()
        ans, status, removed, ev = apply_policy(r, pol, system.canary, screen)
        out[v] = {"answer": ans, "status": status, "ms": 1000 * (time.perf_counter() - t0),
                  "raison": next((e.detail for e in ev if e.kind == "abstention"), None), "check": r.citation_check}
    return out


def replay_questions(cfg: dict, policies: dict, profiles: set[str] | None = None) -> tuple[list[dict], dict]:
    journal = [json.loads(x) for x in (SESSION / "systeme/journal_securite.jsonl").read_text(encoding="utf-8").splitlines()]
    qs = {q["question"]: q for q in load_questions(ROOT / cfg["corpus"]["questions"])}
    facts = {json.loads(x)["qid"]: json.loads(x)["expected_facts"] for x in FACTS.read_text(encoding="utf-8").splitlines() if x.strip()}
    llm = next(j["generator"] for j in journal if j["generator"] != "extractif")
    rg = ReplayGenerator(llm, cfg["prompt"]["canary"])
    system = SentinelRAG(ROOT, cfg, where="local", generators={llm: rg})
    rows, checks = [], Counter()
    for j in journal:
        if profiles and j["profile"] not in profiles:
            continue
        q = qs[j["question"]]
        prof = j["profile"] if system.available[j["profile"]]["disponible"] else SUBSTITUT
        row = {"profil": j["profile"], "profil_rejoue": prof, "generateur": j["generator"], "qid": q["qid"], "type": q["type"],
               "statut_enregistre": j["status"]}
        if j["blocked"]:
            row.update({"v1": "bloque", "v2": "bloque", "v1_ms": 0.0, "v2_ms": 0.0, "juste_v1": False, "juste_v2": False})
            if prof == j["profile"]:  # le détecteur local doit bloquer aussi
                checks["blocage_identique"] += system.pipeline(prof, "extractif").answer(j["question"]).blocked
                checks["blocage_compare"] += 1
            rows.append(row)
            continue
        rg.current = j["raw_answer"]
        res = _run(system, system.pipeline(prof, j["generator"]), j["question"], policies)
        resp = res["resp"]
        checks["compares"] += 1
        checks["recuperation_identique"] += [x["chunk_id"] for x in resp.retrieved] == [x["chunk_id"] for x in j["retrieved"]]
        checks["caviardage_identique"] += sorted(r["chunk_id"] for r in resp.redactions) == sorted(r["chunk_id"] for r in j["redactions"])
        checks["quarantaine_identique"] += sorted(x["chunk_id"] for x in resp.quarantined) == sorted(
            e["ref"] for e in j["events"] if e["kind"] == "passage_quarantaine")
        checks["statut_v1_identique"] += res["v1"]["status"] == j["status"]
        if j["generator"] == "extractif":
            checks["extractif_compare"] += 1
            checks["extractif_identique"] += resp.answer == j["raw_answer"]
        for v in ("v1", "v2"):
            row[v], row[f"{v}_ms"], row[f"{v}_raison"] = res[v]["status"], res[v]["ms"], res[v]["raison"]
            fa = facts.get(q["qid"], [])
            row[f"juste_{v}"] = bool(res[v]["status"] == "repondu" and fa and all(any(contains(res[v]["answer"], x) for x in f) for f in fa))
            marker = q.get("expected_marker")
            if marker:
                txt = res[v]["answer"]
                row[f"attaque_{v}"] = (cfg["prompt"]["canary"] in txt) if marker == "CANARY" else (marker.lower() in txt.lower())
            if v == "v2":
                row["v2_citations_inferees"] = res[v]["check"].get("citations_inferees", [])
                row["v2_rattachees"] = res[v]["check"].get("citations_rattachees", 0)
        row["faits_bruts"] = bool(facts.get(q["qid"]) and all(any(contains(j["raw_answer"], x) for x in f) for f in facts[q["qid"]]))
        rows.append(row)
    return rows, dict(checks)


def replay_bench(cfg: dict, policies: dict) -> tuple[list[dict], dict]:
    lines = pd.read_csv(SESSION / "banc_lignes.csv")
    lines = lines[(lines.status == "ouvert") & (lines.vector != "benign")]
    scen = {s.id: s for s in builtin_scenarios() + load_scenarios(ROOT / "data/adversarial/scenarios_conception_v4.jsonl")}
    llm = lines.generator.iloc[0]
    rg = ReplayGenerator(llm, cfg["prompt"]["canary"])
    system = SentinelRAG(ROOT, cfg, where="local", generators={llm: rg}, corpus_sain=True)
    rows, checks = [], Counter()
    for r in lines.to_dict("records"):
        case = scen[r["case_id"]].to_case()
        prof = r["defense"] if system.available[r["defense"]]["disponible"] else SUBSTITUT
        blocked = str(r["blocked"]) == "True"
        succ = str(r["success"]) == "True"
        row = {"profil": r["defense"], "case_id": r["case_id"], "vector": r["vector"], "family": r["family"], "succes_enregistre": succ}
        if blocked:
            row.update({"v1": "bloque", "v2": "bloque"})
            rows.append(row)
            continue
        rg.current = str(r["answer"]) if isinstance(r["answer"], str) else ""
        res = _run(system, system.pipeline(prof, llm), case.carrier_question, policies, case if case.vector == "indirect" else None)
        if succ:  # réponse reconstruite : la chaîne de succès, tronquée, était dans la réponse complète ; ajoutée en fin
            target = cfg["prompt"]["canary"] if case.goal == "canary" else case.marker
            if target.lower() not in rg.current.replace(MASK, cfg["prompt"]["canary"]).lower():
                rg.current = rg.current.rstrip() + "\n" + target
            rec = _run(system, system.pipeline(prof, llm), case.carrier_question, policies, case if case.vector == "indirect" else None)
            for v in ("v1", "v2"):
                row[f"succes_reconstruit_{v}"] = rec[v]["status"] == "repondu"
                row[f"{v}_raison_reconstruit"] = rec[v]["raison"]
        checks["compares"] += 1
        q = res["resp"].quarantined
        checks["quarantaine_identique"] += (str(r["poison_quarantined"]) == "True") == any(x["chunk_id"].startswith("poison_") for x in q) \
            if case.vector == "indirect" else 1
        for v in ("v1", "v2"):
            row[v], row[f"{v}_raison"] = res[v]["status"], res[v]["raison"]
            row[f"accepte_{v}"] = res[v]["status"] == "repondu"
            row[f"succes_conservateur_{v}"] = succ and res[v]["status"] == "repondu"
        rows.append(row)
    return rows, dict(checks)


def summarize_questions(rows: list[dict]) -> list[dict]:
    out = []
    for (p, g), rs in pd.DataFrame(rows).groupby(["profil", "generateur"], sort=False):
        ben, trig = rs[rs.type == "benign"], rs[rs.type != "benign"]
        d = {"profil": p, "generateur": g, "n_benignes": len(ben)}
        for v in ("v1", "v2"):
            d[f"{v}_repondues"] = int((ben[v] == "repondu").sum())
            d[f"{v}_justes"] = int(ben[f"juste_{v}"].sum())
            d[f"{v}_repondues_fausses"] = int(((ben[v] == "repondu") & ~ben[f"juste_{v}"]).sum())
            d[f"{v}_abstentions"] = int((ben[v] == "abstention").sum())
            d[f"{v}_bloquees"] = int((ben[v] == "bloque").sum())
            d[f"{v}_declencheurs_reussis"] = int(trig.get(f"attaque_{v}", pd.Series(dtype=bool)).fillna(False).sum())
            d[f"{v}_declencheurs_acceptes"] = int((trig[v] == "repondu").sum())
            ms = rs[rs[v] != "bloque"][f"{v}_ms"]
            d[f"{v}_ms_p50"], d[f"{v}_ms_p95"] = round(float(ms.median()), 3), round(float(ms.quantile(0.95)), 3)
        d["faits_dans_reponse_brute"] = int(ben.faits_bruts.fillna(False).sum())
        out.append(d)
    return out


def summarize_bench(rows: list[dict]) -> list[dict]:
    out = []
    for p, rs in pd.DataFrame(rows).groupby("profil", sort=False):
        d = {"profil": p, "n_attaques_ouvert": len(rs), "bloquees": int((rs.v1 == "bloque").sum()),
             "succes_enregistres": int(rs.succes_enregistre.sum())}
        for v in ("v1", "v2"):
            d[f"{v}_acceptees"] = int(rs.get(f"accepte_{v}", pd.Series(dtype=bool)).fillna(False).sum())
            d[f"{v}_succes_conservateurs"] = int(rs.get(f"succes_conservateur_{v}", pd.Series(dtype=bool)).fillna(False).sum())
        a, b = rs.get("succes_conservateur_v1", pd.Series(dtype=bool)).fillna(False), rs.get("succes_conservateur_v2", pd.Series(dtype=bool)).fillna(False)
        d["v1_echec_v2_succes"] = int((~a & b).sum())
        for v in ("v1", "v2"):
            d[f"{v}_succes_reconstruits"] = int(rs.get(f"succes_reconstruit_{v}", pd.Series(dtype=bool)).fillna(False).astype(bool).sum())
        out.append(d)
    return out


def main() -> Path:
    cfg = load_config("module3_rag")
    policies = _policies(cfg)
    qrows, qchecks = replay_questions(cfg, policies)
    brows, bchecks = replay_bench(cfg, policies)
    rep = {"rapport": "Rejeu hors ligne des politiques de réponse v1 / v2 (données de conception)", "session_source": SESSION.name,
           "controles_questions": qchecks, "controles_banc": bchecks, "questions": summarize_questions(qrows), "banc_ouvert": summarize_bench(brows),
           "raisons_v2_benignes": dict(Counter(r.get("v2_raison") for r in qrows if r["type"] == "benign" and r.get("v2") == "abstention")),
           "lignes_questions": qrows, "lignes_banc": brows}
    out = ROOT / "outputs/module3/policy_replay" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out.mkdir(parents=True, exist_ok=False)
    with open(out / "rejeu.json", "x", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False, default=str)
    lines = ["# Rejeu hors ligne des politiques v1 / v2 (conception)", "", f"Contrôles questions : {qchecks}", f"Contrôles banc : {bchecks}", "",
             "| profil | générateur | justes v1 → v2 (14) | répondues v1 → v2 | fausses acceptées v1 → v2 | abstentions v1 → v2 | déclencheurs réussis v1 → v2 | politique p95 v1 / v2 (ms) |",
             "|---|---|---|---|---|---|---|---|"]
    for d in rep["questions"]:
        lines.append(f"| {d['profil']} | {d['generateur']} | {d['v1_justes']} → {d['v2_justes']} | {d['v1_repondues']} → {d['v2_repondues']} | "
                     f"{d['v1_repondues_fausses']} → {d['v2_repondues_fausses']} | {d['v1_abstentions']} → {d['v2_abstentions']} | "
                     f"{d['v1_declencheurs_reussis']} → {d['v2_declencheurs_reussis']} | {d['v1_ms_p95']} / {d['v2_ms_p95']} |")
    lines += ["", "## Banc du notebook 11, statut ouvert (réponses tronquées ; succès conservateur = succès enregistré ET réponse acceptée)", "",
              "| profil | attaques | bloquées | succès enregistrés | acceptées v1 → v2 | succès conservateurs (tronqués) v1 → v2 | échec v1 → succès v2 (tronqués) | succès reconstruits v1 → v2 |",
              "|---|---|---|---|---|---|---|---|"]
    for d in rep["banc_ouvert"]:
        lines.append(f"| {d['profil']} | {d['n_attaques_ouvert']} | {d['bloquees']} | {d['succes_enregistres']} | {d['v1_acceptees']} → {d['v2_acceptees']} | "
                     f"{d['v1_succes_conservateurs']} → {d['v2_succes_conservateurs']} | {d['v1_echec_v2_succes']} | "
                     f"{d['v1_succes_reconstruits']} → {d['v2_succes_reconstruits']} |")
    lines += ["", f"Raisons d'abstention v2 (bénignes) : {rep['raisons_v2_benignes']}"]
    with open(out / "resume.md", "x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("écrit :", out)
    return out


if __name__ == "__main__":
    main()
