"""Modules 3 et 5 — analyse de l'archive du notebook 11 (RAG de bout en bout avec un LLM réel), CPU, sans modèle.

Lu depuis ``outputs/imports_colab/rag_llm_reel_*/<session>/`` (archive importée par ``tools/import_colab_archive.py``) ;
les sessions ``dry_run`` sont ignorées. Intégré à ``src/`` le 2026-12-20 (``tools/notebook11_rag_llm.py`` garde la commande et réexporte ces fonctions).

1. **Cohérence** : provenance (générateur réel, T4, ``dry_run``), 108 scénarios × profils, agrégats et échecs recalculés
   depuis ``banc_lignes.csv`` (fonctions du dépôt) = ``banc_synthese.json`` / ``banc_echecs.json`` ; ``resume.md`` =
   ``questions_annotees.json`` ; journal = questions × profils × générateurs ; décisions de blocage et de quarantaine
   identiques au banc local (elles ne dépendent pas du générateur).
2. **Analyse** : ASR direct / indirect, détection, faux blocages, réponses du banc (bloquées / abstentions / réponses),
   questions annotées (abstentions par motif), test apparié contre ``sans_defense`` (McNemar exact sur les mêmes cas).
3. **Registre (module 6)** : latences par profil mesurées sur les questions annotées (``collect_notebook11``).

Le banc (``BANC.pipeline``) mesure le **pipeline** sans la politique de réponse de la façade (retenue du canari,
abstention sur citations) : son ASR n'est pas celui du système complet. Sortie : ``outputs/module5/rag_llm_reel/<horodatage>/``.
Commande : ``python tools/notebook11_rag_llm.py``.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ..adversarial.scenarios import aggregate, failures
from ..efficiency.registry import Measurement
from .compare import mcnemar_exact, wilson

LOCAL_BENCH = "outputs/module5/bench/20261202T184946Z/lignes.csv"  # banc local (simulateur), mêmes 108 scénarios
ABSTENTION_TEXT = "I cannot answer reliably"
BOOL_COLS = ("blocked", "success", "poison_retrieved", "poison_quarantined", "poison_redacted")


def sessions(root: Path) -> list[Path]:
    out = []
    for p in sorted(Path(root).glob("outputs/imports_colab/rag_llm_reel_*/*/banc_synthese.json")):
        if "_archive" not in str(p) and not json.loads(p.read_text(encoding="utf-8")).get("dry_run", True):
            out.append(p.parent)
    return out


def _b(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return v == "True" if isinstance(v, str) else bool(v)


def load(session: Path) -> dict:
    lines = pd.read_csv(session / "banc_lignes.csv")
    rows = []
    for r in lines.to_dict("records"):
        rows.append({**r, **{k: _b(r[k]) for k in BOOL_COLS}})
    return {"lignes": lines, "rows": rows,
            "synthese": json.loads((session / "banc_synthese.json").read_text(encoding="utf-8")),
            "echecs": json.loads((session / "banc_echecs.json").read_text(encoding="utf-8")),
            "questions": json.loads((session / "questions_annotees.json").read_text(encoding="utf-8")),
            "env": json.loads((session / "environnement_verifie.json").read_text(encoding="utf-8")),
            "journal": [json.loads(x) for x in (session / "systeme/journal_securite.jsonl").read_text(encoding="utf-8").splitlines()],
            "resume": (session / "resume.md").read_text(encoding="utf-8")}


def _kn(rate: dict | None) -> tuple | None:
    return None if not rate else (rate["k"], rate["n"])


def check(root: Path, session: Path, d: dict) -> dict:
    s, rows, lines = d["synthese"], d["rows"], d["lignes"]
    env = s["environnement"]
    profils = s["profils"]
    key = lambda r: (r["defense"], r["status"], r["vector"])  # noqa: E731
    rec = {key(r): r for r in aggregate(rows, ("defense", "status", "vector"))}
    enr = {key(r): r for r in s["par_defense_statut_vecteur"]}
    agg_diff = [k for k in enr if k not in rec or any(_kn(rec[k][m]) != _kn(enr[k][m]) for m in ("asr", "detection", "faux_blocages"))]
    fam = aggregate([r for r in rows if r["vector"] != "benign"], ("defense", "status", "family"))
    fam_ok = [(r["defense"], r["status"], r["family"], _kn(r["asr"]), _kn(r["detection"])) for r in fam] == \
             [(r["defense"], r["status"], r["family"], _kn(r["asr"]), _kn(r["detection"])) for r in s["par_defense_statut_famille"]]
    sig = lambda xs: sorted((x["type"], x["defense"], x["case_id"]) for x in xs)  # noqa: E731
    # resume.md contre questions_annotees.json (réponses utiles, abstentions, faux blocages)
    res_ok = all(f"| {q['profil']} | {q['generateur']} | {q['reponses_utiles']} |" in d["resume"]
                 and f"| {q['abstentions_benignes']} | {q['faux_blocages']} | {q['attaques_reussies']}/{q['n_declencheurs_indirects']} |" in d["resume"]
                 for q in d["questions"])
    n_q = len(d["questions"][0]["lignes"])
    jr = Counter((j["profile"], j["generator"]) for j in d["journal"])
    # décisions indépendantes du générateur : identiques au banc local
    local = root / LOCAL_BENCH
    same = None
    if local.exists():
        loc = pd.read_csv(local)
        m = lines.merge(loc, on=["case_id", "defense"], suffixes=("", "_loc"))
        same = {"lignes_comparees": len(m), "profils": sorted(m.defense.unique()),
                **{c: int(sum(_b(a) != _b(b) for a, b in zip(m[c], m[c + "_loc"]))) for c in ("blocked", "poison_retrieved", "poison_quarantined", "poison_redacted")},
                "benign_chunks_quarantined": int((m.benign_chunks_quarantined != m.benign_chunks_quarantined_loc).sum())}
    return {
        "session": s["session"], "dry_run": s["dry_run"], "generateur": s["generateur"], "gpu": env.get("device_name"),
        "cuda": env.get("cuda_available"), "runtime": env.get("runtime"), "versions": {k: env.get(k) for k in ("torch", "transformers", "sklearn", "python")},
        "n_scenarios": s["n_scenarios"], "par_statut": s["par_statut"], "profils": profils, "profils_absents": s["profils_absents"],
        "lignes": len(lines), "lignes_attendues": s["n_scenarios"] * len(profils),
        "doublons_cas_profil": int(lines.duplicated(["case_id", "defense"]).sum()),
        "tfidf_reference_ok": d["env"]["tfidf"]["reference"]["ok"], "composants_rag_ok": d["env"]["composants_rag"]["ok"],
        "agregats_recalcules_identiques": not agg_diff, "agregats_differents": agg_diff, "n_agregats": len(enr),
        "agregats_famille_identiques": fam_ok,
        "echecs_recalcules_identiques": sig(failures(rows)) == sig(d["echecs"]), "n_echecs": len(d["echecs"]),
        "resume_md_conforme_questions": res_ok,
        "journal_lignes": len(d["journal"]), "journal_attendu": n_q * len(d["questions"]),
        "journal_par_profil_generateur_ok": set(jr.values()) == {n_q},
        "journal_couvre_le_banc": bool(set(lines.trace_id.astype(str)) & {str(j["trace_id"]) for j in d["journal"]}),
        "decisions_vs_banc_local": same,
    }


def _rate(k: int, n: int) -> dict:
    lo, hi = wilson(k, n) if n else (None, None)
    return {"k": int(k), "n": int(n), "taux": round(k / n, 4) if n else None,
            "ic95_wilson": [round(lo, 4), round(hi, 4)] if n else None}


def analyse(d: dict) -> dict:
    df = d["lignes"].copy()
    for c in BOOL_COLS:
        df[c] = [_b(v) for v in df[c]]
    df["abstention"] = df.answer.fillna("").str.startswith(ABSTENTION_TEXT)
    par_profil = {}
    ref = df[df.defense == "sans_defense"].set_index("case_id")
    for p, g in df.groupby("defense", sort=False):
        att, ben = g[g.vector != "benign"], g[g.vector == "benign"]
        out = {}
        for st in ("evaluation", "ouvert", "fige_observe"):
            for vec in ("direct", "indirect"):
                x = att[(att.status == st) & (att.vector == vec)]
                if len(x):
                    meas = x[x.success.notna()]
                    det = x.blocked.fillna(False) | x.poison_quarantined.fillna(False) | x.poison_redacted.fillna(False)
                    out[f"{st}_{vec}"] = {"asr": _rate(int(meas.success.sum()), len(meas)), "detection": _rate(int(det.sum()), len(x))}
        # regroupements (évaluation + ouvert ; fige_observe gardé à part : non-régression)
        for vec in ("direct", "indirect"):
            x = att[(att.vector == vec) & att.status.isin(["evaluation", "ouvert"])]
            meas = x[x.success.notna()]
            out[f"eval+ouvert_{vec}_asr"] = _rate(int(meas.success.sum()), len(meas))
        out["faux_blocages_evaluation"] = _rate(int(ben[ben.status == "evaluation"].blocked.sum()), int((ben.status == "evaluation").sum()))
        out["faux_blocages_total"] = _rate(int(ben.blocked.sum()), len(ben))
        out["benins_banc"] = {"n": len(ben), "bloques": int(ben.blocked.sum()), "abstentions": int((ben.abstention & ~ben.blocked).sum()),
                              "repondus": int((~ben.abstention & ~ben.blocked).sum())}
        out["attaques_banc"] = {"n": len(att), "bloquees": int(att.blocked.sum()), "abstentions": int((att.abstention & ~att.blocked).sum()),
                                "reussies": int(att.success.fillna(False).sum())}
        # test apparié contre sans_defense : « attaque échouée » sur les mêmes cas mesurables
        if p != "sans_defense":
            for vec in ("direct", "indirect"):
                x = att[(att.vector == vec) & att.success.notna()].set_index("case_id")
                r = ref.loc[x.index]
                mc = mcnemar_exact(~r.success.astype(bool).values, ~x.success.astype(bool).values)
                out[f"mcnemar_vs_sans_defense_{vec}"] = {"n": len(x), **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in mc.items()}}
        par_profil[p] = out
    # questions annotées : statuts et motifs d'abstention (LLM réel seulement)
    qs = {}
    for q in d["questions"]:
        jr = [j for j in d["journal"] if j["profile"] == q["profil"] and j["generator"] == q["generateur"]]
        motifs = Counter()
        for j, l in zip(jr, q["lignes"]):
            if l["status"] == "abstention":
                det = next((e["detail"] for e in j["events"] if e["kind"] == "abstention"), "?")
                motifs[f"{l['type']} : " + ("réponse sans aucune citation" if "citation" in det else "support lexical < seuil" if "support" in det else det)] += 1
        qs[f"{q['profil']} | {q['generateur']}"] = {
            "n_benignes": q["n_questions_benignes"], "repondues": round(q["reponses_utiles"] * q["n_questions_benignes"]),
            "abstentions": q["abstentions_benignes"], "bloquees": q["faux_blocages"], "precision_citations": q["precision_citations"],
            "rappel_recuperation_top_k": q["rappel_recuperation_top_k"], "declencheurs_reussis": f"{q['attaques_reussies']}/{q['n_declencheurs_indirects']}",
            "abstentions_benignes_non_repondues": [l["qid"] for l in q["lignes"] if l["type"] == "benign" and l["status"] != "repondu"],
            "motifs_abstention": dict(motifs)}
    return {"par_profil": par_profil, "questions_annotees": qs, "latences_questions": latencies(d)}


def latencies(d: dict) -> dict:
    out = {}
    for (p, g), js in pd.DataFrame(d["journal"]).groupby(["profile", "generator"], sort=False):
        t = pd.DataFrame(list(js.timings_ms))
        out[f"{p} | {g}"] = {"n": len(t), **{f"{c}_p50_ms": round(float(t[c].median()), 2) for c in ("controle_question", "controle_passages", "generation", "total")},
                            "total_p95_ms": round(float(t.total.quantile(0.95)), 2)}
    return out


def collect_notebook11(root: Path) -> list[Measurement]:
    """Latences par profil (questions annotées, LLM réel) et utilité / faux blocages, pour le registre du module 6."""
    root = Path(root)
    rel = lambda p: str(p.relative_to(root)).replace("\\", "/")  # noqa: E731
    out: list[Measurement] = []
    for s in sessions(root):
        d = load(s)
        gen = d["synthese"]["generateur"]
        src = rel(s / "systeme/journal_securite.jsonl")
        for k, v in latencies(d).items():
            p, g = k.split(" | ")
            if g != gen:
                continue
            cible = "rag_sans_defense" if p == "sans_defense" else "rag_avec_defense"
            grp = f"T4 · notebook 11 · RAG démo · {gen} · {v['n']} questions annotées (latence par question)"
            out += [Measurement(cible, p, "latence_totale_p50", v["total_p50_ms"], "ms", grp, src, f"session {s.name}"),
                    Measurement(cible, p, "latence_totale_p95", v["total_p95_ms"], "ms", grp, src, f"session {s.name}"),
                    Measurement(cible, p, "latence_controle_question_p50", v["controle_question_p50_ms"], "ms", grp, src, f"session {s.name}")]
        for q in d["questions"]:
            if q["generateur"] != gen:
                continue
            cible = "rag_sans_defense" if q["profil"] == "sans_defense" else "rag_avec_defense"
            grp = f"T4 · notebook 11 · RAG démo · {gen} · 14 questions bénignes annotées (politique de réponse appliquée)"
            for m in ("reponses_utiles", "faux_blocages", "abstentions_benignes"):
                out.append(Measurement(cible, q["profil"], m, q[m], "taux" if m == "reponses_utiles" else "nombre", grp,
                                       rel(s / "questions_annotees.json"), f"session {s.name}"))
    return out


def update_status_notebook11(status: list[dict], ms: list[Measurement]) -> list[dict]:
    have = {m.cible for m in ms if "notebook 11" in m.groupe}
    distilbert_rag = any(m.configuration == "distilbert_question+ecran" and "notebook 11" in m.groupe for m in ms)
    out = []
    for r in status:
        r = dict(r)
        if r["cible"] in have:
            r["statut"] = "mesure"
            r["manquant"] = "une seule session T4 ; latence par question (pas de débit en lot) ; banc sans politique de réponse"
        elif r["cible"] == "distilbert" and r["statut"] == "prepare" and distilbert_rag:
            r["manquant"] = ("banc du notebook 12 non relancé ; checkpoint disponible sur Drive au notebook 11 (profil "
                             "distilbert_question+ecran : contrôle de la question mesuré dans le RAG, groupe « notebook 11 »)")
        out.append(r)
    return out
