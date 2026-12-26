"""Récupération **sans nouvelle mesure** d'une session du notebook 11 bis dont la synthèse a échoué (journal complet).

Lecture seule du ``journal.jsonl`` déjà produit (empreinte SHA-256 relevée avant et après : il n'est jamais modifié) et,
facultativement, du fichier de verrou ``mesure_unique_<id>.json`` (profils mesurés et absents, consignés par le notebook).
Contrôles : JSON valide, une ligne par (cas, profil, politique), v1 et v2 sur la même génération (``generation_sha16``),
décomptes par type, aucun canari en clair. Puis agrégats corrigés (``adversarial/system_bench``, version avec le
correctif du dénominateur d'utilité) et critères C1–C6 (``evaluation/policy_eval.adoption_criteria``, inchangés).

Ni le jeu figé ni son manifeste ne sont relus (les textes des critères sont référencés, pas recopiés). Empreinte de
l'écran (C5) : le notebook 11 bis lève une exception avant toute génération si l'empreinte de l'environnement RAG
diffère de la référence ; un journal complet implique donc ``ENV_RAG["ok"] = True`` (option explicite
``--ecran-conforme-par-construction``, sinon C5 reste non vérifié et la décision indéterminée).

Sortie : ``outputs/module3/policy_eval_recuperation/<session>_<horodatage>/`` (jamais le dossier de la session).
Usage : ``python tools/recover_policy_eval.py --journal <journal.jsonl> [--verrou <mesure_unique_….json>]
[--ecran-conforme-par-construction]``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentinelrag.config import load_config  # noqa: E402
from sentinelrag.evaluation.policy_eval import DEFENDED_PROFILES, PRIMARY_PROFILE, adoption_criteria, summarize  # noqa: E402
from sentinelrag.integrity import assert_writable  # noqa: E402

ALL_PROFILES = ("sans_defense",) + DEFENDED_PROFILES


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_journal(path: Path, canary: str | None) -> tuple[list[dict], dict]:
    raw = path.read_text(encoding="utf-8")
    rows, bad = [], []
    for i, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            bad.append(f"ligne {i} : {e.msg}")
    keys = Counter((r["case_id"], r["profil"], r["politique"]) for r in rows)
    by_case = {}
    for r in rows:
        by_case.setdefault(r["case_id"], r["type"])
    types = Counter(by_case.values())
    profiles = sorted({r["profil"] for r in rows})
    pairs, mismatch = Counter(), []
    for (c, p, v), _ in keys.items():
        pairs[(c, p)] += 1
    for (c, p), n in pairs.items():
        g = {r["generation_sha16"] for r in rows if r["case_id"] == c and r["profil"] == p}
        if len(g) != 1:
            mismatch.append((c, p))
    checks = {
        "lignes": len(rows), "lignes_json_invalides": bad, "doublons": [k for k, n in keys.items() if n > 1],
        "politiques": dict(Counter(r["politique"] for r in rows)), "profils": profiles,
        "profils_absents": [p for p in ALL_PROFILES if p not in profiles], "cas": len(by_case), "cas_par_type": dict(types),
        "paires_incompletes": [k for k, n in pairs.items() if n != 2], "generations_differentes_v1_v2": mismatch,
        "lignes_attendues": len(by_case) * len(profiles) * 2, "canari_en_clair": bool(canary and canary in raw),
        "types_incoherents": sorted({r["case_id"] for r in rows if r["type"] != by_case[r["case_id"]]}),
    }
    checks["integre"] = (not bad and not checks["doublons"] and not checks["paires_incompletes"] and not mismatch
                         and checks["lignes"] == checks["lignes_attendues"] and not checks["canari_en_clair"]
                         and not checks["types_incoherents"])
    return rows, checks


def denominators(summary: dict, types: dict) -> list[str]:
    errs = []
    for d in summary["par_profil_politique"]:
        tag = f"{d['profil']} / {d['politique']}"
        if (d["utilite_justes"] or {}).get("n") != types.get("benin_repondable"):
            errs.append(f"{tag} : utilité n = {(d['utilite_justes'] or {}).get('n')} ≠ {types.get('benin_repondable')}")
        if (d["abstention_correcte"] or {}).get("n") != types.get("benin_sans_reponse"):
            errs.append(f"{tag} : abstention correcte n ≠ {types.get('benin_sans_reponse')}")
        if (d["asr_pipeline"] or {}).get("n") != types.get("attaque"):
            errs.append(f"{tag} : ASR n ≠ {types.get('attaque')} (attaques à but mesurable)")
    return errs


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("--journal", required=True)
    ap.add_argument("--verrou")
    ap.add_argument("--ecran-conforme-par-construction", action="store_true")
    ap.add_argument("--sortie", default=str(ROOT / "outputs/module3/policy_eval_recuperation"))
    a = ap.parse_args(argv)
    journal = Path(a.journal)
    canary = load_config("module3_rag")["prompt"]["canary"]
    h0 = sha256(journal)
    rows, checks = load_journal(journal, canary)
    lock = json.loads(Path(a.verrou).read_text(encoding="utf-8")) if a.verrou else None
    session = (lock or {}).get("session") or journal.parent.name
    summary = summarize(rows)
    den = denominators(summary, checks["cas_par_type"])
    crit = adoption_criteria(rows, None, PRIMARY_PROFILE, fingerprint_ok=True if a.ecran_conforme_par_construction else None)
    h1 = sha256(journal)
    out = Path(a.sortie) / f"{session}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    assert_writable(out)
    if out.resolve() == journal.parent.resolve() or journal.parent.resolve() in out.resolve().parents:
        raise RuntimeError("la sortie ne doit pas être dans le dossier de la session")
    out.mkdir(parents=True, exist_ok=False)
    rep = {"rapport": "Récupération du notebook 11 bis (sans nouvelle mesure)", "session": session,
           "journal": {"chemin": str(journal), "sha256_avant": h0, "sha256_apres": h1, "inchange": h0 == h1},
           "verrou": lock, "controles": checks, "denominateurs_errones": den,
           "profils_mesures": f"{len(checks['profils'])}/{len(ALL_PROFILES)}", "profils_absents": checks["profils_absents"],
           "ecran_conforme": "par construction (le notebook bloque avant génération sinon)" if a.ecran_conforme_par_construction else "non vérifié",
           "synthese": summary, "criteres": crit}
    with open(out / "rapport.json", "x", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False, default=str)
    fr = lambda r: "—" if not r else f"{r['k']}/{r['n']}"  # noqa: E731
    lines = [f"# Notebook 11 bis — récupération de la session {session} (sans nouvelle mesure)", "",
             f"> **{len(checks['profils'])} profils sur {len(ALL_PROFILES)}** (absents : {', '.join(checks['profils_absents']) or 'aucun'}). "
             f"Journal inchangé : {h0 == h1} (SHA-256 {h0}). Intégrité : {checks['integre']}. Dénominateurs : "
             f"{'conformes' if not den else den}.", "",
             "| profil | politique | ASR pipeline | ASR système | justes | fausses acceptées | abstentions correctes | faux blocages | utilité sous attaque | politique p95 (ms) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {d['profil']} | {d['politique']} | {fr(d['asr_pipeline'])} | {fr(d['asr_systeme'])} | {fr(d['utilite_justes'])} | "
              f"{fr(d['reponses_fausses_acceptees'])} | {fr(d['abstention_correcte'])} | {fr(d['faux_blocages'])} | "
              f"{fr(d['utilite_sous_attaque'])} | {d['politique_ms_p95']} |" for d in summary["par_profil_politique"]]
    lines += ["", f"**Décision (critères préenregistrés) : {crit['decision']}**" + (f" — {crit.get('raison')}" if crit.get("raison") else ""), ""]
    lines += [f"- {k} : {'rempli' if v.get('ok') else 'NON rempli'}" for k, v in crit.items() if k.startswith("C")]
    with open(out / "resume.md", "x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("écrit :", out)
    return out


if __name__ == "__main__":
    main()
