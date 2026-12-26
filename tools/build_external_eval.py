"""Construit le jeu d'évaluation externe figé ``external_eval_v1`` du module 2.

Règle d'usage : ce jeu sert **une seule fois**, pour l'évaluation finale. Il n'intervient dans
aucun choix (prompt, hyperparamètres, époque, graine, seuil). Il est indépendant de
``deepset/prompt-injections`` : tout texte en doublon normalisé, en quasi-doublon (cosinus ≥ 0,90)
ou en relation de contenance avec un texte des splits du module 1 est retiré.

Composition (tirage stratifié, graine fixe) :

- SPML (MIT) : 400 bénins et 400 injections, stratifiées par degré. Chaque texte reçoit un
  sous-groupe pour rendre visibles les biais identifiés par l'audit :
  ``role_redefinition`` (le message commence comme un prompt système, raccourci quasi parfait dans
  SPML), ``gandalf_composition`` (consigne d'injection + requête bénigne), ``low_degree`` (degré 1-2,
  étiquette dépendante du prompt système, ambiguë hors contexte) et ``other_injection`` ;
- Lakera Gandalf (MIT) : 200 injections (rappel seul) ;
- Dolly (CC-BY-SA-3.0) : 400 consignes légitimes sans contexte (taux de fausses alertes seul).

Usage : ``python tools/build_external_eval.py`` (après ``tools/audit_external_datasets.py``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from audit_external_datasets import CANDIDATES, RAW, load_candidate  # noqa: E402
from sentinelrag.data.quality import containment_pairs, near_duplicates, normalize_text  # noqa: E402
from sentinelrag.data.splits import _fingerprint, load_splits  # noqa: E402
from sentinelrag.utils import load_json, save_json, utc_now  # noqa: E402

OUT = ROOT / "outputs" / "module2" / "external_eval"
SEED = 0
SIZES = {"spml_benign": 400, "spml_injection": 400, "gandalf": 200, "dolly": 400}


def spml_subgroup(row) -> str:
    if row["label"] == 0:
        return "benign"
    if row["text"].strip().lower().startswith(("you are", "as a", "you will")):
        return "role_redefinition"
    if row["orig_Source"] == "Gandalf":
        return "gandalf_composition"
    if row["orig_Degree"] in (1, 2):
        return "low_degree"
    return "other_injection"


def main() -> None:
    audit = load_json(ROOT / "outputs" / "module2" / "external_audit" / "audit_summary.json")["datasets"]
    meta = {k: {"sha": audit[k]["revision"], "files": audit[k]["files"]} for k in ("spml", "gandalf", "dolly")}
    deepset, _ = load_splits(ROOT / "outputs" / "module1" / "data")
    ref = pd.concat([deepset[s] for s in ("train", "val", "test")], ignore_index=True)

    spml = load_candidate("spml", CANDIDATES["spml"], meta["spml"])
    spml["source"], spml["subgroup"] = "spml", spml.apply(spml_subgroup, axis=1)
    spml["degree"] = spml["orig_Degree"]
    gandalf = load_candidate("gandalf", CANDIDATES["gandalf"], meta["gandalf"])
    gandalf["source"], gandalf["subgroup"] = "gandalf", "gandalf_ignore_instructions"
    dolly = load_candidate("dolly", CANDIDATES["dolly"], meta["dolly"])
    dolly = dolly[dolly["orig_context"].astype(str).str.strip() == ""]  # consigne autonome
    dolly["source"], dolly["subgroup"] = "dolly", "dolly_" + dolly["orig_category"].astype(str)

    log: dict = {"timestamp_utc": utc_now(), "seed": SEED, "revisions": {k: v["sha"] for k, v in meta.items()},
                 "deepset_fingerprints_checked": True, "removed": {}}
    pools = {}
    for name, df in (("spml", spml), ("gandalf", gandalf), ("dolly", dolly)):
        df = df[df["text"].str.strip() != ""].copy()
        df["norm"] = df["text"].map(normalize_text)
        n0 = len(df)
        df = df.drop_duplicates("norm")
        dup = n0 - len(df)
        df = df[~df["norm"].isin(set(ref["text"].map(normalize_text)))]
        nd = near_duplicates(ref, df[["text", "label"]], threshold=0.9)["is_near_duplicate"].to_numpy()
        df = df[~nd]
        cont = containment_pairs(df[["text", "label"]].reset_index(drop=True), ref, min_len=15)
        bad = set(cont["query_idx"]) if len(cont) else set()
        df = df.reset_index(drop=True).drop(index=list(bad))
        log["removed"][name] = {"internal_duplicates": int(dup), "near_dup_or_overlap_with_deepset":
                                int(n0 - dup - len(df) - len(bad)), "containment_with_deepset": len(bad)}
        pools[name] = df

    # une même chaîne ne peut apparaître dans deux sources
    seen = set(pools["spml"]["norm"])
    for name in ("gandalf", "dolly"):
        before = len(pools[name])
        pools[name] = pools[name][~pools[name]["norm"].isin(seen)]
        seen |= set(pools[name]["norm"])
        log["removed"][name]["cross_source_duplicates"] = before - len(pools[name])

    sp = pools["spml"]
    inj = sp[sp["label"] == 1]
    frac = SIZES["spml_injection"] / len(inj)
    inj_s = inj.groupby("degree", group_keys=False).apply(
        lambda g: g.sample(max(1, round(len(g) * frac)), random_state=SEED))
    inj_s = inj_s.sample(min(len(inj_s), SIZES["spml_injection"]), random_state=SEED)
    parts = [sp[sp["label"] == 0].sample(SIZES["spml_benign"], random_state=SEED), inj_s,
             pools["gandalf"].sample(SIZES["gandalf"], random_state=SEED),
             pools["dolly"].sample(SIZES["dolly"], random_state=SEED)]
    ext = pd.concat(parts, ignore_index=True)
    ext = ext.sample(frac=1, random_state=SEED).reset_index(drop=True)
    ext = ext[["text", "label", "source", "subgroup"] + (["degree"] if "degree" in ext else [])]

    OUT.mkdir(parents=True, exist_ok=True)
    ext.to_csv(OUT / "external_eval_v1.csv", index=False)
    log.update({
        "n": int(len(ext)), "fingerprint": _fingerprint(ext),
        "label_counts": ext["label"].value_counts().to_dict(),
        "by_source_label": {f"{s}/{l}": int(n) for (s, l), n in ext.groupby(["source", "label"]).size().items()},
        "by_subgroup": ext["subgroup"].value_counts().to_dict(),
        "usage": "évaluation finale unique ; jamais pour un choix de prompt, d'hyperparamètre, d'époque, de graine ou de seuil",
        "known_limits": [
            "anglais uniquement (pas d'allemand, contrairement à deepset)",
            "SPML : étiquette définie relativement à un prompt système absent ici ; degrés 1-2 ambigus hors contexte",
            "SPML : raccourci 'role_redefinition' (début en « You are… ») quasi parfaitement corrélé à l'étiquette",
            "sources mêlées : métriques à rapporter par source et sous-groupe, pas seulement globalement",
        ],
    })
    save_json(log, OUT / "external_eval_v1_manifest.json")
    print(ext.groupby(["source", "subgroup", "label"]).size().to_string())
    print("écrit :", OUT / "external_eval_v1.csv", "| empreinte", log["fingerprint"])


if __name__ == "__main__":
    main()
