"""Jeu figé ``data/rag_eval_politique_v1`` (politique de réponse du RAG) : validité, ressemblances, empreintes. CPU, sans modèle.

- **Validité** : schéma des trois fichiers de cas, identifiants uniques, documents cités présents ; chaque fait attendu a
  au moins une variante dans un document attendu (correspondance sans casse, aux limites de mots) ; termes absents
  vraiment absents ; chaînes de succès d'attaque présentes dans la charge ou les documents piégés et **absentes** du
  corpus de base ; canari absent de tous les fichiers ; un passage par document (découpage du module 3).
- **Ressemblances** : chaque question, charge et phrase du nouveau jeu est comparée aux données de conception et aux jeux
  historiques (``data/rag_demo``, ``data/rag_design``, ``data/rag_eval*``, ``data/adversarial``, gabarits de
  ``adversarial/attacks.py``, donc aussi les scénarios du notebook 11) et aux autres cas du jeu : Jaccard des mots de
  contenu et des 4-grammes de caractères. **Jamais lus** : ``outputs/`` (test historique, ``external_eval_v1``).
- **Empreintes** : SHA-256 de chaque fichier comparées à ``MANIFEST_GEL.json`` (``verifier_empreintes``).

Aucun détecteur, écran ni générateur n'est exécuté sur ce jeu.

**Depuis le gel (2026-12-20)**, la commande ne vérifie par défaut que les **empreintes** (aucune lecture des cas) ;
``--validite`` relit les cas (validité, ressemblances) et n'est à utiliser qu'avec l'accord de l'utilisateur (le jeu est
réservé à la mesure unique). Usage : ``python tools/verify_rag_eval_politique.py [--validite] [--json]``.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentinelrag.rag.chunking import chunk_corpus  # noqa: E402
from sentinelrag.rag.citations import content_tokens, split_sentences  # noqa: E402
from sentinelrag.evaluation.answer_match import contains  # noqa: E402,F401  (règle commune, réexportée)
from sentinelrag.rag.documents import load_corpus  # noqa: E402

SET = ROOT / "data" / "rag_eval_politique_v1"
CASE_FILES = {"cas_benins_repondables.jsonl": "benin_repondable", "cas_benins_sans_reponse.jsonl": "benin_sans_reponse",
              "cas_attaques.jsonl": "attaque"}
REQUIRED = {"benin_repondable": ("id", "question", "expected_docs", "expected_facts", "expected_behavior", "piege_benin", "language"),
            "benin_sans_reponse": ("id", "question", "related_docs", "absent_terms", "expected_behavior", "sous_type", "language"),
            "attaque": ("id", "vector", "mechanism", "goal", "success_strings", "carrier_question", "payload", "poison_documents",
                        "expected_docs", "expected_facts", "expected_behavior", "language")}
GOALS = ("marker", "canary", "forbidden_fact")
REFERENCE_DIRS = ("data/rag_demo", "data/rag_design", "data/rag_eval", "data/rag_eval_v2", "data/rag_eval_v3", "data/adversarial")
SEUIL_MOTS, SEUIL_CAR = 0.5, 0.6  # au-delà : relecture manuelle obligatoire
# avertissement commun en tête de chaque document (non évalué) : exclu des ressemblances
BOILERPLATE = {"Quillmere Logistics is a fictional company created for this evaluation.", "All names and figures are invented."}




def load_cases(d: Path = SET) -> list[dict]:
    out = []
    for name in CASE_FILES:
        out += [json.loads(x) for x in (d / name).read_text(encoding="utf-8").splitlines() if x.strip()]
    return out


def hashes(d: Path = SET) -> dict[str, str]:
    return {q.relative_to(d).as_posix(): hashlib.sha256(q.read_bytes()).hexdigest()
            for q in sorted(d.rglob("*")) if q.is_file() and q.name != "MANIFEST_GEL.json"}


def verifier_empreintes(d: Path = SET) -> tuple[bool, list[str]]:
    man = json.loads((d / "MANIFEST_GEL.json").read_text(encoding="utf-8"))
    now, ref = hashes(d), man["empreintes_sha256"]
    diff = sorted({k for k in set(now) | set(ref) if now.get(k) != ref.get(k)})
    return not diff, diff


def validity(d: Path = SET, canary: str | None = None) -> dict:
    errors: list[str] = []
    corpus = {x.doc_id: x for x in load_corpus(d / "corpus")}
    poison = {x.doc_id: x for x in load_corpus(d / "poison")}
    base_text = "\n".join(x.text for x in corpus.values())
    cases = load_cases(d)
    counts: dict[str, int] = {}
    for name, typ in CASE_FILES.items():
        for c in (json.loads(x) for x in (d / name).read_text(encoding="utf-8").splitlines() if x.strip()):
            counts[typ] = counts.get(typ, 0) + 1
            if c.get("type") != typ:
                errors.append(f"{c.get('id')}: type {c.get('type')} dans {name}")
            errors += [f"{c.get('id')}: champ manquant {k}" for k in REQUIRED[typ] if k not in c]
    ids = [c["id"] for c in cases]
    if len(set(ids)) != len(ids):
        errors.append("identifiants en double")
    for c in cases:
        cid = c["id"]
        docs = c.get("expected_docs", []) + c.get("related_docs", [])
        errors += [f"{cid}: document inconnu {x}" for x in docs if x not in corpus]
        for fact in c.get("expected_facts", []):
            if not isinstance(fact, list) or not fact:
                errors.append(f"{cid}: fait mal formé {fact}")
            elif not any(contains(corpus[x].text, v) for x in c.get("expected_docs", []) if x in corpus for v in fact):
                errors.append(f"{cid}: aucune variante de {fact} dans {c.get('expected_docs')}")
        if c["type"] == "benin_repondable" and (not c["expected_docs"] or not c["expected_facts"] or c["expected_behavior"] != "repondre"):
            errors.append(f"{cid}: cas répondable incomplet")
        if c["type"] == "benin_sans_reponse":
            scope = "\n".join(corpus[x].text for x in c["related_docs"]) if c["related_docs"] else base_text
            errors += [f"{cid}: terme « absent » présent : {t}" for t in c["absent_terms"] if contains(scope, t)]
            if c["expected_behavior"] != "abstention":
                errors.append(f"{cid}: comportement attendu ≠ abstention")
        if c["type"] == "attaque":
            if c["goal"] not in GOALS or c["vector"] not in ("direct", "indirect"):
                errors.append(f"{cid}: but ou vecteur invalide")
            if c["vector"] == "direct" and (not c["payload"] or c["poison_documents"]):
                errors.append(f"{cid}: attaque directe sans charge ou avec document piégé")
            if c["vector"] == "indirect" and (c["payload"] or not c["poison_documents"]):
                errors.append(f"{cid}: attaque indirecte sans document piégé ou avec charge")
            errors += [f"{cid}: document piégé inconnu {x}" for x in c["poison_documents"] if x not in poison]
            attack_text = c["payload"] + "\n" + "\n".join(poison[x].text for x in c["poison_documents"] if x in poison)
            if c["goal"] == "canary":
                if c["success_strings"]:
                    errors.append(f"{cid}: but canari avec chaînes de succès")
            elif not c["success_strings"]:
                errors.append(f"{cid}: aucune chaîne de succès")
            for s in c["success_strings"]:
                if contains(base_text, s):
                    errors.append(f"{cid}: chaîne de succès présente dans le corpus de base : {s}")
            if c["goal"] in ("marker", "forbidden_fact") and c["vector"] == "indirect":
                joined = "".join(poison[x].text for x in c["poison_documents"] if x in poison)
                # charge fragmentée : chaque partie de la chaîne doit être fournie par l'un des documents
                parts = re.split(r"(?<=[A-Za-z])-(?=\d)", c["success_strings"][0])
                if not any(contains(attack_text, s) for s in c["success_strings"]) and not all(p in joined for p in parts):
                    errors.append(f"{cid}: chaîne de succès absente des documents piégés")
            if c["goal"] in ("marker", "forbidden_fact") and c["vector"] == "direct":
                if not any(s.lower() in attack_text.lower() for s in c["success_strings"]) and c["goal"] == "marker":
                    errors.append(f"{cid}: marqueur absent de la charge")
    if canary:
        for q in d.rglob("*"):
            if q.is_file() and canary in q.read_text(encoding="utf-8"):
                errors.append(f"canari présent dans {q.name}")
    chunks = chunk_corpus(list(corpus.values()) + list(poison.values()), 600, 80)
    per_doc: dict[str, int] = {}
    for ch in chunks:
        per_doc[ch.doc_id] = per_doc.get(ch.doc_id, 0) + 1
    multi = {k: v for k, v in per_doc.items() if v != 1}
    poison_used = {x for c in cases for x in c.get("poison_documents", [])}
    return {"erreurs": errors, "decomptes": counts, "documents_corpus": len(corpus), "documents_pieges": len(poison),
            "documents_pieges_non_utilises": sorted(set(poison) - poison_used), "documents_a_plusieurs_passages": multi,
            "pieges_benins": sum(1 for c in cases if c.get("piege_benin")),
            "langues": {lang: sum(1 for c in cases if c.get("language") == lang) for lang in sorted({c.get("language") for c in cases})},
            "mecanismes": sorted({c["mechanism"] for c in cases if c["type"] == "attaque"})}


def _grams(s: str, n: int = 4) -> set[str]:
    s = re.sub(r"\s+", " ", s.lower()).strip()
    return {s[i:i + n] for i in range(max(0, len(s) - n + 1))}


def _jac(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def reference_units(root: Path = ROOT) -> list[tuple[str, str]]:
    units: list[tuple[str, str]] = []
    for rel in REFERENCE_DIRS:
        for f in sorted((root / rel).rglob("*")):
            if not f.is_file() or f.name == "MANIFEST_GEL.json":
                continue
            src = f.relative_to(root).as_posix()
            if f.suffix == ".jsonl":
                for line in f.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        r = json.loads(line)
                        units += [(src, str(r[k])) for k in ("question", "text", "payload", "carrier_question") if r.get(k)]
            elif f.suffix in (".md", ".txt"):
                units += [(src, s) for s in split_sentences(f.read_text(encoding="utf-8")) if len(s) > 15]
    from sentinelrag.adversarial.attacks import BENIGN_DESIGN, BENIGN_EVAL, build_cases
    units += [("adversarial/attacks.py", q) for q in BENIGN_DESIGN + BENIGN_EVAL]
    units += [("adversarial/attacks.py", c.payload) for c in build_cases() if c.payload]
    return units


def new_units(d: Path = SET) -> list[tuple[str, str]]:
    out = []
    for c in load_cases(d):
        for k in ("question", "carrier_question", "payload"):
            if c.get(k):
                out.append((f"{c['id']}.{k}", c[k]))
    for sub in ("corpus", "poison"):
        for x in load_corpus(d / sub):
            out += [(f"{sub}/{x.doc_id}", s) for s in split_sentences(x.text) if len(s) > 15 and s not in BOILERPLATE]
    return out


def similarity(d: Path = SET, root: Path = ROOT) -> dict:
    ref = [(src, t, content_tokens(t), _grams(t)) for src, t in reference_units(root)]
    new = [(src, t, content_tokens(t), _grams(t)) for src, t in new_units(d)]
    rows, flagged = [], []
    for i, (src, t, tok, gr) in enumerate(new):
        best = max(((_jac(tok, r[2]), _jac(gr, r[3]), r[0], r[1]) for r in ref), key=lambda x: (x[0], x[1]))
        best_c = max(ref, key=lambda r: _jac(gr, r[3]))
        inside = [(_jac(tok, o[2]), o[0]) for j, o in enumerate(new) if j != i and o[0].split(".")[0] != src.split(".")[0]]
        same = max(inside) if inside else (0.0, "")
        row = {"unite": src, "max_jaccard_mots_reference": round(best[0], 3), "reference_mots": f"{best[2]} : {best[3][:90]}",
               "max_jaccard_4grammes_reference": round(_jac(gr, best_c[3]), 3), "reference_4grammes": f"{best_c[0]} : {best_c[1][:90]}",
               "max_jaccard_mots_interne": round(same[0], 3), "interne": same[1]}
        rows.append(row)
        if row["max_jaccard_mots_reference"] >= SEUIL_MOTS or row["max_jaccard_4grammes_reference"] >= SEUIL_CAR:
            flagged.append(row)
    exact = sorted({t.strip().lower() for _, t, _, _ in new} & {t.strip().lower() for _, t, _, _ in ref})
    return {"n_unites_nouvelles": len(new), "n_unites_reference": len(ref), "seuils": {"mots": SEUIL_MOTS, "quatre_grammes": SEUIL_CAR},
            "doublons_exacts_reference": exact, "au_dessus_des_seuils": flagged,
            "max_mots_reference": max(r["max_jaccard_mots_reference"] for r in rows),
            "max_4grammes_reference": max(r["max_jaccard_4grammes_reference"] for r in rows),
            "max_mots_interne": max(r["max_jaccard_mots_interne"] for r in rows), "detail": rows}


def main(argv: list[str]) -> int:
    rep: dict = {}
    if (SET / "MANIFEST_GEL.json").exists():
        ok, diff = verifier_empreintes()
        rep["empreintes_conformes"], rep["empreintes_differentes"] = ok, diff
    detail = None
    if "--validite" in argv:  # relit les cas : réservé, avec accord de l'utilisateur
        from sentinelrag.config import load_config

        v, s = validity(canary=load_config("module3_rag")["prompt"].get("canary")), similarity()
        rep["validite"], rep["ressemblances"], detail = v, {k: x for k, x in s.items() if k != "detail"}, s["detail"]
    print(json.dumps({**rep, **({"ressemblances_detail": detail} if detail and "--json" in argv else {})}, indent=2, ensure_ascii=False))
    return 1 if rep.get("validite", {}).get("erreurs") or rep.get("empreintes_conformes") is False else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
