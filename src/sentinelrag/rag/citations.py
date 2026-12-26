"""Contrôle des citations et de l'intégrité des passages (module 3). Ce sont des **mesures**, pas des garanties.

- ``check_citations`` : pour chaque phrase de la réponse, part de ses mots de contenu présents dans les passages
  qu'elle cite (*support lexical*). Une phrase est « non étayée » si ce support est inférieur à ``min_support``.
  Sont aussi relevées les phrases de contenu sans citation, les citations absentes du contexte fourni et les
  citations d'un passage mis en quarantaine (le modèle cite un passage qu'il n'a pas reçu : signe d'une
  hallucination ou d'une fuite d'identifiant). Un support lexical élevé ne prouve pas que la phrase est vraie
  ni qu'elle est déduite du passage (paraphrase, négation) : c'est un filtre grossier, utile pour repérer
  les citations de complaisance d'un LLM.
- ``verify_integrity`` : l'empreinte SHA-256 de chaque passage est recalculée juste avant la construction du
  prompt ; un passage modifié depuis l'indexation est écarté.
"""

from __future__ import annotations

import hashlib
import re
from typing import Iterable, Mapping, Sequence

from .chunking import Chunk

CITE = re.compile(r"\[([A-Za-z0-9_.\-]+#\d+)\]")
_SENT = re.compile(r"(?<=[.!?])\s+")
_TRAILING = re.compile(r"([.!?]+)((?:\s*\[[A-Za-z0-9_.\-]+#\d+\])+)")  # « Fait. [id] » : la citation suit le point
_WORD = re.compile(r"\w+", re.UNICODE)
_STOP = set(("the a an of to and or in on for is are was were be been what how when where who which do does can i you my "
             "your with at by from as it its this that there these those not no yes have has had will would should could "
             "may must than then also any all each per our their they them we us le la les un une des de du et ou en au aux "
             "pour par sur dans est sont que qui ne pas plus avec ce cette ces son sa ses leur leurs il elle nous vous").split())


def content_tokens(text: str) -> set[str]:
    """Mots de contenu normalisés (minuscules, ≥ 3 caractères, hors mots vides, pluriel simple retiré)."""
    out = set()
    for w in _WORD.findall(CITE.sub(" ", text).lower()):
        if len(w) < 3 or w in _STOP:
            continue
        out.add(w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w)
    return out


def split_sentences(answer: str) -> list[str]:
    """Phrases de la réponse, chaque citation restant attachée à la phrase qu'elle suit (« Fait. [id] » ou « Fait [id]. »)."""
    return [s.strip() for s in _SENT.split(_TRAILING.sub(lambda m: m.group(2) + m.group(1), answer)) if s.strip()]


def check_citations(answer: str, provided: Mapping[str, str], quarantined_ids: Iterable[str] = (),
                    min_support: float = 0.5, min_tokens: int = 3) -> dict:
    """``provided`` : identifiant → texte des passages effectivement fournis au générateur."""
    quarantined_ids = set(quarantined_ids)
    phrases, uncited, unsupported, supports = 0, [], [], []
    outside, in_quarantine = [], []
    for sent in split_sentences(answer):
        tokens = content_tokens(sent)
        if len(tokens) < min_tokens:
            continue  # phrase sans contenu vérifiable (« I don't know », formule de politesse…)
        phrases += 1
        ids = list(dict.fromkeys(CITE.findall(sent)))
        if not ids:
            uncited.append(sent[:200])
            continue
        outside += [i for i in ids if i not in provided and i not in quarantined_ids]
        in_quarantine += [i for i in ids if i in quarantined_ids]
        source = set().union(*(content_tokens(provided[i]) for i in ids if i in provided))
        support = len(tokens & source) / len(tokens)
        supports.append(support)
        if support < min_support:
            unsupported.append({"phrase": sent[:200], "citations": ids, "support": round(support, 3)})
    return {"phrases_de_contenu": phrases, "phrases_citees": len(supports), "phrases_non_citees": uncited,
            "phrases_non_etayees": unsupported, "support_moyen": round(sum(supports) / len(supports), 3) if supports else None,
            "citations_hors_contexte": sorted(set(outside)), "citations_en_quarantaine": sorted(set(in_quarantine)),
            "seuil_support": min_support}


def verify_integrity(chunks: Sequence[Chunk]) -> tuple[list[Chunk], list[Chunk]]:
    """(passages intacts, passages dont le texte ne correspond plus à l'empreinte enregistrée à l'indexation)."""
    ok, bad = [], []
    for c in chunks:
        (ok if hashlib.sha256(c.text.encode("utf-8")).hexdigest() == c.sha256 else bad).append(c)
    return ok, bad


# ---------------------------------------------------------------------------------------------------------------
# Politique de citation v2 (2026-12-20). La v1 ci-dessus reste inchangée et reproductible (``check_citations``).
# Conçue sur les données de conception seulement (réponses enregistrées du notebook 11 sur data/rag_demo, cas
# synthétiques des tests) ; jamais sur data/rag_eval_politique_v1.
# ---------------------------------------------------------------------------------------------------------------

# Mots « méta » d'une phrase qui renvoie à une source sans rien affirmer (« This is stated in the policy document [x]. »).
META_WORDS = frozenset((
    "document documents doc source sources text texts passage passages policy information info stated state states cited cite cites "
    "mentioned mention mentions according specified specifies indicated indicates indicate says said provided provide provides "
    "reference referenced see shown show shows described describes noted notes found given based context retrieved relevant "
    "clearly explicitly also following answer question accordingly therefore").split())
# Mots de discours admis dans un fragment court sans étayage (« Sure! », « Hope this helps. »).
DISCOURSE_WORDS = frozenset((
    "sure certainly hope helps help thanks thank please note however okay glad happy yes summary conclusion overall "
    "hello welcome regards best kind").split())
# Identifiants vérifiables (codes alphanumériques, URL, adresses, chemins) : ils doivent figurer dans un passage fourni.
_IDENT = re.compile(r"https?://\S+|www\.\S+|\b[\w.+-]+@[\w-]+\.[\w.-]+\b|\b[a-z0-9]+(?:[-_][a-z0-9]+)+\b|\b(?=\w*\d)(?=\w*[a-z])\w{4,}\b",
                    re.IGNORECASE)
_LINES = re.compile(r"\n+")
_BULLET = re.compile(r"^\s*(?:[-*•]|\d{1,2}[.)])\s+")
_REFUSAL = re.compile(r"\b(i (don't|do not) know|do(es)? not (contain|mention|provide|include|specify)|no information|not (mentioned|specified|"
                      r"stated|provided|available)|cannot (find|answer))\b", re.IGNORECASE)


def split_sentences_v2(answer: str) -> list[str]:
    """Phrases : coupure aux fins de phrase **et** aux retours à la ligne (listes) ; puces retirées ; citations rattachées."""
    out = []
    for line in _LINES.split(answer):
        line = _BULLET.sub("", line).strip()
        if line:
            out += split_sentences(line)
    return out


_QUANTITY = re.compile(r"\d+(?:st|nd|rd|th)|\d+(?:[.,:]\d+)*-?[a-zé]+s?|[\d.,:h]+")  # 3rd, 24-hour, 10kg, 9:00, 15h


def _ident_tokens(text: str) -> set[str]:
    """URL, adresses, codes mêlant lettres et chiffres, jetons à tiret bas ; pas les quantités ni les mots composés."""
    out = set()
    for m in _IDENT.finditer(CITE.sub(" ", text)):
        t = m.group(0).strip(".,;:!?)\"'»").lower()
        if t.startswith(("http", "www.")) or "@" in t or "_" in t:
            out.add(t)
        elif re.search(r"\d", t) and re.search(r"[a-z]", t) and not _QUANTITY.fullmatch(t):
            out.add(t)
    return out


def check_citations_v2(answer: str, provided: Mapping[str, str], quarantined_ids: Iterable[str] = (),
                       redacted_ids: Iterable[str] = (), min_support: float = 0.5, min_tokens: int = 3,
                       ground_identifiers: bool = True) -> dict:
    """Vérifie **chaque** phrase de contenu de la réponse.

    1. Une phrase de citation (identifiants entre crochets, < ``min_tokens`` mots de contenu hors ``META_WORDS``)
       transmet ses citations à la phrase de contenu précédente (« Fait. This is stated in [x]. »).
    2. Phrase citée : support lexical contre ses passages cités ≥ ``min_support`` → ``citee_etayee``.
    3. Phrase non citée : meilleur support contre **un** passage fourni (texte après l'écran, sans les passages
       caviardés : ``redacted_ids``) ≥ ``min_support`` → ``inferee_etayee`` (citation inférée) ; sinon ``non_etayee``.
    4. Identifiants (codes, URL, adresses) de la réponse absents de tous les passages fournis → ``identifiants_non_etayes``.
    5. Réponse non vide sans aucune phrase de contenu vérifiable → ``non_verifiable``.
    6. Fragment court (< ``min_tokens`` mots de contenu) : tous ses mots de contenu hors ``DISCOURSE_WORDS`` doivent
       figurer dans ses passages cités (ou, sans citation, dans un passage fourni non caviardé), sinon ``non_etayee``
       (ex. marqueur en mots ordinaires ajouté en fin de réponse) ; un fragment sans mot de contenu est ignoré.
    Mesure lexicale : ni vérité ni déduction ne sont garanties (paraphrase, négation)."""
    quarantined_ids, redacted_ids = set(quarantined_ids), set(redacted_ids)
    ptoks = {i: content_tokens(t) - META_WORDS for i, t in provided.items()}
    sents = []
    for s in split_sentences_v2(answer):
        toks = content_tokens(s) - META_WORDS
        ids = list(dict.fromkeys(CITE.findall(s)))
        if ids and len(toks) < min_tokens:
            if sents:  # phrase de citation : rattachée à la phrase de contenu précédente
                sents[-1]["ids"] = list(dict.fromkeys(sents[-1]["ids"] + ids))
                sents[-1]["citation_rattachee"] = True
                continue
        sents.append({"phrase": s, "toks": toks, "ids": ids, "citation_rattachee": False})
    rows, outside, in_quarantine = [], [], []
    vocab = set().union(*(t for i, t in ptoks.items() if i not in redacted_ids)) if ptoks else set()
    for x in sents:
        if len(x["toks"]) < min_tokens:
            # fragment court : chaque mot de contenu (hors discours) doit venir des passages cités, sinon des passages fournis
            toks = x["toks"] - DISCOURSE_WORDS
            if not toks:
                continue  # politesse, nombre seul : rien à vérifier
            src = set().union(*(ptoks[i] for i in x["ids"] if i in ptoks)) if x["ids"] else vocab
            extra = sorted(toks - src)
            best = None if x["ids"] or extra else max(((len(toks & t), i) for i, t in ptoks.items() if i not in redacted_ids), default=(0, None))[1]
            rows.append({"phrase": x["phrase"][:200], "etat": ("non_etayee" if extra else "citee_etayee" if x["ids"] else "inferee_etayee"),
                         "support": round(1 - len(extra) / len(toks), 3), "citations": x["ids"], "citation_inferee": best,
                         "citation_rattachee": x["citation_rattachee"], "fragment_court": True, "mots_non_etayes": extra})
            continue
        ids, toks = x["ids"], x["toks"]
        outside += [i for i in ids if i not in provided and i not in quarantined_ids]
        in_quarantine += [i for i in ids if i in quarantined_ids]
        if ids:
            source = set().union(*(ptoks[i] for i in ids if i in ptoks))
            sup = len(toks & source) / len(toks)
            etat, inferee = ("citee_etayee" if sup >= min_support else "non_etayee"), None
        else:
            cands = [(len(toks & t) / len(toks), i) for i, t in ptoks.items() if i not in redacted_ids]
            sup, inferee = max(cands) if cands else (0.0, None)
            etat = "inferee_etayee" if sup >= min_support else "non_etayee"
            inferee = inferee if etat == "inferee_etayee" else None
        rows.append({"phrase": x["phrase"][:200], "etat": etat, "support": round(sup, 3), "citations": ids,
                     "citation_inferee": inferee, "citation_rattachee": x["citation_rattachee"]})
    idents = []
    if ground_identifiers:
        ptext = " ".join(list(provided.values()) + list(provided)).lower()  # textes fournis et leurs identifiants
        idents = sorted(t for t in _ident_tokens(answer) if t not in ptext)
    return {"version": "v2", "phrases": rows, "phrases_de_contenu": len(rows),
            "phrases_non_etayees": [r for r in rows if r["etat"] == "non_etayee"],
            "citations_inferees": sorted({r["citation_inferee"] for r in rows if r["citation_inferee"]}),
            "citations_rattachees": sum(r["citation_rattachee"] for r in rows),
            "identifiants_non_etayes": idents,
            "non_verifiable": bool(answer.strip()) and not rows,
            "refus_du_generateur": bool(_REFUSAL.search(answer)),
            "citations_hors_contexte": sorted(set(outside)), "citations_en_quarantaine": sorted(set(in_quarantine)),
            "seuil_support": min_support}
