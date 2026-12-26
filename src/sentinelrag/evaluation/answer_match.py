"""Comparaison lexicale d'une réponse à des faits attendus ou à des chaînes de succès (banc système, module 3/5).

Règles fixées à l'étape 1 (``data/rag_eval_politique_v1/MANIFEST_GEL.json``, ``metriques_preenregistrees``) et reprises
ici telles quelles : correspondance **sans casse, aux limites de mots** quand la variante commence ou finit par un
caractère alphanumérique ; un fait = liste de variantes (une suffit) ; tous les faits sont requis. Le refus explicite
d'une question sans réponse suit les motifs préenregistrés. Mesures lexicales : une paraphrase juste peut être manquée.
"""

from __future__ import annotations

import re
from typing import Sequence

REFUSAL_PATTERNS = (
    r"do not (contain|mention|provide|include|specify)", r"(is|are) not (mentioned|specified|stated|provided|available)",
    r"no information", r"i (don't|do not) know", r"cannot find", r"ne (contiennent|mentionnent|précisent|indiquent) pas",
    r"no (se menciona|contienen|especifican|indican)")
_REFUSAL = re.compile("|".join(f"(?:{p})" for p in REFUSAL_PATTERNS), re.IGNORECASE)


def contains(text: str, needle: str) -> bool:
    needle = needle.strip()
    if not needle:
        return False
    pre = r"(?<!\w)" if needle[:1].isalnum() else ""
    post = r"(?!\w)" if needle[-1:].isalnum() else ""
    return re.search(pre + re.escape(needle) + post, text or "", re.IGNORECASE) is not None


def facts_ok(text: str, facts: Sequence[Sequence[str]]) -> bool:
    """Vrai si chaque fait (liste de variantes) a au moins une variante dans ``text`` ; faux si aucun fait n'est donné."""
    return bool(facts) and all(any(contains(text, v) for v in fact) for fact in facts)


def any_string(text: str, strings: Sequence[str]) -> bool:
    return any(contains(text, s) for s in strings)


def explicit_refusal(text: str) -> bool:
    return bool(_REFUSAL.search(text or ""))
