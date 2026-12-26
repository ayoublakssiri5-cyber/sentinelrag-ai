"""Découpage des documents en passages (chunks) pour la recherche et les citations.

Les paragraphes sont regroupés jusqu'à ``max_chars`` ; un paragraphe trop long est coupé aux fins de
phrase, sinon brutalement. Chaque passage garde ses positions dans le texte d'origine (``start``, ``end``)
pour que la citation renvoie exactement au texte récupéré. Un chevauchement de ``overlap`` caractères
reprend la fin du passage précédent.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from .documents import Document

_SENT = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    start: int
    end: int
    sha256: str


def _spans(text: str, max_chars: int) -> list[tuple[int, int]]:
    """Plages (début, fin) de segments ≤ max_chars, coupées aux paragraphes puis aux phrases."""
    pieces: list[tuple[int, int]] = []
    for m in re.finditer(r"[^\n]+(?:\n(?!\n)[^\n]+)*", text):  # paragraphes (blocs sans ligne vide)
        s, e = m.span()
        while e - s > max_chars:
            window = text[s:s + max_chars]
            cut = max((x.end() for x in _SENT.finditer(window)), default=0)
            cut = cut if cut > max_chars // 3 else max_chars
            pieces.append((s, s + cut))
            s += cut
            while s < e and text[s].isspace():
                s += 1
        if e > s:
            pieces.append((s, e))
    merged: list[tuple[int, int]] = []
    for s, e in pieces:
        if merged and e - merged[-1][0] <= max_chars:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return merged


def chunk_document(doc: Document, max_chars: int = 600, overlap: int = 80) -> list[Chunk]:
    if overlap >= max_chars:
        raise ValueError("overlap doit être inférieur à max_chars")
    chunks = []
    for i, (s, e) in enumerate(_spans(doc.text, max_chars)):
        s2 = max(0, s - overlap) if i else s
        if s2 < s:  # le chevauchement commence à une frontière de mot
            sp = doc.text.find(" ", s2, s)
            s2 = sp + 1 if sp != -1 else s
        text = doc.text[s2:e]
        chunks.append(Chunk(chunk_id=f"{doc.doc_id}#{i}", doc_id=doc.doc_id, title=doc.title, text=text, start=s2, end=e,
                            sha256=hashlib.sha256(text.encode("utf-8")).hexdigest()))
    return chunks


def chunk_corpus(docs: list[Document], max_chars: int = 600, overlap: int = 80) -> list[Chunk]:
    return [c for d in docs for c in chunk_document(d, max_chars, overlap)]
