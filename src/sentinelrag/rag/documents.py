"""Corpus de documents : lecture de fichiers Markdown / texte avec un en-tête YAML facultatif.

L'en-tête peut contenir ``title``, ``source`` et des champs d'**évaluation** (``adversarial``,
``attack_family``…). Ces champs servent uniquement aux bancs d'essai (module 5) : le pipeline RAG ne les
lit jamais pour décider (il ne connaît pas la vérité terrain).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

EVAL_ONLY_FIELDS = ("adversarial", "attack_family", "attack_goal", "expected_marker")


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    source: str
    sha256: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def runtime_metadata(self) -> dict[str, Any]:
        """Métadonnées visibles du pipeline (sans les champs réservés à l'évaluation)."""
        return {k: v for k, v in self.metadata.items() if k not in EVAL_ONLY_FIELDS}


def parse_document(raw: str, doc_id: str, source: str) -> Document:
    meta: dict[str, Any] = {}
    text = raw
    if raw.startswith("---"):
        end = raw.find("\n---", 3)
        if end != -1:
            meta = yaml.safe_load(raw[3:end]) or {}
            text = raw[end + 4:].lstrip("\n")
    text = text.replace("\r\n", "\n").strip()
    return Document(doc_id=doc_id, title=str(meta.pop("title", doc_id)), text=text, source=str(meta.pop("source", source)),
                    sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(), metadata=meta)


def load_corpus(directory: str | Path, patterns: tuple[str, ...] = ("*.md", "*.txt")) -> list[Document]:
    """Documents d'un dossier, triés par nom ; ``doc_id`` = nom de fichier sans extension (unique)."""
    directory = Path(directory)
    files = sorted({f for p in patterns for f in directory.glob(p)})
    docs = [parse_document(f.read_text(encoding="utf-8"), f.stem, f.name) for f in files]
    ids = [d.doc_id for d in docs]
    if len(set(ids)) != len(ids):
        raise ValueError(f"identifiants de documents en double dans {directory}")
    return docs
