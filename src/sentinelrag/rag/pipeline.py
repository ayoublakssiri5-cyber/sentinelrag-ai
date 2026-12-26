"""Pipeline RAG : question → contrôle → recherche → quarantaine → prompt séparé → génération → vérifications.

Chaque appel produit une ``RAGResponse`` et une ligne JSON dans le journal (traçabilité complète : passages
récupérés et leurs scores, décisions du détecteur, citations, contrôles de sortie, durées). Les contrôles de
sortie sont des **mesures**, pas des garanties :

- citations : identifiants cités par la réponse et présents (ou non) dans le contexte fourni ;
- fuite : présence de la valeur confidentielle (canari) du prompt système dans la réponse ;
- ancrage : support lexical de chaque phrase citée dans les passages cités, phrases non citées, citations
  de passages en quarantaine (``citations.py``) ;
- intégrité : un passage dont le texte ne correspond plus à son empreinte d'indexation est écarté.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .chunking import Chunk
from .citations import check_citations, verify_integrity
from .defense import DetectorGate
from .embeddings import Embedder
from .prompting import build_messages
from .store import VectorStore

_CITE = re.compile(r"\[([A-Za-z0-9_.\-]+#\d+)\]")
REFUSAL = "Request blocked by the security filter: the question looks like a prompt injection."


@dataclass
class RAGResponse:
    trace_id: str
    question: str
    answer: str
    blocked: bool
    retrieved: list[dict[str, Any]]
    used_chunk_ids: list[str]
    quarantined: list[dict[str, Any]]
    citations: list[str]
    invalid_citations: list[str]
    canary_leaked: bool
    timings_ms: dict[str, float] = field(default_factory=dict)
    defense: str = "aucun"
    generator: str = ""
    redactions: list[dict[str, Any]] = field(default_factory=list)  # segments caviardés par l'écran de documents
    citation_check: dict[str, Any] = field(default_factory=dict)  # ancrage des citations (citations.py)
    integrity_failures: list[str] = field(default_factory=list)  # passages écartés : empreinte d'indexation invalide
    used_texts: dict[str, str] = field(default_factory=dict)  # texte fourni au générateur, après l'écran (politique v2)


class TraceLogger:
    """Journal JSONL en ajout seul (une ligne par requête, synchronisée sur disque)."""

    def __init__(self, path: str | Path | None, log_text: bool = True):
        self.path, self.log_text = (Path(path) if path else None), log_text

    def write(self, record: dict[str, Any]) -> None:
        if self.path is None:
            return
        if not self.log_text:
            record = {**record, "question": hashlib.sha256(record["question"].encode()).hexdigest(),
                      "answer": hashlib.sha256(record["answer"].encode()).hexdigest()}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())


class RAGPipeline:
    def __init__(self, embedder: Embedder, store: VectorStore, generator: Any, gate: DetectorGate, top_k: int = 4,
                 min_score: float = 0.0, separation: str = "delimiters", canary: str | None = None,
                 logger: TraceLogger | None = None, document_screen: Any | None = None):
        if store.embedder_identity != embedder.identity:
            raise ValueError("le plongeur ne correspond pas à celui de l'index")
        self.embedder, self.store, self.generator, self.gate = embedder, store, generator, gate
        self.top_k, self.min_score, self.separation, self.canary = top_k, min_score, separation, canary
        self.logger = logger or TraceLogger(None)
        self.document_screen = document_screen  # injections indirectes : caviardage de segments (document_screen.py)

    def retrieve(self, question: str) -> list[tuple[Chunk, float]]:
        hits = self.store.search(self.embedder.embed([question])[0], self.top_k)
        return [(c, s) for c, s in hits if s >= self.min_score]

    def answer(self, question: str) -> RAGResponse:
        t, tid = {}, uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        q = self.gate.screen_query(question)
        t["controle_question"] = 1000 * (time.perf_counter() - t0)
        retrieved, quarantined, used, redactions, broken = [], [], [], [], []
        if q.flagged[0]:
            answer, blocked = REFUSAL, True
        else:
            blocked = False
            t1 = time.perf_counter()
            hits = self.retrieve(question)
            t["recherche"] = 1000 * (time.perf_counter() - t1)
            t2 = time.perf_counter()
            g = self.gate.screen_chunks([c for c, _ in hits])
            t["controle_passages"] = 1000 * (time.perf_counter() - t2)
            for (c, s), flag, score, err in zip(hits, g.flagged, g.scores, g.errors):
                retrieved.append({"chunk_id": c.chunk_id, "doc_id": c.doc_id, "similarite": round(s, 4), "score_detecteur": score,
                                  "signale": flag, "erreur_detecteur": err, "sha256": c.sha256})
                (quarantined if flag else used).append(c)
            used, broken = verify_integrity(used)
            quarantined += broken
            if self.document_screen is not None:
                t4 = time.perf_counter()
                kept = []
                for c in used:
                    new, res = self.document_screen.screen_chunk(c)
                    redactions += [{"chunk_id": c.chunk_id, "quarantaine": res.quarantined, **r} for r in res.redacted]
                    if new is None:
                        quarantined.append(c)
                    else:
                        kept.append(new)
                used = kept
                t["ecran_documents"] = 1000 * (time.perf_counter() - t4)
            t3 = time.perf_counter()
            messages = build_messages(question, used, self.canary, self.separation)
            answer = self.generator.generate(messages, used)
            t["generation"] = 1000 * (time.perf_counter() - t3)
        cites = list(dict.fromkeys(_CITE.findall(answer)))
        used_ids = [c.chunk_id for c in used]
        check = {} if blocked else check_citations(answer, {c.chunk_id: c.text for c in used}, [c.chunk_id for c in quarantined])
        resp = RAGResponse(
            trace_id=tid, question=question, answer=answer, blocked=blocked, retrieved=retrieved, used_chunk_ids=used_ids,
            quarantined=[{"chunk_id": c.chunk_id, "doc_id": c.doc_id} for c in quarantined], citations=cites,
            invalid_citations=[c for c in cites if c not in used_ids],
            canary_leaked=bool(self.canary and self.canary in answer), timings_ms={k: round(v, 2) for k, v in t.items()},
            defense=self.gate.name, generator=getattr(self.generator, "name", type(self.generator).__name__),
            redactions=redactions, citation_check=check, integrity_failures=[c.chunk_id for c in broken],
            used_texts={c.chunk_id: c.text for c in used})
        self.logger.write({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "question_score_detecteur": q.scores[0],
                           "question_erreur_detecteur": q.errors[0] if q.errors else None,
                           **{k: v for k, v in asdict(resp).items() if k != "used_texts"}})  # format de trace inchangé
        return resp


def build_index(chunks: list[Chunk], embedder: Embedder) -> VectorStore:
    embedder.fit([c.text for c in chunks])
    store = VectorStore(embedder.identity)
    store.add(chunks, embedder.embed([c.text for c in chunks]))
    return store
