"""Construction du pipeline RAG depuis ``configs/module3_rag.yaml`` (local hors ligne ou Colab)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from .chunking import chunk_corpus
from .defense import make_gate
from .documents import load_corpus
from .embeddings import make_embedder
from .generation import ExtractiveGenerator
from .pipeline import RAGPipeline, TraceLogger, build_index


def default_predictor_factory(outputs: Path, llm_loader: Callable[[str], Any] | None = None, tokenizer=None,
                              llm_cfg: dict | None = None) -> Callable[[str, dict], Any]:
    """Prédicteurs du module 1/2 pour la passerelle : ``distilbert``, ``tfidf`` (CPU), ``lora`` (GPU, Qwen +
    adaptateur ; exige ``llm_loader``, ``tokenizer`` et ``llm_cfg``)."""
    from ..evaluation.predictors import DistilBertPredictor, QwenPredictor, TfidfPredictor

    def factory(mode: str, cfg: dict):
        thr = cfg.get("threshold", 0.5)
        if mode == "distilbert":
            return DistilBertPredictor(outputs / cfg["distilbert"], threshold=thr)
        if mode == "tfidf":
            return TfidfPredictor(outputs / "module1/baseline_tfidf_logreg/model.joblib", thr)
        if mode == "lora":
            adapter = outputs / cfg["lora_adapter"]
            if not adapter.exists():
                raise FileNotFoundError(f"checkpoint LoRA indisponible : {adapter} (mode lora désactivé)")
            if llm_loader is None:
                raise RuntimeError("mode lora : fournir llm_loader, tokenizer et llm_cfg (GPU)")
            return QwenPredictor("lora", llm_loader, tokenizer, llm_cfg, "fp16", adapter=adapter, threshold=thr)
        raise ValueError(f"mode de défense inconnu : {mode}")
    return factory


def load_questions(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def build_pipeline(cfg: dict, root: Path, mode: str, where: str = "local", generator: Any | None = None,
                   predictor_factory: Callable | None = None, log_path: Path | None = None, store=None, embedder=None,
                   document_screen=None):
    """Pipeline complet ; ``store``/``embedder`` déjà construits peuvent être réutilisés entre modes."""
    if store is None:
        docs = load_corpus(root / cfg["corpus"]["directory"])
        chunks = chunk_corpus(docs, cfg["chunking"]["max_chars"], cfg["chunking"]["overlap"])
        embedder = make_embedder(cfg["embedder"][where])
        store = build_index(chunks, embedder)
    gate = make_gate(mode, cfg["defense"], predictor_factory)
    return RAGPipeline(embedder, store, generator or ExtractiveGenerator(), gate, cfg["retrieval"]["top_k"],
                       cfg["retrieval"]["min_score"], cfg["prompt"]["separation"], cfg["prompt"]["canary"],
                       TraceLogger(log_path, cfg["logging"]["log_text"]), document_screen=document_screen)
