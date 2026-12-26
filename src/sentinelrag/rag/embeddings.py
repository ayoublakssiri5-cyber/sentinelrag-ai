"""Plongements (embeddings) de textes, normalisés L2 : la similarité cosinus est un produit scalaire.

- ``HashingEmbedder`` : n-grammes de caractères hachés ; déterministe, sans apprentissage ni
  téléchargement. Sert aux tests et au mode hors ligne ;
- ``TfidfEmbedder`` : TF-IDF mots + caractères ajusté sur le corpus ; hors ligne, meilleur que le hachage
  pour un petit corpus ;
- ``TransformerEmbedder`` : modèle de phrases gratuit (par défaut ``sentence-transformers/all-MiniLM-L6-v2``,
  Apache-2.0, ≈ 90 Mo) avec mise en commun moyenne, via ``transformers`` seulement (pas de dépendance
  supplémentaire). Prévu pour Colab ; utilisable en local si le modèle est déjà en cache.

Chaque plongeur a un ``identity`` (nom + paramètres) enregistré dans l'index : un index construit avec un
plongeur ne peut pas être interrogé avec un autre.
"""

from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np


def _normalize(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(n == 0, 1, n)


class Embedder:
    identity: dict

    def embed(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def fit(self, texts: Sequence[str]) -> "Embedder":
        return self


class HashingEmbedder(Embedder):
    def __init__(self, dim: int = 1024, ngram: tuple[int, int] = (3, 5)):
        self.dim, self.ngram = dim, ngram
        self.identity = {"name": "hashing", "dim": dim, "ngram": list(ngram)}

    def embed(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            t = f" {t.lower()} "
            for n in range(self.ngram[0], self.ngram[1] + 1):
                for j in range(len(t) - n + 1):
                    h = int.from_bytes(hashlib.blake2b(t[j:j + n].encode(), digest_size=8).digest(), "little")
                    out[i, h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return _normalize(out)


class TfidfEmbedder(Embedder):
    """TF-IDF ajusté sur les passages du corpus (``fit``), puis appliqué aux questions."""

    def __init__(self, max_features: int = 20000):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import FeatureUnion

        self.vec = FeatureUnion([("mots", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=max_features)),
                                 ("car", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                                                         max_features=max_features))])
        self.identity = {"name": "tfidf", "max_features": max_features, "fitted_on": None}
        self._fitted = False

    def fit(self, texts):
        self.vec.fit(list(texts))
        self._fitted = True
        self.identity = {**self.identity, "fitted_on": hashlib.sha256("\x1e".join(texts).encode()).hexdigest()[:16]}
        return self

    def embed(self, texts):
        if not self._fitted:
            raise RuntimeError("TfidfEmbedder : appeler fit(passages) avant embed")
        return _normalize(self.vec.transform(list(texts)).toarray().astype(np.float32))


class TransformerEmbedder(Embedder):
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", revision: str | None = None,
                 max_length: int = 256, batch_size: int = 32, device: str | None = None, query_prefix: str = "",
                 passage_prefix: str = ""):
        self.model_name, self.revision, self.max_length, self.batch_size = model_name, revision, max_length, batch_size
        self.device, self.query_prefix, self.passage_prefix = device, query_prefix, passage_prefix
        self.identity = {"name": "transformer", "model": model_name, "revision": revision, "max_length": max_length,
                         "pooling": "mean"}
        self._tok = self._model = None

    def _load(self):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(self.model_name, revision=self.revision)
        self._model = AutoModel.from_pretrained(self.model_name, revision=self.revision).eval()
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model.to(self.device)

    def embed(self, texts):
        import torch

        if self._model is None:
            self._load()
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                enc = self._tok(list(texts[i:i + self.batch_size]), padding=True, truncation=True, max_length=self.max_length,
                                return_tensors="pt").to(self.device)
                h = self._model(**enc).last_hidden_state
                m = enc["attention_mask"].unsqueeze(-1).float()
                out.append(((h * m).sum(1) / m.sum(1).clamp(min=1)).float().cpu().numpy())
        return _normalize(np.concatenate(out) if out else np.zeros((0, 1), np.float32))


def make_embedder(cfg: dict) -> Embedder:
    kind = cfg.get("kind", "tfidf")
    if kind == "hashing":
        return HashingEmbedder(cfg.get("dim", 1024))
    if kind == "tfidf":
        return TfidfEmbedder(cfg.get("max_features", 20000))
    if kind == "transformer":
        return TransformerEmbedder(cfg["model"], cfg.get("revision"), cfg.get("max_length", 256))
    raise ValueError(f"plongeur inconnu : {kind}")
