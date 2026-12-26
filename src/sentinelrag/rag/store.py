"""Index vectoriel local : matrice NumPy normalisée + métadonnées des passages.

Recherche exacte par produit scalaire (corpus de démonstration : quelques centaines de passages ; une
bibliothèque ANN n'apporterait rien). Sauvegarde **atomique** : écrite dans ``<dir>.tmp`` puis renommée ;
un index existant n'est jamais remplacé (``FileExistsError``). Au chargement, les empreintes des passages
et l'identité du plongeur sont vérifiées.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .chunking import Chunk


class IndexMismatch(RuntimeError):
    pass


class VectorStore:
    def __init__(self, embedder_identity: dict):
        self.embedder_identity = embedder_identity
        self.chunks: list[Chunk] = []
        self.matrix = np.zeros((0, 0), dtype=np.float32)

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("autant de vecteurs que de passages")
        ids = {c.chunk_id for c in self.chunks}
        dup = [c.chunk_id for c in chunks if c.chunk_id in ids]
        if dup:
            raise ValueError(f"passages déjà indexés : {dup[:3]}")
        self.chunks += chunks
        v = np.asarray(vectors, dtype=np.float32)
        self.matrix = v if self.matrix.size == 0 else np.vstack([self.matrix, v])

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        sims = self.matrix @ np.asarray(query_vec, dtype=np.float32).ravel()
        order = np.argsort(-sims, kind="stable")[:k]
        return [(self.chunks[i], float(sims[i])) for i in order]

    def manifest(self) -> dict:
        h = hashlib.sha256("".join(c.sha256 for c in self.chunks).encode()).hexdigest()
        return {"embedder": self.embedder_identity, "n_chunks": len(self.chunks), "dim": int(self.matrix.shape[1]) if self.chunks else 0,
                "chunks_sha256": h, "doc_ids": sorted({c.doc_id for c in self.chunks})}

    def save(self, directory: str | Path) -> Path:
        directory = Path(directory)
        if directory.exists():
            raise FileExistsError(f"{directory} existe déjà : un index n'est jamais remplacé")
        tmp = directory.with_name(directory.name + ".tmp")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        np.save(tmp / "vectors.npy", self.matrix)
        (tmp / "chunks.jsonl").write_text("\n".join(json.dumps(asdict(c), ensure_ascii=False) for c in self.chunks), encoding="utf-8")
        (tmp / "manifest.json").write_text(json.dumps(self.manifest(), indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, directory)
        return directory

    @classmethod
    def load(cls, directory: str | Path, embedder_identity: dict | None = None) -> "VectorStore":
        directory = Path(directory)
        man = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if embedder_identity is not None and embedder_identity != man["embedder"]:
            raise IndexMismatch(f"index construit avec {man['embedder']}, interrogé avec {embedder_identity}")
        store = cls(man["embedder"])
        lines = (directory / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        store.chunks = [Chunk(**json.loads(line)) for line in lines if line]
        store.matrix = np.load(directory / "vectors.npy")
        for c in store.chunks:
            if hashlib.sha256(c.text.encode("utf-8")).hexdigest() != c.sha256:
                raise IndexMismatch(f"passage {c.chunk_id} altéré")
        if store.manifest()["chunks_sha256"] != man["chunks_sha256"] or len(store.chunks) != len(store.matrix):
            raise IndexMismatch("index incohérent avec son manifeste")
        return store
