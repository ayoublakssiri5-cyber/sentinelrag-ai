"""Chemins du projet, détection de l'environnement (Colab / local) et configurations.

Convention :
- dans Colab, le projet est copié dans ``/content/drive/MyDrive/SentinelRAG-AI`` et
  toutes les sorties (splits, métriques, figures, checkpoints) vont dans
  ``<projet>/outputs`` sur Google Drive, donc elles survivent à la fin de session ;
- en local, les sorties vont dans ``<racine du dépôt>/outputs``.

La variable d'environnement ``SENTINELRAG_OUTPUT_DIR`` permet de forcer un autre dossier.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

COLAB_DRIVE_PROJECT = Path("/content/drive/MyDrive/SentinelRAG-AI")


def in_colab() -> bool:
    """Vrai si le code tourne dans Google Colab."""
    try:
        import google.colab  # noqa: F401
    except ImportError:
        return False
    return True


def project_root() -> Path:
    """Racine du dépôt (dossier contenant ``src/``)."""
    env = os.environ.get("SENTINELRAG_ROOT")
    if env:
        return Path(env).resolve()
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Paths:
    """Arborescence des sorties du module 1."""

    root: Path
    outputs: Path

    @property
    def module1(self) -> Path:
        return self.outputs / "module1"

    @property
    def splits(self) -> Path:
        return self.module1 / "data"

    @property
    def eda(self) -> Path:
        return self.module1 / "eda"

    @property
    def baseline(self) -> Path:
        return self.module1 / "baseline_tfidf_logreg"

    @property
    def distilbert(self) -> Path:
        return self.module1 / "distilbert"

    @property
    def comparison(self) -> Path:
        return self.module1 / "comparison"

    def ensure(self) -> "Paths":
        for p in (self.splits, self.eda, self.baseline, self.distilbert, self.comparison):
            p.mkdir(parents=True, exist_ok=True)
        return self


def get_paths() -> Paths:
    root = project_root()
    env = os.environ.get("SENTINELRAG_OUTPUT_DIR")
    outputs = Path(env).resolve() if env else root / "outputs"
    return Paths(root=root, outputs=outputs).ensure()


def load_config(name: str) -> dict[str, Any]:
    """Charge ``configs/<name>.yaml``."""
    path = project_root() / "configs" / f"{name}.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
