"""Garde-fous d'intégrité : aucun écrivain du projet (journaux, exports, archives) ne doit écrire dans un jeu figé ou
protégé. Liste fixée a priori ; un chemin est refusé s'il est à l'intérieur de l'un d'eux (après résolution).

Jeux figés : ``data/rag_eval_v2``, ``data/rag_eval_v3``, ``data/rag_eval_politique_v1`` (mesure unique) ; protégés :
splits et jeux finaux du module 1 et ``external_eval_v1`` (``outputs/module1/data``, ``outputs/module2/external_eval``).
"""

from __future__ import annotations

from pathlib import Path

FROZEN_RELATIVE = ("data/rag_eval_v2", "data/rag_eval_v3", "data/rag_eval_politique_v1",
                   "outputs/module1/data", "outputs/module2/external_eval")


class FrozenPathError(PermissionError):
    """Écriture refusée : le chemin appartient à un jeu figé ou protégé."""


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def is_frozen(path: str | Path, root: str | Path | None = None) -> bool:
    p = Path(path).resolve()
    base = Path(root).resolve() if root else project_root()
    return any(p == (base / r).resolve() or (base / r).resolve() in p.parents for r in FROZEN_RELATIVE)


def assert_writable(path: str | Path, root: str | Path | None = None) -> Path:
    """Lève ``FrozenPathError`` si ``path`` est dans un jeu figé ou protégé ; renvoie le chemin sinon."""
    if is_frozen(path, root):
        raise FrozenPathError(f"écriture refusée dans un jeu figé ou protégé : {path}")
    return Path(path)
