"""Utilitaires transverses : graines aléatoires, E/S JSON, description de l'environnement."""

from __future__ import annotations

import json
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def set_seed(seed: int) -> None:
    """Fixe les graines Python, NumPy et (si disponible) PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def save_json(obj: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(obj), f, indent=2, ensure_ascii=False)
    return path


def load_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def environment_info() -> dict[str, Any]:
    """Décrit la machine d'exécution, enregistrée avec chaque résultat."""
    from .config import in_colab

    info: dict[str, Any] = {
        "timestamp_utc": utc_now(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "runtime": "colab" if in_colab() else "local",
        "numpy": np.__version__,
    }
    for mod in ("sklearn", "pandas", "torch", "transformers", "datasets"):
        try:
            info[mod] = __import__(mod).__version__
        except ImportError:
            info[mod] = None
    try:
        import torch

        info["cuda_available"] = torch.cuda.is_available()
        info["device_name"] = (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor() or "cpu"
        )
    except ImportError:
        info["cuda_available"] = False
    return info
