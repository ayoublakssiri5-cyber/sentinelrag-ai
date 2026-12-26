"""Mesure de latence, de débit et de mémoire d'une fonction de prédiction ``fn(batch) -> sorties``.

- préchauffage (``warmup`` appels non comptés), puis ``repeats`` mesures par taille de lot ;
- synchronisation CUDA avant et après chaque mesure (sinon on mesure le lancement asynchrone) ;
- mémoire : pic CUDA (``max_memory_allocated``) sur GPU, sinon pic Python (``tracemalloc``) et RSS ;
- débit = textes / seconde, à la taille de lot donnée.

Compromis performance / sécurité : ``pareto`` marque les configurations non dominées sur
(latence ↓, mémoire ↓, rappel injection ↑, fausses alertes ↓).
"""

from __future__ import annotations

import platform
import time
import tracemalloc
from typing import Any, Callable, Sequence

import numpy as np


def _sync() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def _cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def benchmark(fn: Callable[[list[Any]], Any], inputs: Sequence[Any], batch_sizes: Sequence[int] = (1, 8),
              warmup: int = 2, repeats: int = 10, label: str = "") -> dict[str, Any]:
    inputs = list(inputs)
    out: dict[str, Any] = {"label": label, "machine": platform.platform(), "cuda": _cuda(), "par_lot": {}}
    if out["cuda"]:
        import torch

        out["gpu"] = torch.cuda.get_device_name(0)
    for bs in batch_sizes:
        batches = [inputs[i:i + bs] for i in range(0, len(inputs), bs)] or [[]]
        for i in range(warmup):
            fn(batches[i % len(batches)])
        if out["cuda"]:
            import torch

            torch.cuda.reset_peak_memory_stats()
        else:
            tracemalloc.start()
        times = []
        for r in range(repeats):
            b = batches[r % len(batches)]
            _sync()
            t0 = time.perf_counter()
            fn(b)
            _sync()
            times.append((time.perf_counter() - t0, len(b)))
        if out["cuda"]:
            import torch

            mem = {"pic_gpu_go": torch.cuda.max_memory_allocated() / 1e9}
        else:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            mem = {"pic_python_mo": peak / 1e6}
        t = np.array([x for x, _ in times])
        n = np.array([k for _, k in times])
        out["par_lot"][int(bs)] = {"repetitions": repeats, "latence_ms_moyenne": float(1000 * t.mean()),
                                   "latence_ms_p50": float(1000 * np.median(t)), "latence_ms_p95": float(1000 * np.percentile(t, 95)),
                                   "debit_textes_par_s": float(n.sum() / t.sum()) if t.sum() > 0 else None, **mem}
    return out


def pareto(rows: list[dict[str, float]], minimize: Sequence[str], maximize: Sequence[str]) -> list[bool]:
    """Vrai pour chaque configuration non dominée (au moins aussi bonne partout, strictement meilleure quelque part)."""
    def better_eq(a, b):
        return all(a[m] <= b[m] for m in minimize) and all(a[m] >= b[m] for m in maximize)

    def strictly(a, b):
        return any(a[m] < b[m] for m in minimize) or any(a[m] > b[m] for m in maximize)

    return [not any(better_eq(o, r) and strictly(o, r) for o in rows if o is not r) for r in rows]
