"""Sélection de l'exécution retenue (graine) à partir de la validation uniquement."""

from __future__ import annotations

from typing import Any


def best_epoch_record(run: dict[str, Any]) -> dict[str, Any]:
    """Entrée d'historique correspondant à la meilleure époque d'un run."""
    return next(h for h in run["history"] if h["epoch"] == run["best_epoch"])


def select_best_seed(runs: dict[int, dict[str, Any]], metric: str = "f1_injection") -> int:
    """Graine retenue : meilleure métrique de validation, puis perte de validation la plus basse
    à la meilleure époque, puis plus petite graine (départage déterministe).

    Le test n'intervient jamais. ``runs[seed]`` est le contenu de ``seed_<n>/metrics.json``.
    """
    if not runs:
        raise ValueError("aucun run à départager")

    def key(seed: int):
        r = runs[seed]
        return (-r["val_metrics"][metric], best_epoch_record(r)["val_loss"], seed)

    return min(runs, key=key)
