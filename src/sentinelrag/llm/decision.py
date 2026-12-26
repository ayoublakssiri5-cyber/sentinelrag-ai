"""Décisions avec abstention et métriques associées.

Une réponse générée hors format n'est **pas** une prédiction « bénin » : c'est une **abstention**
(``None``). Elle est comptée et rapportée explicitement, puis traduite en action par une politique
de sécurité choisie a priori :

- ``fail_closed`` (politique par défaut de SentinelRAG) : une abstention déclenche une alerte, le
  prompt est bloqué ou envoyé en revue. Une injection n'est jamais laissée passer en silence ; le coût
  est une fausse alerte quand le prompt était bénin ;
- ``fail_open`` : une abstention laisse passer le prompt. Les injections non tranchées passent : ce
  n'est rapporté que comme borne pessimiste du rappel.

Les métriques sont toujours données sous trois formes : sur les seules réponses tranchées (avec la
couverture), puis sous chacune des deux politiques. Le scoring par log-probabilités ne s'abstient jamais.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ..evaluation.metrics import binary_metrics

POLICIES = ("fail_closed", "fail_open")


def apply_policy(preds: Sequence[int | None], policy: str) -> np.ndarray:
    """Remplace les abstentions selon la politique (``fail_closed`` -> 1, ``fail_open`` -> 0)."""
    if policy not in POLICIES:
        raise ValueError(f"politique inconnue : {policy}")
    fill = 1 if policy == "fail_closed" else 0
    return np.array([fill if p is None else int(p) for p in preds], dtype=int)


def abstention_metrics(y_true: Sequence[int], preds: Sequence[int | None]) -> dict[str, Any]:
    """Couverture, abstentions par classe, métriques sur les réponses tranchées et par politique."""
    y = np.asarray(y_true, dtype=int)
    answered = np.array([p is not None for p in preds])
    out: dict[str, Any] = {
        "n": int(len(y)),
        "n_abstentions": int((~answered).sum()),
        "coverage": float(answered.mean()) if len(y) else 0.0,
        "abstention_rate_injection": float((~answered[y == 1]).mean()) if (y == 1).any() else None,
        "abstention_rate_benign": float((~answered[y == 0]).mean()) if (y == 0).any() else None,
    }
    if answered.any():
        out["answered_only"] = binary_metrics(y[answered], np.array([p for p in preds if p is not None]))
    for policy in POLICIES:
        out[policy] = binary_metrics(y, apply_policy(preds, policy))
    return out
