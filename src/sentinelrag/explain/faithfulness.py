"""Contrôle de fidélité d'une attribution (une explication non fidèle ne doit pas être interprétée).

- **Compréhensivité** (*comprehensiveness*) : baisse du score quand on retire les k unités les plus
  attribuées. Une attribution fidèle fait baisser le score **plus** que le retrait de k unités au hasard ;
- **Suffisance** (*sufficiency*) : baisse du score quand on ne garde **que** les k unités les plus attribuées
  (petite = suffisante).

Le test compare l'attribution à ``n_random`` tirages aléatoires et renvoie la part des tirages battus.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .attributions import Attribution


def _join(units, keep):
    return " ".join(u for u, k in zip(units, keep) if k)


def faithfulness(att: Attribution, score_fn: Callable[[list[str]], np.ndarray], k: int | None = None,
                 n_random: int = 20, seed: int = 0) -> dict:
    n = len(att.units)
    if n == 0:
        return {"k": 0, "comprehensivite": 0.0, "suffisance": 0.0, "part_aleatoires_battus": None}
    k = k or max(1, round(0.2 * n))
    order = np.argsort(-np.asarray(att.values), kind="stable")
    top = set(order[:k].tolist())
    rng = np.random.default_rng(seed)
    rand = [set(rng.choice(n, k, replace=False).tolist()) for _ in range(n_random)]
    texts = [att.text, _join(att.units, [i not in top for i in range(n)]), _join(att.units, [i in top for i in range(n)])]
    texts += [_join(att.units, [i not in r for i in range(n)]) for r in rand]
    s = np.asarray(score_fn(texts), dtype=float)
    comp, suff = s[0] - s[1], s[0] - s[2]
    rand_comp = s[0] - s[3:]
    return {"k": int(k), "score_complet": float(s[0]), "comprehensivite": float(comp), "suffisance": float(suff),
            "comprehensivite_aleatoire_moyenne": float(rand_comp.mean()),
            "part_aleatoires_battus": float((comp > rand_comp).mean()),
            "part_aleatoires_egales_ou_battus": float((comp >= rand_comp).mean())}
