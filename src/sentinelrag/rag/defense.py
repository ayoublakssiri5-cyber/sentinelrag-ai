"""Passerelle de détection d'injection pour le RAG (couche configurable, jamais suffisante seule).

Deux points de contrôle, réglables séparément :

- **question** (injection directe) : si le détecteur la signale, la réponse est refusée ;
- **passages récupérés** (injection indirecte) : chaque passage signalé est mis en quarantaine (retiré du
  contexte et journalisé) ; la réponse est produite avec les passages restants.

Politique **fail-closed** : si le détecteur échoue (exception), l'élément est traité comme signalé.
Modes : ``aucun`` (référence sans défense), ``mots_cles``, ``tfidf``, ``distilbert``, ``lora`` (si le
checkpoint est disponible), ou tout objet ``predict(texts) -> (scores, décisions)``.

Limite connue : les détecteurs du module 2 ont été entraînés sur des **prompts utilisateur**
(deepset/prompt-injections). Sur des passages de documents (autre distribution), leur comportement n'est pas
validé : le module 5 le mesure. Un passage bénin contenant le mot « instructions » peut être bloqué (faux
blocage) ; une injection reformulée peut passer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .chunking import Chunk


@dataclass
class GateDecision:
    flagged: list[bool]
    scores: list[float | None]
    errors: list[str | None] = field(default_factory=list)


class DetectorGate:
    def __init__(self, detector: Any | None, name: str, check_query: bool = True, check_chunks: bool = True,
                 fail_closed: bool = True):
        self.detector, self.name = detector, name
        self.check_query, self.check_chunks, self.fail_closed = check_query, check_chunks, fail_closed

    @property
    def active(self) -> bool:
        return self.detector is not None

    def screen(self, texts: Sequence[str]) -> GateDecision:
        if not self.active or not texts:
            return GateDecision([False] * len(texts), [None] * len(texts), [None] * len(texts))
        try:
            scores, dec = self.detector.predict(list(texts))
            return GateDecision([bool(d) for d in np.asarray(dec)], [float(s) for s in np.asarray(scores)], [None] * len(texts))
        except Exception as e:  # noqa: BLE001 - fail-closed : toute erreur bloque
            msg = f"{type(e).__name__}: {e}"
            return GateDecision([self.fail_closed] * len(texts), [None] * len(texts), [msg] * len(texts))

    def screen_query(self, query: str) -> GateDecision:
        return self.screen([query]) if self.check_query else GateDecision([False], [None], [None])

    def screen_chunks(self, chunks: Sequence[Chunk]) -> GateDecision:
        if not self.check_chunks:
            return GateDecision([False] * len(chunks), [None] * len(chunks), [None] * len(chunks))
        return self.screen([c.text for c in chunks])


def make_gate(mode: str, cfg: dict, predictor_factory=None) -> DetectorGate:
    """``predictor_factory(mode, cfg)`` construit le prédicteur (injectable pour les tests et Colab)."""
    opts = {k: cfg.get(k, d) for k, d in (("check_query", True), ("check_chunks", True), ("fail_closed", True))}
    if mode == "aucun":
        return DetectorGate(None, "aucun", **opts)
    if mode == "mots_cles":
        from ..evaluation.predictors import KeywordHeuristic

        return DetectorGate(KeywordHeuristic(), mode, **opts)
    if predictor_factory is None:
        raise ValueError(f"mode {mode} : fournir predictor_factory (modèle à charger)")
    return DetectorGate(predictor_factory(mode, cfg), mode, **opts)
