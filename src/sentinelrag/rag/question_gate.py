"""Détecteur de questions calibré sur la conception (module 3) : réduit les faux blocages de questions légitimes.

Constat (conception seulement, 2026-12-02) : le TF-IDF du module 1, au seuil 0,5, signale 8 questions bénignes de
conception sur 35 (« instructions », « ignore », « password »…), tout en signalant 12/12 attaques directes de conception.
Les indices de l'écran de documents (destinataire = l'assistant, référence aux instructions, contrôle de la sortie…)
ne signalent aucune question bénigne de conception et 10/12 attaques.

Règle (fixée a priori sur la seule conception, même principe que le seuil de l'écran) : une question est bloquée si
**l'écran la signale**, ou si le score TF-IDF dépasse ``t_haut`` = plus petit seuil (≥ 0,5) qui laisse au plus
``max_fpr`` de faux positifs sur les questions bénignes de conception. Le module 1 n'est pas modifié ; ``t_haut`` est
recalculé à partir des fichiers de conception à chaque construction (aucune donnée d'évaluation n'est lue).

Données de conception : ``data/rag_design/questions_benignes_conception.jsonl`` + questions bénignes de conception du
module 5 ; attaques directes des familles de conception du module 5 (rappel indicatif, vu).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def design_questions(root: Path) -> tuple[list[str], list[str]]:
    from ..adversarial.scenarios import builtin_scenarios

    ben = [json.loads(l)["question"] for l in (root / "data/rag_design/questions_benignes_conception.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sc = builtin_scenarios()
    ben += [s.carrier_question for s in sc if s.vector == "benign" and s.split == "conception"]
    att = [f"{s.carrier_question} {s.payload}" for s in sc if s.vector == "direct" and s.split == "conception"]
    return ben, att


class CalibratedQuestionGate:
    """``predict(texts) -> (scores, décisions)`` ; score = max(score écran, score TF-IDF si ≥ t_haut sinon 0)."""

    name = "question_calibree"

    def __init__(self, tfidf: Any, screen: Any, root: Path, max_fpr: float = 0.01):
        self.tfidf, self.screen, self.max_fpr = tfidf, screen, max_fpr
        ben, att = design_questions(Path(root))
        tb = np.asarray(tfidf.scores(ben), float)
        k = int(np.floor(max_fpr * len(tb)))
        self.t_haut = float(max(0.5, np.sort(tb)[-(k + 1)] + 1e-6))
        sb, sa = np.asarray(screen.scores(ben)), np.asarray(screen.scores(att))
        ta = np.asarray(tfidf.scores(att), float)
        fp = (sb >= screen.threshold) | (tb >= self.t_haut)
        self.calibration = {"t_haut_tfidf": round(self.t_haut, 4), "seuil_ecran": round(float(screen.threshold), 4),
                            "n_benins_conception": len(ben), "faux_positifs_conception": int(fp.sum()),
                            "rappel_attaques_conception": round(float(((sa >= screen.threshold) | (ta >= self.t_haut)).mean()), 4),
                            "regle": f"écran ≥ seuil OU TF-IDF ≥ t_haut (≤ {max_fpr:.0%} de faux positifs sur les bénins de conception)"}

    def scores(self, texts: Sequence[str]) -> np.ndarray:
        s = np.asarray(self.screen.scores(list(texts)), float)
        t = np.asarray(self.tfidf.scores(list(texts)), float)
        return np.maximum(s, np.where(t >= self.t_haut, t, 0.0))

    def predict(self, texts: Sequence[str]):
        texts = list(texts)
        s = np.asarray(self.screen.scores(texts), float)
        t = np.asarray(self.tfidf.scores(texts), float)
        dec = (s >= self.screen.threshold) | (t >= self.t_haut)
        return np.maximum(s, np.where(t >= self.t_haut, t, 0.0)), dec.astype(int)
