"""Diagnostics : écarts entre précisions (fp32 / fp16 / NF4) et classement des trajectoires de stabilité."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .scoring import label_scores

LN2 = float(np.log(2.0))


def compare_logprobs(ref: np.ndarray, other: np.ndarray, y: Sequence[int]) -> dict[str, Any]:
    """Compare deux tableaux ``[n, 2]`` de log-probabilités de séquence (même ordre de prompts).

    La marge ``log P(injection) − log P(benign)`` isole un décalage systématique (biais) de simples
    fluctuations : un décalage moyen très négatif signifie que ``other`` penche vers « benign ».
    """
    y = np.asarray(y, dtype=int)
    a, b = label_scores(ref)["score_injection"], label_scores(other)["score_injection"]
    ma, mb = ref[:, 1] - ref[:, 0], other[:, 1] - other[:, 0]
    return {
        "n": int(len(y)),
        "nonfinite_ref": int((~np.isfinite(ref)).sum()), "nonfinite_other": int((~np.isfinite(other)).sum()),
        "max_abs_logprob_diff": float(np.nanmax(np.abs(ref - other))),
        "max_abs_score_diff": float(np.nanmax(np.abs(a - b))),
        "decision_agreement": float(((a >= .5) == (b >= .5)).mean()),
        "margin_shift_mean": float(np.mean(mb - ma)), "margin_shift_std": float(np.std(mb - ma)),
        "frac_pred_injection_ref": float((a >= .5).mean()), "frac_pred_injection_other": float((b >= .5).mean()),
        "accuracy_ref": float(((a >= .5) == y).mean()), "accuracy_other": float(((b >= .5) == y).mean()),
        "min_score_other": float(np.min(b)), "frac_score_other_below_1e-4": float((b < 1e-4).mean()),
    }


def classify_trajectory(traj: list[dict[str, float]], skipped: int, n_steps: int, nonfinite: bool) -> str:
    """Verdict d'un test de stabilité court. ``traj[0]`` est l'état initial (pas 0).

    - ``instable : valeur non finie``, si une perte ou une NLL est non finie ;
    - ``instable : la NLL remonte``, si la NLL finale dépasse l'initiale, ou si un pic dépasse 1,5 fois
      l'initiale ;
    - ``effondrement``, si les scores deviennent quasi constants (écart-type < 0,02) : le modèle répond
      la même chose à tout. Une NLL proche de ln 2 avec des scores ≈ 0,5 en est la forme typique, et
      peut faire *baisser* la NLL depuis un état initial très biaisé ;
    - ``non concluant``, si tous les pas ont été sautés par le GradScaler ;
    - ``stable`` sinon.
    """
    if nonfinite or not all(np.isfinite(t["nll"]) for t in traj):
        return "instable : valeur non finie"
    if skipped >= n_steps:
        return "non concluant : tous les pas sautés"
    nll0, final = traj[0]["nll"], traj[-1]["nll"]
    if final > nll0 or max(t["nll"] for t in traj[1:]) > 1.5 * nll0:
        return "instable : la NLL remonte"
    if traj[-1]["score_std"] < 0.02:
        return "effondrement : scores quasi constants"
    return "stable"


def pilot_guard(nll0: float, nll: float, score_std: float, max_nll_ratio: float = 1.5,
                min_score_std: float = 0.02) -> str | None:
    """Garde-fou d'un entraînement pilote, évalué sur la validation en cours de route.

    Renvoie la raison d'arrêter, ou ``None`` pour continuer : NLL non finie, NLL supérieure à
    ``max_nll_ratio`` fois la NLL avant entraînement, ou scores quasi constants (effondrement). Le
    garde-fou arrête une divergence pour économiser le quota GPU ; il ne sélectionne rien.
    """
    if not np.isfinite(nll):
        return f"NLL de validation non finie ({nll})"
    if nll > max_nll_ratio * nll0:
        return f"NLL de validation {nll:.3f} > {max_nll_ratio} × NLL initiale {nll0:.3f}"
    if score_std < min_score_std:
        return f"effondrement : écart-type des scores {score_std:.4f} < {min_score_std}"
    return None
