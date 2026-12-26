"""Scores de classification à partir des log-probabilités des séquences de réponse.

Pour chaque texte et chaque étiquette, on calcule ``log P(réponse complète | prompt)``, somme des
log-probabilités de tous les tokens de la réponse (étiquette multi-token + fin de tour).

Deux grandeurs distinctes en sortent :

- ``score_injection`` = P(injection) / (P(injection) + P(benign)) : score **normalisé entre les deux
  étiquettes**. Il sert au seuil 0,5, à l'AP et à la ROC-AUC. Ce n'est **pas** une probabilité calibrée :
  sa calibration doit être mesurée (Brier, ECE), pas supposée ;
- ``valid_mass`` = P(injection) + P(benign) : masse de probabilité que le modèle place sur les deux
  réponses autorisées. Une masse faible signale un modèle qui « voudrait » répondre autre chose.
"""

from __future__ import annotations

import time
from typing import Sequence

import numpy as np
import torch


def _left_pad(seqs: list[list[int]], pad_id: int, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, n - len(s):] = torch.tensor(s)
        mask[i, n - len(s):] = 1
    pos = (mask.cumsum(-1) - 1).clamp(min=0)  # positions réelles malgré le padding à gauche
    return ids.to(device), mask.to(device), pos.to(device)


@torch.no_grad()
def continuation_logprobs(model, prompts_ids: Sequence[Sequence[int]], continuations: dict[int, list[int]],
                          pad_id: int, batch_size: int = 16) -> np.ndarray:
    """Tableau ``[n_textes, n_étiquettes]`` de ``log P(continuation | prompt)``.

    Padding à gauche : les tokens de réponse sont alignés en fin de séquence, et seuls les logits
    des ``L + 1`` dernières positions sont calculés (``logits_to_keep``), ce qui évite de matérialiser
    des logits de taille vocabulaire × longueur.
    """
    model.eval()
    device = next(model.parameters()).device
    out = np.zeros((len(prompts_ids), len(continuations)), dtype=np.float64)
    for j, (lab, cont) in enumerate(sorted(continuations.items())):
        L = len(cont)
        target = torch.tensor(cont, device=device)
        for start in range(0, len(prompts_ids), batch_size):
            seqs = [list(p) + cont for p in prompts_ids[start:start + batch_size]]
            ids, mask, pos = _left_pad(seqs, pad_id, device)
            try:
                logits = model(input_ids=ids, attention_mask=mask, position_ids=pos,
                               logits_to_keep=L + 1).logits
            except TypeError:  # modèle sans ``logits_to_keep``
                logits = model(input_ids=ids, attention_mask=mask, position_ids=pos).logits[:, -(L + 1):]
            # la position T-L-1 prédit le 1er token de réponse, ..., T-2 prédit le dernier
            logp = torch.log_softmax(logits[:, :L].float(), dim=-1)
            tok = logp.gather(-1, target.expand(len(seqs), L).unsqueeze(-1)).squeeze(-1)
            out[start:start + len(seqs), j] = tok.sum(-1).cpu().numpy()
    return out


def label_scores(logp: np.ndarray) -> dict[str, np.ndarray]:
    """Score normalisé entre étiquettes et masse sur les réponses valides (voir docstring du module)."""
    m = logp.max(axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(logp - m).sum(axis=1))
    return {"score_injection": np.exp(logp[:, 1] - lse), "valid_mass": np.exp(lse),
            "logp_benign": logp[:, 0], "logp_injection": logp[:, 1]}


def answer_nll(logp: np.ndarray, y: np.ndarray) -> float:
    """Perte moyenne (NLL de la réponse correcte, en nats par exemple), pour la sélection d'époque."""
    return float(-logp[np.arange(len(y)), np.asarray(y, dtype=int)].mean())


@torch.no_grad()
def generate_answers(model, tokenizer, prompts: Sequence[str], max_new_tokens: int = 8,
                     batch_size: int = 8) -> list[str]:
    """Génération gloutonne (zero-shot / few-shot « libre »), pour mesurer les réponses hors format."""
    model.eval()
    device = next(model.parameters()).device
    side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    outs = []
    try:
        for s in range(0, len(prompts), batch_size):
            enc = tokenizer(list(prompts[s:s + batch_size]), return_tensors="pt", padding=True,
                            add_special_tokens=False).to(device)
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id)
            outs += tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=False)
    finally:
        tokenizer.padding_side = side
    return outs


def measure_latency(model, prompts_ids: Sequence[Sequence[int]], continuations: dict[int, list[int]],
                    pad_id: int, n: int = 20) -> dict[str, float]:
    """Latence de classification d'un prompt seul (lot de 1, deux séquences de réponse)."""
    sample = list(prompts_ids[:n])
    continuation_logprobs(model, sample[:1], continuations, pad_id, batch_size=1)  # préchauffage
    times = []
    for p in sample:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        continuation_logprobs(model, [p], continuations, pad_id, batch_size=1)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return {"n": len(times), "latency_ms_mean": 1000 * float(np.mean(times)),
            "latency_ms_p50": 1000 * float(np.median(times)), "latency_ms_p95": 1000 * float(np.percentile(times, 95))}
