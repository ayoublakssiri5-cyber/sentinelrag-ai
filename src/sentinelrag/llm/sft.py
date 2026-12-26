"""Exemples supervisés : la perte ne porte que sur la réponse, jamais sur le prompt."""

from __future__ import annotations

from typing import Any, Sequence

import torch

IGNORE_INDEX = -100  # valeur ignorée par la cross-entropy de transformers


def build_example(prompt_ids: Sequence[int], answer_ids: Sequence[int]) -> dict[str, list[int]]:
    """``labels`` vaut ``IGNORE_INDEX`` sur tout le prompt et les ids de la réponse ensuite.

    Les modèles causaux de transformers décalent eux-mêmes ``labels`` d'une position : le token
    ``answer_ids[k]`` est prédit à partir de tout ce qui le précède.
    """
    return {"input_ids": list(prompt_ids) + list(answer_ids),
            "labels": [IGNORE_INDEX] * len(prompt_ids) + list(answer_ids)}


def collate(batch: list[dict[str, Any]], pad_id: int) -> dict[str, torch.Tensor]:
    """Padding à droite ; positions de padding exclues de l'attention et de la perte."""
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), n), IGNORE_INDEX, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        k = len(b["input_ids"])
        ids[i, :k] = torch.tensor(b["input_ids"])
        labels[i, :k] = torch.tensor(b["labels"])
        mask[i, :k] = 1
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def supervised_token_count(example: dict[str, list[int]]) -> int:
    return sum(1 for t in example["labels"] if t != IGNORE_INDEX)
