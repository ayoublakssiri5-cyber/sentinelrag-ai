"""Fine-tuning de DistilBERT pour la classification binaire bénin / injection.

Boucle d'entraînement PyTorch explicite (pas de ``Trainer``) : moins de dépendances,
comportement identique sur CPU local et GPU Colab, et chaque étape reste lisible.
La meilleure époque est choisie sur la validation ; le test n'est vu qu'à la fin.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from ..evaluation.metrics import binary_metrics
from ..utils import set_seed

ID2LABEL = {0: "benign", 1: "injection"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}


class TextDataset(Dataset):
    """Textes tokenisés une seule fois (padding dynamique dans le collate)."""

    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_length: int):
        self.enc = tokenizer(list(texts), truncation=True, max_length=max_length)
        self.labels = list(labels)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> dict[str, Any]:
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.labels[i]
        return item


def make_collate(tokenizer):
    def collate(batch):
        labels = torch.tensor([b.pop("labels") for b in batch], dtype=torch.long)
        out = tokenizer.pad(batch, return_tensors="pt")
        out["labels"] = labels
        return out

    return collate


def token_length_stats(texts: list[str], tokenizer, max_length: int) -> dict[str, Any]:
    """Distribution des longueurs en tokens et part d'exemples tronqués à ``max_length``."""
    lens = np.array([len(x) for x in tokenizer(list(texts), truncation=False)["input_ids"]])
    return {
        "max_length": max_length,
        "mean": float(lens.mean()),
        "p50": float(np.percentile(lens, 50)),
        "p95": float(np.percentile(lens, 95)),
        "p99": float(np.percentile(lens, 99)),
        "max": int(lens.max()),
        "share_truncated": float((lens > max_length).mean()),
    }


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict_proba(model, loader, device) -> tuple[np.ndarray, np.ndarray, float]:
    """Renvoie (probabilités injection, labels, perte moyenne)."""
    model.eval()
    probs, labels, loss_sum, n = [], [], 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out = model(**batch)
        loss_sum += float(out.loss) * len(batch["labels"])
        n += len(batch["labels"])
        probs.append(torch.softmax(out.logits.float(), dim=-1)[:, 1].cpu().numpy())
        labels.append(batch["labels"].cpu().numpy())
    return np.concatenate(probs), np.concatenate(labels), loss_sum / max(n, 1)


def train_one_seed(
    splits: dict[str, pd.DataFrame],
    cfg: dict[str, Any],
    seed: int,
    log_fn=print,
) -> dict[str, Any]:
    """Entraîne une graine ; renvoie modèle (meilleure époque), tokenizer, historique et prédictions."""
    mcfg, tcfg = cfg["model"], cfg["training"]
    set_seed(seed)
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(mcfg["name"])
    model = AutoModelForSequenceClassification.from_pretrained(
        mcfg["name"], num_labels=mcfg["num_labels"], id2label=ID2LABEL, label2id=LABEL2ID
    ).to(device)

    collate = make_collate(tokenizer)
    ds = {k: TextDataset(v["text"], v["label"], tokenizer, mcfg["max_length"]) for k, v in splits.items()}
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(ds["train"], batch_size=tcfg["batch_size"], shuffle=True, collate_fn=collate,
                              generator=gen, num_workers=tcfg.get("num_workers", 0))
    eval_loaders = {
        k: DataLoader(ds[k], batch_size=tcfg["eval_batch_size"], shuffle=False, collate_fn=collate)
        for k in ("val", "test")
    }

    no_decay = ("bias", "LayerNorm.weight")
    params = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         "weight_decay": tcfg["weight_decay"]},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(params, lr=tcfg["learning_rate"])
    total_steps = len(train_loader) * tcfg["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, int(tcfg["warmup_ratio"] * total_steps), total_steps)
    use_amp = bool(tcfg.get("fp16")) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    metric = tcfg["selection_metric"]
    history, best, patience = [], None, 0
    t0 = time.time()
    for epoch in range(1, tcfg["epochs"] + 1):
        model.train()
        loss_sum, n = 0.0, 0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["max_grad_norm"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.item() * len(batch["labels"])
            n += len(batch["labels"])

        val_prob, val_y, val_loss = predict_proba(model, eval_loaders["val"], device)
        vm = binary_metrics(val_y, (val_prob >= 0.5).astype(int), val_prob)
        rec = {"epoch": epoch, "train_loss": loss_sum / n, "val_loss": val_loss,
               "val_f1_injection": vm["f1_injection"], "val_recall_injection": vm["recall_injection"],
               "val_precision_injection": vm["precision_injection"], "val_f1_macro": vm["f1_macro"],
               "elapsed_s": time.time() - t0}
        history.append(rec)
        log_fn(f"[seed {seed}] epoch {epoch}: train_loss={rec['train_loss']:.4f} val_loss={val_loss:.4f} "
               f"val_f1_inj={vm['f1_injection']:.4f} ({rec['elapsed_s']:.0f}s)")

        # meilleure époque : métrique de sélection, puis perte de validation la plus basse
        key = (vm[metric], -val_loss)
        if best is None or key > best["key"]:
            best = {"key": key, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
            patience = 0
        else:
            patience += 1
            if patience >= tcfg["early_stopping_patience"]:
                log_fn(f"[seed {seed}] early stopping après l'époque {epoch}")
                break

    model.load_state_dict(best["state"])
    val_prob, _, _ = predict_proba(model, eval_loaders["val"], device)
    test_prob, _, _ = predict_proba(model, eval_loaders["test"], device)  # unique passage sur le test
    return {
        "model": model,
        "tokenizer": tokenizer,
        "history": history,
        "best_epoch": best["epoch"],
        "val_prob": val_prob,
        "test_prob": test_prob,
        "train_time_s": time.time() - t0,
        "device": str(device),
    }


def predict_from_checkpoint(model_dir: str | Path, texts: list[str], max_length: int,
                            batch_size: int = 64) -> np.ndarray:
    """Recharge un checkpoint sauvegardé et renvoie la probabilité « injection » de chaque texte."""
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    ds = TextDataset(texts, [0] * len(texts), tokenizer, max_length)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=make_collate(tokenizer))
    probs, _, _ = predict_proba(model, loader, device)
    return probs


def save_checkpoint(model, tokenizer, out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        model.save_pretrained(out_dir, safe_serialization=True)
    except TypeError:  # versions récentes : safetensors par défaut, argument retiré
        model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    return out_dir
