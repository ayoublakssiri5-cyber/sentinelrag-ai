"""Entraînement des adaptateurs LoRA / QLoRA, avec sauvegarde et reprise par époque.

Boucle PyTorch explicite, dans le style du module 1. À la fin de chaque époque :

- l'adaptateur est enregistré dans ``<out_dir>/epoch_<k>/`` ;
- l'état complet (optimiseur, scheduler, GradScaler, graines, historique) est écrit dans
  ``<out_dir>/last/``, de façon atomique.

Après une interruption (déconnexion Colab), relancer la même cellule reprend à l'époque suivante.
Une époque interrompue en cours de route est refaite entièrement. ``max_steps`` limite le nombre de
pas d'optimisation : il sert au smoke test, pas à une expérience.

``on_step(rec)`` est appelé après chaque pas d'optimisation, avec la perte, la norme du gradient avant
écrêtage, l'échelle du GradScaler, le pas sauté ou non, le learning rate et la mémoire GPU. Il peut
évaluer le modèle (il est remis en mode entraînement ensuite) ou lever une exception pour arrêter
l'entraînement : l'époque en cours n'est alors pas sauvegardée, les époques terminées le restent.
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..utils import set_seed
from .sft import collate


RESULT_KEYS = ("history", "global_step", "skipped_steps", "train_time_s", "finished")


def _rng_state() -> dict[str, Any]:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _set_rng_state(s: dict[str, Any]) -> None:
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if s["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def recover_checkpoint(out_dir) -> dict[str, Any] | None:
    """Rétablit ``last/`` si une coupure a eu lieu pendant son remplacement ; renvoie ``progress.json``.

    ``_save_state`` renomme ``last/`` en ``last.old/`` avant d'installer le nouvel état : si ``last/``
    manque ou est incomplet, ``last.old/`` (état de l'époque précédente, complet) est remis en place.
    """
    out_dir = Path(out_dir)
    last, old = out_dir / "last", out_dir / "last.old"
    if not (last / "progress.json").exists() and (old / "progress.json").exists():
        if last.exists():
            shutil.rmtree(last)
        os.replace(old, last)
    return json.loads((last / "progress.json").read_text(encoding="utf-8")) if (last / "progress.json").exists() else None


def _save_state(out_dir: Path, model, state: dict[str, Any]) -> None:
    # progress.json est écrit en dernier : sa présence signale un état complet. À tout instant, last/ ou
    # last.old/ contient un état complet (voir recover_checkpoint).
    last, tmp, old = out_dir / "last", out_dir / "last.tmp", out_dir / "last.old"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    model.save_pretrained(tmp)
    torch.save(state, tmp / "training_state.pt")
    (tmp / "progress.json").write_text(json.dumps(
        {"epoch": state["epoch"], "global_step": state["global_step"], "finished": state["finished"]}),
        encoding="utf-8")
    if old.exists():
        shutil.rmtree(old)
    if last.exists():
        os.replace(last, old)
    os.replace(tmp, last)
    shutil.rmtree(old, ignore_errors=True)


def short_stability_run(model, train_examples: list[dict[str, list[int]]], monitor_fn: Callable[[Any], dict[str, float]],
                        tcfg: dict[str, Any], lrs: list[float], n_steps: int, eval_every: int, pad_id: int,
                        seed: int) -> list[dict[str, Any]]:
    """Test de stabilité court : ``n_steps`` pas par learning rate, depuis les **mêmes** poids initiaux.

    Mêmes réglages que l'entraînement (warmup, GradScaler fp16, écrêtage), mais rien n'est sauvegardé.
    ``monitor_fn(model)`` renvoie ``{"nll", "score_std", ...}`` sur un jeu de contrôle tiré du **train**,
    distinct des exemples entraînés (jamais la validation ni le test). La trajectoire est relevée au
    pas 0, au pas 1 puis tous les ``eval_every`` pas : elle montre pourquoi un seul pas peut sembler
    stable alors que les suivants divergent. Ce n'est ni un entraînement ni un choix d'hyperparamètre ;
    les poids initiaux sont restaurés à la fin.
    """
    from transformers import get_linear_schedule_with_warmup

    from .diagnostics import classify_trajectory

    device = next(model.parameters()).device
    use_amp = bool(tcfg.get("fp16")) and device.type == "cuda"
    params = [p for p in model.parameters() if p.requires_grad]
    init = [p.detach().clone() for p in params]

    def restore():
        with torch.no_grad():
            for p, p0 in zip(params, init):
                p.copy_(p0)

    rows = []
    try:
        for lr in lrs:
            restore()
            set_seed(seed)
            gen = torch.Generator().manual_seed(seed)
            loader = DataLoader(train_examples, batch_size=tcfg["batch_size"], shuffle=True, generator=gen,
                                collate_fn=lambda b: collate(b, pad_id))
            optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=tcfg["weight_decay"])
            warmup = max(1, round(tcfg["warmup_ratio"] * n_steps)) if tcfg["warmup_ratio"] > 0 else 0
            scheduler = get_linear_schedule_with_warmup(optimizer, warmup, n_steps)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp, init_scale=tcfg.get("amp_init_scale", 2.0**16))
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            traj = [{"step": 0, **monitor_fn(model)}]
            losses, skipped, nonfinite, step, t0 = [], 0, False, 0, time.time()
            while step < n_steps and not nonfinite:
                for batch in loader:
                    model.train()
                    batch = {k: v.to(device) for k, v in batch.items()}
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                        loss = model(**batch).loss
                    if not torch.isfinite(loss):
                        nonfinite = True
                        break
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(params, tcfg["max_grad_norm"])
                    scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if use_amp and scaler.get_scale() < scale:
                        skipped += 1
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    losses.append(float(loss.item()))
                    step += 1
                    if step == 1 or step % eval_every == 0 or step == n_steps:
                        traj.append({"step": step, **monitor_fn(model)})
                    if step >= n_steps:
                        break
            row = {"lr": lr, "n_steps": step, "warmup_steps": warmup, "skipped_steps": skipped,
                   "nonfinite": nonfinite, "train_loss_first": losses[0] if losses else None,
                   "train_loss_last": losses[-1] if losses else None, "train_loss_max": max(losses) if losses else None,
                   "trajectory": traj, "elapsed_s": round(time.time() - t0, 2)}
            if device.type == "cuda":
                row["gpu_peak_allocated_gb"] = torch.cuda.max_memory_allocated() / 1e9
            row["verdict"] = classify_trajectory(traj, skipped, n_steps, nonfinite)
            rows.append(row)
    finally:
        restore()
        model.eval()
    return rows


def train_adapter(model, train_examples: list[dict[str, list[int]]], tcfg: dict[str, Any], out_dir,
                  pad_id: int, seed: int, eval_fn: Callable[[Any], dict[str, Any]] | None = None,
                  max_steps: int | None = None, log_fn: Callable[[str], None] = print,
                  on_step: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
    """Entraîne les paramètres ``requires_grad`` de ``model`` (adaptateurs PEFT)."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    set_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_examples, batch_size=tcfg["batch_size"], shuffle=True, generator=gen,
                        collate_fn=lambda b: collate(b, pad_id))
    accum = tcfg.get("grad_accumulation", 1)
    steps_per_epoch = math.ceil(len(loader) / accum)
    total_steps = min(steps_per_epoch * tcfg["epochs"], max_steps or 10**9)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=tcfg["learning_rate"], weight_decay=tcfg["weight_decay"])
    from transformers import get_linear_schedule_with_warmup

    # au moins un pas de warmup dès que warmup_ratio > 0 (sinon int() donne 0 sur un entraînement court,
    # et le premier pas d'Adam, de taille ≈ lr sur chaque paramètre, part à plein learning rate)
    warmup = max(1, round(tcfg["warmup_ratio"] * total_steps)) if tcfg["warmup_ratio"] > 0 else 0
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup, total_steps)
    use_amp = bool(tcfg.get("fp16")) and device.type == "cuda"
    # amp_init_scale : échelle initiale du GradScaler (défaut PyTorch 2**16). En fp16, un pas dont les
    # gradients débordent est **sauté** (aucune mise à jour) et l'échelle réduite : ces pas sont comptés.
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp, init_scale=tcfg.get("amp_init_scale", 2.0**16))

    state = {"epoch": 0, "global_step": 0, "skipped_steps": 0, "history": [], "finished": False,
             "train_time_s": 0.0}
    if recover_checkpoint(out_dir) is not None:
        state = torch.load(out_dir / "last" / "training_state.pt", weights_only=False)
        set_peft_model_state_dict(model, load_file(str(out_dir / "last" / "adapter_model.safetensors")))
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        gen.set_state(state["loader_rng"])
        _set_rng_state(state["rng"])
        log_fn(f"reprise après l'époque {state['epoch']} (pas {state['global_step']})")
        state.setdefault("skipped_steps", 0)
        if state["finished"]:
            return {k: state[k] for k in RESULT_KEYS}

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time() - state["train_time_s"]
    for epoch in range(state["epoch"] + 1, tcfg["epochs"] + 1):
        model.train()
        loss_sum, n_batches, step_losses = 0.0, 0, []
        optimizer.zero_grad(set_to_none=True)
        for i, batch in enumerate(loader):
            model.train()  # on_step peut avoir évalué le modèle
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"perte non finie à l'époque {epoch}, lot {i} : {loss.item()}")
            scaler.scale(loss / accum).backward()
            loss_sum += loss.item()
            step_losses.append(loss.item())
            n_batches += 1
            if (i + 1) % accum == 0 or i + 1 == len(loader):
                scaler.unscale_(optimizer)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(params, tcfg["max_grad_norm"]))
                scale = scaler.get_scale()
                lr_used = scheduler.get_last_lr()[0]
                scaler.step(optimizer)
                scaler.update()
                skipped = bool(use_amp and scaler.get_scale() < scale)
                state["skipped_steps"] += skipped
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                state["global_step"] += 1
                if on_step is not None:
                    rec = {"epoch": epoch, "step": state["global_step"], "total_steps": total_steps,
                           "loss": float(np.mean(step_losses)), "grad_norm": grad_norm, "grad_scale": scale,
                           "skipped": skipped, "skipped_total": state["skipped_steps"], "lr": lr_used,
                           "elapsed_s": time.time() - t0}
                    if device.type == "cuda":
                        rec["gpu_allocated_gb"] = torch.cuda.memory_allocated() / 1e9
                        rec["gpu_peak_allocated_gb"] = torch.cuda.max_memory_allocated() / 1e9
                    on_step(rec)
                step_losses = []
                if state["global_step"] >= total_steps:
                    break
        rec = {"epoch": epoch, "train_loss": loss_sum / max(n_batches, 1), "steps": state["global_step"],
               "skipped_steps": state["skipped_steps"], "elapsed_s": time.time() - t0}
        if device.type == "cuda":
            rec["gpu_peak_allocated_gb"] = torch.cuda.max_memory_allocated() / 1e9
        if eval_fn is not None:
            rec.update(eval_fn(model))
        state["history"].append(rec)
        log_fn(f"[seed {seed}] époque {epoch} : " + ", ".join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
        model.save_pretrained(out_dir / f"epoch_{epoch}")
        state.update(epoch=epoch, train_time_s=time.time() - t0,
                     finished=epoch == tcfg["epochs"] or state["global_step"] >= total_steps,
                     optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     scaler=scaler.state_dict(), loader_rng=gen.get_state(), rng=_rng_state())
        _save_state(out_dir, model, state)
        if state["finished"]:
            break
    return {k: state[k] for k in RESULT_KEYS}
