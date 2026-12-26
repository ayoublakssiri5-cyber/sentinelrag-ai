"""Chargement du modèle de base (fp16, bf16, fp32 ou NF4) et ajout des adaptateurs LoRA.

Équité LoRA / QLoRA : même modèle, même révision, mêmes modules ciblés, mêmes hyperparamètres,
même gradient checkpointing, adaptateurs en fp32 dans les deux cas. Seul le stockage des poids
gelés change (fp16 contre NF4 avec calcul en fp16). ``prepare_model_for_kbit_training`` n'est
volontairement **pas** appelé pour QLoRA : il convertirait des couches en fp32 pour QLoRA seulement,
ce qui ajouterait une deuxième différence entre les deux protocoles.
"""

from __future__ import annotations

import os
from typing import Any

import torch

DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


def load_tokenizer(name: str, revision: str | None = None):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def check_precision_supported(precision: str, device: str, capability: tuple[int, int] | None) -> None:
    """Refuse le bf16 sur un GPU sans bf16 natif (capacité < 8.0, p. ex. T4 = 7.5) : il y serait émulé."""
    if precision == "bf16" and device == "cuda" and capability is not None and capability[0] < 8:
        raise ValueError(f"bf16 non natif sur ce GPU (capacité {capability[0]}.{capability[1]}) : utiliser fp16")


def dtype_audit(model) -> dict[str, int]:
    """Nombre de paramètres par type (contrôle qu'aucun bf16 ne subsiste sur un T4)."""
    out: dict[str, int] = {}
    for p in model.parameters():
        out[str(p.dtype).replace("torch.", "")] = out.get(str(p.dtype).replace("torch.", ""), 0) + p.numel()
    return out


def load_causal_lm(name: str, revision: str | None = None, precision: str = "fp16",
                   device: str | None = None, attn_implementation: str = "sdpa"):
    """``precision`` ∈ {fp16, bf16, fp32, nf4}. NF4 exige un GPU CUDA (bitsandbytes) ; le calcul NF4
    se fait en fp16."""
    from transformers import AutoModelForCausalLM

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    check_precision_supported(precision, device,
                              torch.cuda.get_device_capability(0) if device == "cuda" else None)
    kwargs: dict[str, Any] = {"revision": revision, "attn_implementation": attn_implementation}
    if precision == "nf4":
        if device != "cuda":
            raise RuntimeError("NF4 (bitsandbytes) nécessite un GPU CUDA")
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16)
        dtype = torch.float16
    else:
        dtype = DTYPES[precision]
    if device == "cuda":
        kwargs["device_map"] = {"": 0}  # chargement direct sur le GPU, sans copie complète en RAM
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **kwargs)
    except TypeError:  # transformers < 4.56 : argument ``torch_dtype``
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, **kwargs)
    if device != "cuda":
        model.to(device)
    model.eval()
    return model


def attach_lora(model, lora_cfg: dict[str, Any], gradient_checkpointing: bool = True):
    """Adaptateurs LoRA, identiques pour un modèle fp16 et un modèle NF4."""
    from peft import LoraConfig, get_peft_model

    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
    model.enable_input_require_grads()
    peft_model = get_peft_model(model, LoraConfig(
        r=lora_cfg["r"], lora_alpha=lora_cfg["alpha"], lora_dropout=lora_cfg["dropout"],
        target_modules=list(lora_cfg["target_modules"]), bias="none", task_type="CAUSAL_LM"))
    for p in peft_model.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # adaptateurs en fp32 (GradScaler refuse des gradients fp16)
    return peft_model


def count_parameters(model) -> dict[str, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"trainable": int(trainable), "total": int(total)}


def memory_snapshot() -> dict[str, float]:
    """Mémoire GPU (Go) si CUDA, sinon mémoire résidente du processus."""
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        return {"gpu_allocated_gb": torch.cuda.memory_allocated() / 1e9,
                "gpu_reserved_gb": torch.cuda.memory_reserved() / 1e9,
                "gpu_peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
                "gpu_free_gb": free / 1e9, "gpu_total_gb": total / 1e9}
    try:
        import psutil

        return {"process_rss_gb": psutil.Process(os.getpid()).memory_info().rss / 1e9}
    except ImportError:
        return {}


def release() -> None:
    """Vide le cache CUDA ; à appeler après ``del model`` côté appelant."""
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
