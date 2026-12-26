"""Préparation de l'environnement d'exécution du module 2 (Colab ou local).

**torchao.** L'image Colab préinstalle ``torchao`` 0.10.0 et ``peft`` 0.21.2. Pour chaque couche
``Linear`` non quantifiée, le répartiteur LoRA de peft 0.21.2 appelle
``peft.import_utils.is_torchao_available()``, qui **lève** ``ImportError`` si torchao est présent en
version < 0.16.0 (peft 0.22 se contente d'un avertissement). LoRA fp16 échoue donc, tandis que QLoRA
passe, car le répartiteur bitsandbytes prend la couche avant celui de torchao. Le pipeline du module 2
n'utilise pas torchao (la quantification 4 bits passe par bitsandbytes) : on **désinstalle** torchao
quand il est trop ancien, sans toucher à torch ni à peft.

**Précision.** ``torch.cuda.is_bf16_supported()`` renvoie ``True`` sur un T4 parce qu'il compte
l'émulation. Le bf16 natif exige une capacité de calcul ≥ 8.0 (Ampere) ; sur un T4 (7.5), on calcule
en fp16.
"""

from __future__ import annotations

import importlib
import importlib.metadata as im
import subprocess
import sys
from typing import Any

TORCHAO_MIN_FOR_PEFT = "0.16.0"  # borne de peft 0.21.2 (peft/import_utils.py, is_torchao_available)


def torchao_action(installed: str | None, minimum: str = TORCHAO_MIN_FOR_PEFT) -> str:
    """``absent``, ``compatible`` ou ``désinstaller``."""
    from packaging.version import Version

    if installed is None:
        return "absent"
    return "compatible" if Version(installed) >= Version(minimum) else "désinstaller"


def _peft_torchao_check() -> dict[str, Any]:
    """Appelle le contrôle de peft dans un interpréteur neuf (aucun import dans le noyau courant)."""
    code = ("from peft.import_utils import is_torchao_available as f\n"
            "try:\n    print('ok', f())\nexcept ImportError as e:\n    print('erreur', e)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip()
    return {"ok": out.startswith("ok"), "output": out.splitlines()[-1] if out else ""}


def fix_incompatible_torchao() -> dict[str, Any]:
    """Désinstalle torchao s'il est trop ancien pour peft, puis vérifie. Ne touche à rien d'autre."""
    try:
        installed = im.version("torchao")
    except im.PackageNotFoundError:
        installed = None
    log: dict[str, Any] = {"torchao_installed": installed, "minimum_for_peft": TORCHAO_MIN_FOR_PEFT,
                           "action": torchao_action(installed)}
    if log["action"] == "désinstaller":
        show = subprocess.run([sys.executable, "-m", "pip", "show", "torchao"], capture_output=True, text=True).stdout
        log["required_by"] = next((l.split(":", 1)[1].strip() for l in show.splitlines()
                                   if l.startswith("Required-by")), "")
        log["already_imported"] = "torchao" in sys.modules
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=True)
        importlib.invalidate_caches()
    log["peft_check_after"] = _peft_torchao_check()
    # redémarrage seulement si torchao vient d'être retiré et reste chargé, ou si peft le refuse encore
    log["restart_required"] = log["action"] == "désinstaller" and (
        bool(log.get("already_imported")) or not log["peft_check_after"]["ok"])
    return log


def gpu_precision_info() -> dict[str, Any]:
    """Capacité de calcul, bf16 natif ou émulé, et précision retenue pour le module 2."""
    import torch

    if not torch.cuda.is_available():
        return {"cuda": False, "compute_dtype": "fp32 (CPU)"}
    major, minor = torch.cuda.get_device_capability(0)
    info = {"cuda": True, "compute_capability": f"{major}.{minor}", "bf16_native": major >= 8,
            "bf16_reported_by_torch": torch.cuda.is_bf16_supported()}
    try:
        info["bf16_supported_without_emulation"] = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:  # torch plus ancien : pas d'argument including_emulation
        info["bf16_supported_without_emulation"] = None
    info["compute_dtype"] = "bf16" if info["bf16_native"] else "fp16"
    return info
