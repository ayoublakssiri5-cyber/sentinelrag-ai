"""Manifeste d'empreintes du projet (traçabilité sans git) et instantané gelé des configurations.

Écrit ``outputs/verifications_locales/<horodatage>_manifeste/`` : ``manifest.json`` (version de code, SHA-256 de chaque
fichier de ``src``, ``configs``, ``tools``, ``app``, ``tests``, ``docs``, ``data``, ``notebooks``), ``configs_gelees/`` (copie
octet pour octet de ``configs/``) et, si un manifeste précédent existe, ``differences.json`` (ajoutés, modifiés, retirés).
Les copies sont faites hors de ``configs/`` pour ne pas changer la version de code. Usage : ``python tools/snapshot_manifest.py``.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRACKED = ("src", "configs", "tools", "app", "tests", "docs", "data", "notebooks")


def digest(root: Path = ROOT) -> dict[str, str]:
    out = {}
    for top in TRACKED:
        for f in sorted((root / top).rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:
                out[f.relative_to(root).as_posix()] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


def main() -> Path:
    base = ROOT / "outputs/verifications_locales"
    previous = sorted(base.glob("*_manifeste/manifest.json"))
    out = base / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_manifeste"
    out.mkdir(parents=True, exist_ok=False)
    version = subprocess.run([sys.executable, str(ROOT / "tools/deploy_version.py")], capture_output=True, text=True).stdout.strip()
    files = digest()
    man = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "version_code": version, "n_fichiers": len(files), "fichiers": files}
    with open(out / "manifest.json", "x", encoding="utf-8") as f:
        json.dump(man, f, indent=1, ensure_ascii=False)
    shutil.copytree(ROOT / "configs", out / "configs_gelees")
    if previous:
        old = json.loads(previous[-1].read_text(encoding="utf-8"))["fichiers"]
        diff = {"reference": str(previous[-1].parent.name),
                "ajoutes": sorted(set(files) - set(old)), "retires": sorted(set(old) - set(files)),
                "modifies": sorted(k for k in set(files) & set(old) if files[k] != old[k])}
        with open(out / "differences.json", "x", encoding="utf-8") as f:
            json.dump(diff, f, indent=1, ensure_ascii=False)
        print(f"différences avec {diff['reference']} : +{len(diff['ajoutes'])} ~{len(diff['modifies'])} -{len(diff['retires'])}")
    print(f"version {version} ; {len(files)} fichiers ; écrit : {out}")
    return out


if __name__ == "__main__":
    main()
