"""Archive les résultats du module 1 avant une ré-exécution (rien n'est supprimé ni déplacé).

Copie dans ``outputs/module1/_archive/<nom>/`` les fichiers de résultats et les notebooks
exécutés. Les checkpoints (plusieurs centaines de Mo) ne sont pas copiés : ils restent en place,
et l'archive contient la liste de leurs fichiers avec leur taille et leur empreinte SHA-256.

Usage : ``python tools/archive_outputs.py <nom_archive>``
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M1 = ROOT / "outputs" / "module1"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(name: str) -> None:
    dst = M1 / "_archive" / name
    if dst.exists():
        sys.exit(f"l'archive {dst} existe déjà : choisir un autre nom")
    copied, checkpoints = [], []
    for p in sorted(M1.rglob("*")):
        if not p.is_file() or "_archive" in p.parts:
            continue
        rel = p.relative_to(M1)
        if "checkpoint" in rel.parts or "selected_model" in rel.parts:
            checkpoints.append({"path": str(rel).replace("\\", "/"), "bytes": p.stat().st_size, "sha256": sha256(p)})
            continue
        (dst / "outputs" / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst / "outputs" / rel)
        copied.append(str(rel).replace("\\", "/"))
    for nb in sorted((ROOT / "notebooks").glob("*.ipynb")):
        (dst / "notebooks").mkdir(parents=True, exist_ok=True)
        shutil.copy2(nb, dst / "notebooks" / nb.name)
        copied.append(f"notebooks/{nb.name}")
    with open(dst / "ARCHIVE_MANIFEST.json", "w", encoding="utf-8") as f:
        json.dump({"name": name, "copied_files": copied, "checkpoints_not_copied": checkpoints}, f,
                  indent=2, ensure_ascii=False)
    print(f"{len(copied)} fichiers copiés dans {dst} ; {len(checkpoints)} fichiers de checkpoint référencés")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "run1")
