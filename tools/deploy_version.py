"""Version du déploiement Colab : empreinte du code exécuté (src, configs, requirements du module 2).

Le notebook 05 embarque cette empreinte à sa génération et l'archive de déploiement la contient
(``SentinelRAG-AI/deploy_version.json``). La cellule de configuration compare les deux et met à jour le
code d'un dossier Drive plus ancien, sans toucher à ``outputs/``.
"""

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSIONED = ["src", "configs", "requirements-colab-module2.txt"]


def code_files() -> list[Path]:
    files = []
    for item in VERSIONED:
        p = ROOT / item
        files += [p] if p.is_file() else sorted(q for q in p.rglob("*") if q.is_file())
    return [f for f in files if "__pycache__" not in f.parts and f.suffix != ".pyc"]


def deploy_version() -> str:
    h = hashlib.sha256()
    for f in code_files():
        h.update(f.relative_to(ROOT).as_posix().encode())
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


if __name__ == "__main__":
    print(deploy_version())
