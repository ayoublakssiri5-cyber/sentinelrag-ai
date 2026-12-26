"""Exécute les notebooks localement (hors Colab) et enregistre les sorties dans les .ipynb.

Usage : ``python tools/run_notebooks_local.py [01 02 ...]`` (par défaut : tous, dans l'ordre).
Le noyau utilisé est l'interpréteur Python courant.
"""

import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"


def run(path: Path, timeout: int = 7200) -> None:
    nb = nbformat.read(path, as_version=4)
    t0 = time.time()
    client = NotebookClient(nb, timeout=timeout, kernel_name="python3",
                            resources={"metadata": {"path": str(NB_DIR)}})
    try:
        client.execute()
    finally:
        nbformat.write(nb, path)
    print(f"OK {path.name} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    wanted = sys.argv[1:]
    for p in sorted(NB_DIR.glob("0*.ipynb")):
        if not wanted or p.name[:2] in wanted:
            run(p)
