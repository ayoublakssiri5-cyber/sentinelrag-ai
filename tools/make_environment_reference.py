"""Référence d'environnement du RAG (``rag/env_reference.py``), calculée en local avec les versions figées
(``configs/module3_rag.yaml`` → ``defense.tfidf_environnement``). CPU léger, aucun jeu protégé.

Écrit ``data/references_environnement/reference_rag_sklearn.json`` (création exclusive : une référence existante n'est
jamais écrasée ; la déplacer dans une archive pour la régénérer). Usage : ``python tools/make_environment_reference.py``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402

from sentinelrag.config import load_config  # noqa: E402
from sentinelrag.rag.env_reference import fingerprint  # noqa: E402
from sentinelrag.rag.system import SentinelRAG  # noqa: E402

DEST = ROOT / "data/references_environnement/reference_rag_sklearn.json"


def main() -> Path:
    cfg = load_config("module3_rag")
    pins = cfg["defense"]["tfidf_environnement"]
    found = {"scikit-learn": sklearn.__version__, "numpy": numpy.__version__, "scipy": scipy.__version__}
    if any(found[k] != pins[k] for k in found):
        raise SystemExit(f"versions locales {found} ≠ versions figées {pins} : référence non calculée")
    rec = {"rapport": "Empreinte des composants du RAG réajustés à l'exécution (écran, plongeur TF-IDF, t_haut)",
           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "versions": found,
           "donnees": "data/rag_design, questions de démonstration (data/rag_demo) ; aucun jeu protégé",
           **fingerprint(SentinelRAG(ROOT, cfg))}
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with open(DEST, "x", encoding="utf-8") as f:
        json.dump(rec, f, indent=2, ensure_ascii=False)
    print("écrit :", DEST)
    return DEST


if __name__ == "__main__":
    main()
