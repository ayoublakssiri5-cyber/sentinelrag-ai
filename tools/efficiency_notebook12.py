"""Relais de compatibilité : le code est dans ``sentinelrag.efficiency.notebook12`` (intégré à ``src/`` le 2026-12-20)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sentinelrag.efficiency.notebook12 import (CIBLES, TFIDF_TARGET, adapters, collect_notebook12, gpu_pareto,  # noqa: E402,F401
                                               reports, update_status)
