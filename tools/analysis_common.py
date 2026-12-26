"""Socle commun des analyses légères du module 2 (validation uniquement, aucun modèle chargé).

Règles appliquées par construction :

- seuls **train** et **val** sont lus, avec leurs empreintes SHA-256 vérifiées contre le rapport du pilote ;
- toute lecture d'un fichier du test ou du jeu externe est **refusée** (``SealedFileError``) ;
- chaque exécution écrit dans un dossier **nouveau** ``outputs/module2/analysis/<analyse>/<horodatage>/`` :
  rien n'est écrasé ;
- les prédictions sont alignées par ``orig_index`` et leurs labels contrôlés contre ``val.csv``.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentinelrag.utils import _to_jsonable  # noqa: E402

SPLITS = ROOT / "outputs" / "module1" / "data"
PILOT_SESSION = "20261129T213505Z"
PILOT_ROOT = ROOT / "outputs" / "module2" / "pilot" / "colab" / PILOT_SESSION
PILOT_RUN = "Qwen3-1.7B_lora_fp16_lr2e-05_seed42"
BASELINES = "baselines_Qwen3-1.7B_fp16"
ANALYSIS_ROOT = ROOT / "outputs" / "module2" / "analysis"
_SEALED = re.compile(r"(^|[_\-/\\])(raw_)?test([_\-.]|$)|external_eval", re.IGNORECASE)


class SealedFileError(PermissionError):
    """Lecture d'un fichier réservé à l'évaluation finale."""


def assert_not_sealed(path: Path) -> Path:
    p = Path(path).resolve()
    rel = p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.as_posix()
    if any(_SEALED.search(part) for part in rel.split("/")):
        raise SealedFileError(f"{rel} est réservé à l'évaluation finale (test ou jeu externe) : lecture refusée")
    return p


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(assert_not_sealed(path), keep_default_na=False)


def read_json(path: Path) -> Any:
    return json.loads(assert_not_sealed(path).read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(assert_not_sealed(path).read_bytes()).hexdigest()


def pilot_report(pilot_root: Path = PILOT_ROOT) -> dict[str, Any]:
    return read_json(pilot_root / PILOT_RUN / f"pilot_report_{PILOT_SESSION}.json")


def load_train_val(pilot_root: Path = PILOT_ROOT) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """train et val, empreintes vérifiées contre celles enregistrées par le pilote (mêmes données)."""
    ref = pilot_report(pilot_root)["empreintes_fichiers_proteges"]
    hashes = {}
    for name in ("train", "val"):
        hashes[name] = sha256(SPLITS / f"{name}.csv")
        if hashes[name] != ref[name]:
            raise RuntimeError(f"{name}.csv diffère de la version utilisée par le pilote")
    return read_csv(SPLITS / "train.csv"), read_csv(SPLITS / "val.csv"), hashes


def prediction_sources(pilot_root: Path = PILOT_ROOT) -> dict[str, tuple[Path, str, str]]:
    """Modèle -> (fichier, colonne de décision, colonne de score). Tous portent sur les 82 textes de val."""
    run, base, m1 = pilot_root / PILOT_RUN, pilot_root / BASELINES, ROOT / "outputs" / "module1"
    src = {"lora_fp16_s42": (run / "val_predictions_pilote_retenu.csv", "decision", "score_injection")}
    for e in (1, 2, 3):
        src[f"lora_fp16_s42_epoch{e}"] = (run / f"val_predictions_pilote_epoch{e}.csv", "decision", "score_injection")
    src["zero_shot_1.7B"] = (base / "val_predictions_zero_shot.csv", "decision", "score_injection")
    for s in (0, 1, 2):
        src[f"few_shot_seed{s}"] = (base / f"val_predictions_few_shot_seed{s}.csv", "decision", "score_injection")
    src["distilbert_s44"] = (m1 / "distilbert" / "seed_44" / "val_predictions_regenerated.csv", "pred", "score")
    src["tfidf_logreg"] = (m1 / "baseline_tfidf_logreg" / "val_predictions.csv", "pred", "score")
    return src


def load_predictions(val: pd.DataFrame, pilot_root: Path = PILOT_ROOT) -> pd.DataFrame:
    """Tableau aligné sur ``val`` : ``pred_<modèle>`` et ``score_<modèle>`` pour chaque source."""
    out = val[["orig_index", "label", "text"]].copy()
    for name, (path, dec, score) in prediction_sources(pilot_root).items():
        p = read_csv(path).set_index("orig_index")
        if set(p.index) != set(val["orig_index"]) or len(p) != len(val):
            raise RuntimeError(f"{path.name} : indices différents de val.csv")
        p = p.loc[val["orig_index"]]
        if not (p["label"].astype(int).to_numpy() == val["label"].to_numpy()).all():
            raise RuntimeError(f"{path.name} : labels différents de val.csv")
        out[f"pred_{name}"] = p[dec].astype(int).to_numpy()
        out[f"score_{name}"] = p[score].astype(float).to_numpy()
    return out


def new_run_dir(analysis: str, root: Path = ANALYSIS_ROOT) -> Path:
    """Dossier de sortie neuf ; échoue s'il existe (jamais d'écrasement)."""
    d = root / analysis / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    d.mkdir(parents=True, exist_ok=False)
    return d


def write_json(obj: Any, path: Path) -> Path:
    with open(path, "x", encoding="utf-8") as f:
        json.dump(_to_jsonable(obj), f, indent=2, ensure_ascii=False)
    return path


def write_text(text: str, path: Path) -> Path:
    with open(path, "x", encoding="utf-8") as f:
        f.write(text)
    return path


def write_csv(df: pd.DataFrame, path: Path) -> Path:
    with open(path, "x", encoding="utf-8", newline="") as f:
        df.to_csv(f, index=False)
    return path


def provenance(hashes: dict[str, str], pilot_root: Path = PILOT_ROOT) -> dict[str, Any]:
    return {"genere_le_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "donnees": "train + val uniquement",
            "test_et_externe": "non lus (lecture refusée par analysis_common)",
            "sha256_train_val": hashes, "pilote": str(pilot_root.relative_to(ROOT).as_posix()),
            "numpy": np.__version__, "pandas": pd.__version__}


def md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    cols = list(df.columns)
    fmt = lambda v: floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v)  # noqa: E731
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(fmt(v).replace("|", "/") for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)
