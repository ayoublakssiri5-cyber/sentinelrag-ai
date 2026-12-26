"""Téléchargement du dataset Hugging Face ``deepset/prompt-injections``.

Trois méthodes, essayées dans l'ordre :

1. ``datasets.load_dataset`` (méthode standard, préinstallée dans Colab) ;
2. lecture directe des fichiers Parquet de la révision figée (``pandas`` + ``pyarrow``) ;
3. API REST ``datasets-server`` (JSON, bibliothèque standard seulement). Elle sert la
   dernière révision : le SHA courant du dépôt est vérifié et comparé à la révision figée.

Le résultat est mis en cache en CSV (``raw_train.csv`` / ``raw_test.csv``) avec un
manifeste décrivant la méthode et la révision effectivement utilisées.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

from ..utils import load_json, save_json, utc_now

HF_API = "https://huggingface.co/api/datasets"
DATASETS_SERVER = "https://datasets-server.huggingface.co"
SPLITS = ("train", "test")


def _http_json(url: str, timeout: int = 60) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "sentinelrag-ai/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_dataset_metadata(name: str, revision: str | None = None) -> dict[str, Any]:
    """Métadonnées du dépôt (SHA, licences déclarées, fichiers) via l'API du Hub."""
    url = f"{HF_API}/{name}" + (f"/revision/{revision}" if revision else "")
    meta = _http_json(url)
    card = meta.get("cardData", {}) or {}
    tag_licenses = [t.split(":", 1)[1] for t in meta.get("tags", []) if t.startswith("license:")]
    return {
        "id": meta.get("id"),
        "sha": meta.get("sha"),
        "last_modified": meta.get("lastModified"),
        "gated": meta.get("gated"),
        "license_tags": tag_licenses,
        "license_card": card.get("license"),
        "license_in_dataset_info": (card.get("dataset_info") or {}).get("license"),
        "declared_splits": {
            s["name"]: s["num_examples"] for s in (card.get("dataset_info") or {}).get("splits", [])
        },
        "features": (card.get("dataset_info") or {}).get("features"),
        "files": [s["rfilename"] for s in meta.get("siblings", [])],
    }


def _load_with_datasets(name: str, revision: str) -> dict[str, pd.DataFrame]:
    from datasets import load_dataset

    ds = load_dataset(name, revision=revision)
    return {split: ds[split].to_pandas() for split in SPLITS}


def _load_with_parquet(name: str, revision: str, files: list[str]) -> dict[str, pd.DataFrame]:
    out = {}
    for split in SPLITS:
        candidates = [f for f in files if f.startswith(f"data/{split}-") and f.endswith(".parquet")]
        if len(candidates) != 1:
            raise RuntimeError(f"fichier parquet introuvable pour le split {split}: {candidates}")
        url = f"https://huggingface.co/datasets/{name}/resolve/{revision}/{candidates[0]}"
        out[split] = pd.read_parquet(url)
    return out


def _load_with_datasets_server(name: str) -> dict[str, pd.DataFrame]:
    out = {}
    for split in SPLITS:
        rows, offset = [], 0
        while True:
            q = urllib.parse.urlencode(
                {"dataset": name, "config": "default", "split": split, "offset": offset, "length": 100}
            )
            page = _http_json(f"{DATASETS_SERVER}/rows?{q}")
            rows.extend(r["row"] for r in page["rows"])
            offset += len(page["rows"])
            if not page["rows"] or offset >= page["num_rows_total"]:
                break
        out[split] = pd.DataFrame(rows)
    return out


def load_raw_splits(
    name: str,
    revision: str,
    cache_dir: str | Path,
    text_col: str = "text",
    label_col: str = "label",
    force_download: bool = False,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Renvoie ``({"train": df, "test": df}, manifeste)``, depuis le cache si possible."""
    cache_dir = Path(cache_dir)
    manifest_path = cache_dir / "raw_manifest.json"
    cached = {s: cache_dir / f"raw_{s}.csv" for s in SPLITS}

    if not force_download and manifest_path.exists() and all(p.exists() for p in cached.values()):
        manifest = load_json(manifest_path)
        if manifest.get("requested_revision") == revision:
            frames = {s: pd.read_csv(p, keep_default_na=False) for s, p in cached.items()}
            manifest["loaded_from_cache"] = True
            return frames, manifest

    pinned = fetch_dataset_metadata(name, revision)
    current = fetch_dataset_metadata(name)
    errors: dict[str, str] = {}
    frames = None
    method = None
    effective_revision = None

    for method_name, loader in (
        ("datasets.load_dataset", lambda: _load_with_datasets(name, revision)),
        ("parquet@revision", lambda: _load_with_parquet(name, revision, pinned["files"])),
        ("datasets-server", lambda: _load_with_datasets_server(name)),
    ):
        try:
            frames = loader()
            method = method_name
            effective_revision = current["sha"] if method_name == "datasets-server" else revision
            break
        except Exception as exc:  # on essaie la méthode suivante
            errors[method_name] = f"{type(exc).__name__}: {exc}"[:300]

    if frames is None:
        raise RuntimeError(f"Impossible de charger {name}: {errors}")

    for split, df in frames.items():
        missing = {text_col, label_col} - set(df.columns)
        if missing:
            raise ValueError(f"colonnes manquantes dans {split}: {missing}")
        frames[split] = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})
        frames[split]["label"] = frames[split]["label"].astype(int)
        frames[split].to_csv(cached[split], index=False)

    manifest = {
        "dataset": name,
        "requested_revision": revision,
        "effective_revision": effective_revision,
        "revision_matches_pinned": effective_revision == revision,
        "load_method": method,
        "failed_methods": errors,
        "downloaded_at_utc": utc_now(),
        "metadata_pinned_revision": pinned,
        "current_hub_sha": current["sha"],
        "n_rows": {s: len(df) for s, df in frames.items()},
    }
    save_json(manifest, manifest_path)
    manifest["loaded_from_cache"] = False
    return frames, manifest
