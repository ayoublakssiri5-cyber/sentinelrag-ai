"""Construction des splits train / validation / test sans fuite.

Règles :
- le test officiel est conservé tel quel (comparabilité avec la littérature) et n'est
  utilisé qu'une seule fois, pour l'évaluation finale ;
- le train est nettoyé *avant* le découpage : retrait des textes déjà présents dans le
  test (forme normalisée), des groupes à étiquettes contradictoires, puis dédoublonnage ;
- la validation est un sous-ensemble stratifié du train nettoyé.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from ..utils import load_json, save_json
from .quality import near_duplicates, normalize_text


def _fingerprint(df: pd.DataFrame) -> str:
    payload = "\n".join(f"{l}\t{t}" for t, l in zip(df["text"], df["label"]))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def build_splits(
    raw_train: pd.DataFrame,
    raw_test: pd.DataFrame,
    validation_size: float = 0.15,
    seed: int = 42,
    drop_train_test_overlap: bool = True,
    deduplicate_train: bool = True,
    drop_label_conflicts: bool = True,
    near_dup_threshold: float = 0.9,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Retourne ``({"train", "val", "test"}, journal des opérations)``."""
    log: dict[str, Any] = {"raw_train_rows": len(raw_train), "raw_test_rows": len(raw_test)}
    train = raw_train.reset_index(drop=True).copy()
    train["orig_index"] = train.index
    train["_norm"] = train["text"].map(normalize_text)
    test = raw_test.reset_index(drop=True).copy()
    test["orig_index"] = test.index
    test_norm = set(test["text"].map(normalize_text))

    if drop_train_test_overlap:
        mask = train["_norm"].isin(test_norm)
        log["train_rows_removed_overlap_with_test"] = int(mask.sum())
        train = train[~mask]

    if drop_label_conflicts:
        n_labels = train.groupby("_norm")["label"].transform("nunique")
        mask = n_labels > 1
        log["train_rows_removed_label_conflict"] = int(mask.sum())
        train = train[~mask]

    if deduplicate_train:
        mask = train["_norm"].duplicated(keep="first")
        log["train_rows_removed_duplicates"] = int(mask.sum())
        train = train[~mask]

    train = train.drop(columns="_norm").reset_index(drop=True)
    tr, val = train_test_split(
        train, test_size=validation_size, stratify=train["label"], random_state=seed
    )
    tr, val = tr.reset_index(drop=True), val.reset_index(drop=True)

    # Diagnostic de quasi-doublons : le test est annoté, jamais modifié.
    nd = near_duplicates(tr, test, threshold=near_dup_threshold)
    test["nn_train_cosine"] = nd["cosine"].to_numpy()
    test["near_dup_of_train"] = nd["is_near_duplicate"].to_numpy()

    splits = {"train": tr, "val": val, "test": test}
    for name, df in splits.items():
        log[f"{name}_rows"] = len(df)
        log[f"{name}_label_counts"] = df["label"].value_counts().sort_index().to_dict()
        log[f"{name}_fingerprint"] = _fingerprint(df)
    log["test_near_duplicates_of_train"] = int(test["near_dup_of_train"].sum())
    log["near_dup_threshold"] = near_dup_threshold
    log["validation_size"] = validation_size
    log["seed"] = seed
    assert_no_leakage(splits)
    log["leakage_checks"] = "passed"
    return splits, log


def assert_no_leakage(splits: dict[str, pd.DataFrame]) -> None:
    """Lève une erreur si un texte (forme normalisée) apparaît dans deux splits."""
    norms = {k: set(v["text"].map(normalize_text)) for k, v in splits.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        inter = norms[a] & norms[b]
        if inter:
            raise AssertionError(f"fuite {a}/{b}: {len(inter)} textes communs, ex. {next(iter(inter))!r}")


def save_splits(splits: dict[str, pd.DataFrame], log: dict[str, Any], out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in splits.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
    save_json(log, out_dir / "split_manifest.json")


def load_dev_splits(out_dir: str | Path) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Seulement ``train`` et ``val`` (empreintes vérifiées) : pour un environnement où le test n'est pas
    déposé (paquet Kaggle). Le test n'est ni lu ni requis."""
    out_dir = Path(out_dir)
    log = load_json(out_dir / "split_manifest.json")
    splits = {}
    for name in ("train", "val"):
        df = pd.read_csv(out_dir / f"{name}.csv", keep_default_na=False)
        df["label"] = df["label"].astype(int)
        if _fingerprint(df) != log[f"{name}_fingerprint"]:
            raise ValueError(f"empreinte du split {name} différente du manifeste : fichier modifié ?")
        splits[name] = df
    return splits, log


def load_splits(out_dir: str | Path) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Recharge les splits produits par le notebook 01 et vérifie leurs empreintes."""
    out_dir = Path(out_dir)
    log = load_json(out_dir / "split_manifest.json")
    splits = {}
    for name in ("train", "val", "test"):
        df = pd.read_csv(out_dir / f"{name}.csv", keep_default_na=False)
        df["label"] = df["label"].astype(int)
        if _fingerprint(df) != log[f"{name}_fingerprint"]:
            raise ValueError(f"empreinte du split {name} différente du manifeste : fichier modifié ?")
        splits[name] = df
    if "near_dup_of_train" in splits["test"]:
        splits["test"]["near_dup_of_train"] = (
            splits["test"]["near_dup_of_train"].astype(str).str.lower() == "true"
        )
    return splits, log
