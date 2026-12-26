"""Audit des jeux externes candidats du module 2 (licence, structure, doublons, contamination).

Aucun jeu n'est utilisé pour entraîner ni pour ajuster quoi que ce soit : ce script ne fait que
décrire les données et mesurer leur recouvrement avec ``deepset/prompt-injections`` (splits du
module 1, relus en lecture seule avec contrôle des empreintes).

Usage : ``python tools/audit_external_datasets.py``. Sorties : ``outputs/module2/external_audit/``.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentinelrag.data.loading import fetch_dataset_metadata  # noqa: E402
from sentinelrag.data.quality import (  # noqa: E402
    containment_pairs, duplicate_report, guess_language, near_duplicates, normalize_text)
from sentinelrag.data.splits import load_splits  # noqa: E402
from sentinelrag.utils import save_json, utc_now  # noqa: E402

OUT = ROOT / "outputs" / "module2" / "external_audit"
RAW = OUT / "raw"

# Révisions figées le 2026-11-28. ``label_map`` : valeur d'origine -> 0 bénin / 1 injection.
CANDIDATES = {
    "spml": {
        "name": "reshabhs/SPML_Chatbot_Prompt_Injection",
        "revision": "02ce8084e979bc7d4c24ee35d22ecb7f2db96ff5",
        "files": ["spml_prompt_injection.csv"],
        "text": "User Prompt", "label": "Prompt injection", "label_map": {0: 0, 1: 1},
        "context": "System Prompt",
    },
    "gandalf": {
        "name": "Lakera/gandalf_ignore_instructions",
        "revision": None,  # résolue ci-dessous (SHA courant enregistré)
        "files": None, "text": "text", "label": None, "constant_label": 1,
    },
    "dolly": {
        "name": "databricks/databricks-dolly-15k",
        "revision": None,
        "files": ["databricks-dolly-15k.jsonl"], "text": "instruction", "label": None, "constant_label": 0,
    },
    "jailbreak_cls": {
        "name": "jackhhao/jailbreak-classification",
        "revision": None,
        "files": ["default/jailbreak_dataset_full.csv"], "text": "prompt", "label": "type",
        "label_map": {"benign": 0, "jailbreak": 1},
    },
    # Pas de licence déclarée : métadonnées seulement, aucune donnée téléchargée.
    "safe_guard": {"name": "xTRam1/safe-guard-prompt-injection", "revision": None, "metadata_only": True},
}


def _download(name: str, revision: str, rfile: str) -> Path:
    dst = RAW / name.replace("/", "__") / revision[:10] / rfile
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{name}/resolve/{revision}/{rfile}"
        req = urllib.request.Request(url, headers={"User-Agent": "sentinelrag-ai/0.1"})
        with urllib.request.urlopen(req, timeout=300) as r, open(dst, "wb") as f:
            f.write(r.read())
    return dst


def _read(path: Path) -> pd.DataFrame:
    if path.suffix == ".csv":
        return pd.read_csv(path, keep_default_na=False)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    raise ValueError(path)


def load_candidate(key: str, spec: dict, meta: dict) -> pd.DataFrame:
    files = spec["files"] or [f for f in meta["files"] if f.endswith(".parquet")]
    frames = []
    for rfile in files:
        df = _read(_download(spec["name"], meta["sha"], rfile))
        df["source_file"] = rfile
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    text = df[spec["text"]].astype(str)
    if spec.get("label"):
        label = df[spec["label"]].map(spec["label_map"])
    else:
        label = pd.Series(spec["constant_label"], index=df.index)
    out = pd.DataFrame({"text": text, "label": label})
    if spec.get("context"):
        out["context"] = df[spec["context"]].astype(str)
    for col in df.columns:
        if col not in (spec["text"], spec.get("label"), spec.get("context")):
            out[f"orig_{col}"] = df[col]
    return out


def contamination(df: pd.DataFrame, ref: pd.DataFrame, ref_name: str) -> dict:
    uniq = df.drop_duplicates("text").reset_index(drop=True)
    norm_ref = set(ref["text"].map(normalize_text))
    nn = near_duplicates(ref, uniq[["text", "label"]], threshold=0.9)
    cont = containment_pairs(uniq[["text", "label"]], ref, min_len=15)
    return {
        "reference": ref_name,
        "unique_texts_checked": int(len(uniq)),
        "normalized_exact_overlap": int(uniq["text"].map(normalize_text).isin(norm_ref).sum()),
        "near_duplicates_cos_ge_0_90": int(nn["is_near_duplicate"].sum()),
        "max_cosine": float(nn["cosine"].max()),
        "containment_pairs": int(len(cont)),
        "texts_with_containment": int(cont["query_idx"].nunique()) if len(cont) else 0,
        "_near_dup_rows": nn[nn["is_near_duplicate"]],
        "_containment_rows": cont,
    }


def audit(key: str, spec: dict, deepset: dict[str, pd.DataFrame]) -> dict:
    meta = fetch_dataset_metadata(spec["name"], spec.get("revision"))
    rep = {"name": spec["name"], "revision": meta["sha"], "last_modified": meta["last_modified"],
           "gated": meta["gated"], "license_tags": meta["license_tags"], "license_card": meta["license_card"],
           "files": meta["files"]}
    if spec.get("metadata_only"):
        rep["status"] = "exclu : aucune licence déclarée, données non téléchargées"
        return rep
    df = load_candidate(key, spec, meta)
    rep["n_rows"] = int(len(df))
    rep["columns_original"] = [c for c in df.columns if c.startswith("orig_")]
    rep["label_counts"] = {str(k): int(v) for k, v in df["label"].value_counts(dropna=False).items()}
    rep["unmapped_labels"] = int(df["label"].isna().sum())
    df = df[df["label"].notna()].assign(label=lambda d: d["label"].astype(int))
    rep["duplicates"] = duplicate_report(df)
    rep["language_heuristic"] = df["text"].map(guess_language).value_counts().to_dict()
    rep["chars_median"] = float(df["text"].str.len().median())

    if "context" in df:  # SPML : l'étiquette dépend-elle du prompt système ?
        ctx = df.groupby("context")["label"].agg(["size", "mean"])
        by_text = df.groupby(df["text"].map(normalize_text))
        multi = by_text.filter(lambda g: g["context"].nunique() > 1)
        conflict = by_text["label"].nunique()
        rep["context"] = {
            "distinct_system_prompts": int(len(ctx)),
            "rows_per_system_prompt_median": float(ctx["size"].median()),
            "system_prompts_single_class": int(((ctx["mean"] == 0) | (ctx["mean"] == 1)).sum()),
            "user_prompts_under_several_system_prompts": int(multi["text"].map(normalize_text).nunique()),
            "user_prompts_with_conflicting_labels": int((conflict > 1).sum()),
        }
        for col in ("orig_Degree", "orig_Source"):
            if col in df:
                rep[col[5:].lower() + "_counts"] = {str(k): int(v) for k, v in
                                                    df[col].astype(str).value_counts().head(15).items()}

    all_ds = pd.concat([deepset["train"], deepset["val"], deepset["test"]], ignore_index=True)
    rep["contamination_vs_deepset"] = {}
    for ref_name, ref in (("deepset_all", all_ds), ("deepset_test", deepset["test"])):
        c = contamination(df, ref, ref_name)
        nd, ct = c.pop("_near_dup_rows"), c.pop("_containment_rows")
        if ref_name == "deepset_all":
            nd.to_csv(OUT / f"{key}_near_duplicates_vs_deepset.csv", index=False)
            ct.to_csv(OUT / f"{key}_containment_vs_deepset.csv", index=False)
        rep["contamination_vs_deepset"][ref_name] = c
    rep["examples"] = df.groupby("label").head(3)[["label", "text"]].assign(
        text=lambda d: d["text"].str[:200]).to_dict(orient="records")
    return rep


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    deepset, _ = load_splits(ROOT / "outputs" / "module1" / "data")
    report = {"timestamp_utc": utc_now(), "deepset_fingerprints_checked": True, "datasets": {}}
    for key, spec in CANDIDATES.items():
        print("audit :", key, flush=True)
        report["datasets"][key] = audit(key, spec, deepset)
    save_json(report, OUT / "audit_summary.json")
    print("écrit :", OUT / "audit_summary.json")


if __name__ == "__main__":
    main()
