"""Paquet pour exécuter le notebook 09 (QLoRA) sur **Kaggle Notebooks gratuit**, à déposer comme jeu de
données **privé** Kaggle.

Contenu minimal (≈ 1 Mo), sans aucun poids :

- code : ``src/``, ``configs/``, ``requirements-colab-module2.txt``, ``tools/annotate_training_metadata.py`` ;
- données de développement : ``train.csv``, ``val.csv``, ``split_manifest.json`` (empreintes) ;
- références relues par le notebook 09 : verdict de stabilité du notebook 05 ; références zero-shot fp16 et
  ``.npy`` NF4 du pilote ; évaluation et prédictions de validation des graines LoRA 42, 43 et 44 (pas leurs
  adaptateurs).

**Exclus par construction** (contrôlé à la fin) : ``test.csv``, ``external_eval_v1``, tout fichier de poids
(``.safetensors``, ``.pt``, ``.bin``, ``.joblib``). Le test et le jeu externe ne quittent donc pas le PC.

Sorties : ``dist/kaggle/sentinelrag_kaggle_bundle.zip`` (racine ``SentinelRAG-AI/`` + ``kaggle_bundle.json``),
le notebook ``09k_qlora_nf4_kaggle.ipynb`` et ``PROCEDURE_KAGGLE.md``.

Usage : ``python tools/build_kaggle_bundle.py``.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deploy_version import deploy_version  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DST_DIR = ROOT / "dist" / "kaggle"
DST = DST_DIR / "sentinelrag_kaggle_bundle.zip"
PILOT = ROOT / "outputs/module2/pilot/colab/20261129T213505Z"
PILOT_RUN = "Qwen3-1.7B_lora_fp16_lr2e-05_seed42"
NF4_NPY = ROOT / "outputs/module2/pilot/verifications/audit_20261129T232721Z/nf4"
SEEDS = ROOT / "outputs/imports_colab/lora_fp16_graines_43_44_20261130T011211Z/experiments"
NB05 = "outputs/module2/env_check/colab/20261129T212158Z/rapport_verification.json"
NB_NAME = "09k_qlora_nf4_kaggle.ipynb"
FORBIDDEN_SUFFIX = (".safetensors", ".pt", ".bin", ".joblib", ".pth", ".ckpt")


def files() -> dict[str, Path]:
    """Chemin dans le paquet (relatif à SentinelRAG-AI/) -> source locale."""
    out: dict[str, Path] = {}
    for item in ("src", "configs"):
        for f in sorted((ROOT / item).rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc":
                out[f.relative_to(ROOT).as_posix()] = f
    for rel in ("requirements-colab-module2.txt", "tools/annotate_training_metadata.py", NB05):
        out[rel] = ROOT / rel
    for n in ("train.csv", "val.csv", "split_manifest.json"):
        out[f"outputs/module1/data/{n}"] = ROOT / "outputs/module1/data" / n
    base = "outputs/module2/pilot/baselines_Qwen3-1.7B_fp16"
    for n in ("baselines.json", "val_predictions_zero_shot.csv"):
        out[f"{base}/{n}"] = PILOT / "baselines_Qwen3-1.7B_fp16" / n
    for n in ("zero_shot_nf4_logprobs.npy", "zero_shot_fp_logprobs.npy"):
        out[f"{base}/{n}"] = NF4_NPY / n
    for n in ("evaluation_validation.json", "val_predictions_pilote_retenu.csv", "pilot_report_20261129T213505Z.json"):
        out[f"outputs/module2/pilot/{PILOT_RUN}/{n}"] = PILOT / PILOT_RUN / n
    for run in sorted(SEEDS.glob("Qwen3-1.7B_lora_fp16_*_seed4[34]")):
        for f in sorted(run.iterdir()):
            if f.is_file():
                out[f"outputs/module2/experiments/{run.name}/{f.name}"] = f
    return out


def check(names: list[str]) -> None:
    bad = [n for n in names if n.endswith(FORBIDDEN_SUFFIX) or n.split("/")[-1] == "test.csv" or "external_eval" in n]
    if bad:
        raise RuntimeError(f"fichiers interdits dans le paquet Kaggle : {bad}")


def main() -> Path:
    from build_notebooks import write  # noqa: F401  (vérifie que l'environnement de génération est complet)
    from notebook09_kaggle import build as build_nb

    fs = files()
    missing = [k for k, p in fs.items() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"sources absentes : {missing}")
    check(list(fs))
    version = deploy_version()
    manifest = {"version": version, "projet": "SentinelRAG AI", "usage": "notebook 09k (QLoRA NF4) sur Kaggle, jeu de données PRIVÉ",
                "exclus": ["test.csv", "external_eval_v1", "tout fichier de poids"],
                "fichiers": {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in fs.items()}}
    DST_DIR.mkdir(parents=True, exist_ok=True)
    tmp = DST.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for rel, p in fs.items():
            z.write(p, f"SentinelRAG-AI/{rel}")
        z.writestr("SentinelRAG-AI/kaggle_bundle.json", json.dumps(manifest, indent=1, ensure_ascii=False))
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
        check(z.namelist())
    tmp.replace(DST)
    nb = build_nb(version)
    shutil.copyfile(nb, DST_DIR / NB_NAME)
    shutil.copyfile(ROOT / "docs" / "PROCEDURE_KAGGLE.md", DST_DIR / "PROCEDURE_KAGGLE.md")
    print(f"{DST} : {len(fs) + 1} fichiers, {DST.stat().st_size / 1e6:.2f} Mo, version {version}, "
          f"sha256 {hashlib.sha256(DST.read_bytes()).hexdigest()}")
    print("notebook :", DST_DIR / NB_NAME)
    return DST


if __name__ == "__main__":
    main()
