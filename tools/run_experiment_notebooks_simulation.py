"""Exécute les notebooks GPU 08 et 09 (et 10 verrouillé) en **vérification locale du code**, hors du projet.

Un projet minimal est copié dans ``<dossier_de_travail>/SentinelRAG-AI`` (code, configs, splits, jeu externe
copié octet à octet sans être lu, fichiers du pilote disposés comme sur Drive). Les notebooks y tournent
sans GPU : ils passent en mode vérification (Qwen3 minuscule **aléatoire**, quelques pas), ce qui exerce
toute la chaîne (spécification figée, entraînement, reprise, évaluation, comparaison, archive) en quelques
minutes de CPU léger. Les chiffres obtenus n'ont aucun sens.

Contrôles : 1re exécution complète ; 2e exécution du 08 (reprise : rien n'est réentraîné, aucun fichier
existant modifié) ; 10 refusé sans autorisation ; 11 (RAG + banc) et 12 (efficience) de bout en bout ; aucun
fichier du projet réel modifié.

Usage : ``python tools/run_experiment_notebooks_simulation.py <dossier_de_travail_hors_projet>``.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "outputs/module2/pilot/colab/20261129T213505Z"
NB05_REPORT = "outputs/module2/env_check/colab/20261129T212158Z/rapport_verification.json"
NOTEBOOKS = {"08": "08_lora_fp16_graines_43_44.ipynb", "09": "09_qlora_nf4_vs_lora.ipynb",
             "10": "10_evaluation_finale_VERROUILLEE.ipynb", "11": "11_rag_securise_llm_banc_adversarial.ipynb",
             "12": "12_benchmark_efficience_fp16_nf4.ipynb"}


def hashes(d: Path) -> dict[str, str]:
    return {f.relative_to(d).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(d.rglob("*")) if f.is_file()}


def build_project(work: Path) -> Path:
    proj = work / "SentinelRAG-AI"
    for item in ("src", "configs", "notebooks", "data", "requirements-colab-module2.txt"):
        src = ROOT / item
        (shutil.copytree if src.is_dir() else shutil.copyfile)(src, proj / item)
    shutil.copytree(ROOT / "outputs/module1/data", proj / "outputs/module1/data")
    (proj / "outputs/module2/external_eval").mkdir(parents=True)
    shutil.copyfile(ROOT / "outputs/module2/external_eval/external_eval_v1.csv", proj / "outputs/module2/external_eval/external_eval_v1.csv")
    shutil.copytree(PILOT, proj / "outputs/module2/pilot", ignore=shutil.ignore_patterns("*.zip"))
    (proj / NB05_REPORT).parent.mkdir(parents=True)
    shutil.copyfile(ROOT / NB05_REPORT, proj / NB05_REPORT)
    return proj


def run(proj: Path, key: str, tag: str) -> tuple[bool, str]:
    os.environ.update({"SENTINELRAG_ROOT": str(proj), "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1"})
    os.environ.pop("SENTINELRAG_OUTPUT_DIR", None)
    nb = nbformat.read(proj / "notebooks" / NOTEBOOKS[key], as_version=4)
    err = ""
    try:
        NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(proj / "notebooks")}}).execute()
        ok = True
    except CellExecutionError as e:
        ok, err = False, str(e)[-1500:]
    nbformat.write(nb, proj.parent / f"{Path(NOTEBOOKS[key]).stem}_execute_{tag}.ipynb")
    return ok, err


def main() -> None:
    work = Path(sys.argv[1]).resolve()
    only_08_09 = "--08-09" in sys.argv  # 08, 09 puis reprise du 08 seulement (plus court)
    if work == ROOT or ROOT in work.parents:
        raise SystemExit("le dossier de travail doit être hors du projet")
    if work.exists():
        raise SystemExit(f"{work} existe déjà : choisir un dossier neuf")
    real_before = hashes(ROOT / "outputs")
    proj = build_project(work)
    res = {}
    for key in ("08", "09"):
        res[key] = run(proj, key, "1")
        assert res[key][0], f"notebook {key} : {res[key][1]}"
    exp = proj / "outputs/module2/experiments_verification_locale"
    before = hashes(proj / "outputs")
    res["08_reprise"] = run(proj, "08", "2_reprise")
    assert res["08_reprise"][0], res["08_reprise"][1]
    after = hashes(proj / "outputs")
    changed = [k for k, v in before.items() if after.get(k) != v and not k.endswith("registry.jsonl")]
    assert not changed, f"fichiers existants modifiés par la reprise : {changed}"
    added = sorted(set(after) - set(before))
    assert all("run_report_" in a or "comparaison_graines" in a or a.endswith(".zip") for a in added), added
    registry = [json.loads(line) for line in (exp / "registry.jsonl").read_text(encoding="utf-8").splitlines()]
    if not only_08_09 and (proj / "notebooks" / NOTEBOOKS["10"]).exists():
        ok10, err10 = run(proj, "10", "sans_autorisation")
        assert not ok10 and "VERROUILL" in err10.upper(), f"le notebook 10 aurait dû refuser : {err10}"
        res["10_refus"] = (True, "refus attendu sans autorisation")
    for key in () if only_08_09 else ("11", "12"):
        res[key] = run(proj, key, "1")
        assert res[key][0], f"notebook {key} : {res[key][1]}"
    assert hashes(ROOT / "outputs") == real_before, "un fichier du projet réel a changé"
    summary = {"notebooks": {k: v[0] for k, v in res.items()}, "fichiers_ajoutes_par_la_reprise": added,
               "evenements_registre": [(r["evenement"], r["experience"]) for r in registry],
               "experiences": sorted(p.name for p in exp.iterdir() if p.is_dir())}
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    print("SIMULATION NOTEBOOKS 08 À 12 : OK (reprise sans réentraînement ni écrasement ; 10 verrouillé ; projet réel inchangé)")


if __name__ == "__main__":
    main()
