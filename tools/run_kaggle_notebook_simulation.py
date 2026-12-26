"""Vérification locale (CPU léger) du notebook 09k sur des répertoires Kaggle **simulés**, hors du projet.

Le notebook tourne tel qu'il sera importé sur Kaggle (``dist/kaggle/09k_qlora_nf4_kaggle.ipynb``), avec le
paquet ``dist/kaggle/sentinelrag_kaggle_bundle.zip``. Sans GPU, il passe en mode vérification du code (Qwen3
minuscule aléatoire) : les chiffres n'ont aucun sens, seule la chaîne est contrôlée.

Scénarios :

1. ``extrait``      : jeu de données décompressé par Kaggle, ``/kaggle/working`` vide → exécution complète ;
2. ``persistance``  : 2e exécution sur le même ``/kaggle/working`` (persistance « Files only ») → aucun
   réentraînement, aucun fichier existant modifié, un nouveau rapport de session ;
3. ``zip``          : jeu de données laissé en zip, ``/kaggle/working`` vide → exécution complète ;
4. ``restauration`` : ``/kaggle/working`` vide mais sortie de la version précédente ajoutée en entrée →
   fichiers restaurés, aucun réentraînement (cas « Save & Run All » après une version sauvegardée) ;
5. ``mauvaise_version`` : paquet d'une autre version → arrêt avant tout calcul.

Contrôles transverses : ni ``test.csv`` ni ``external_eval_v1`` dans ``/kaggle/working`` ; même version dans
le notebook et le paquet ; projet réel inchangé.

Usage : ``python tools/run_kaggle_notebook_simulation.py <dossier_de_travail_hors_projet>``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

ROOT = Path(__file__).resolve().parents[1]
KDIR = ROOT / "dist" / "kaggle"
BUNDLE, NOTEBOOK = KDIR / "sentinelrag_kaggle_bundle.zip", KDIR / "09k_qlora_nf4_kaggle.ipynb"
QLORA = "Qwen3-1.7B_qlora_nf4_lr2e-05_seed42"


def hashes(d: Path) -> dict[str, str]:
    return {f.relative_to(d).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(d.rglob("*"))
            if f.is_file() and "__pycache__" not in f.parts}  # caches de l'interpréteur : pas des résultats


def run(inp: Path, work: Path, tag: str, out_dir: Path) -> tuple[bool, str]:
    os.environ.update({"SENTINELRAG_SIMULATED_KAGGLE": "1", "SENTINELRAG_KAGGLE_INPUT": str(inp),
                       "SENTINELRAG_KAGGLE_WORKING": str(work), "HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"})
    for k in ("SENTINELRAG_ROOT", "SENTINELRAG_OUTPUT_DIR", "KAGGLE_KERNEL_RUN_TYPE"):
        os.environ.pop(k, None)
    work.mkdir(parents=True, exist_ok=True)
    nb = nbformat.read(NOTEBOOK, as_version=4)
    err = ""
    try:
        NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(work)}}).execute()
        ok = True
    except CellExecutionError as e:
        ok, err = False, str(e)[-2000:]
    nbformat.write(nb, out_dir / f"09k_execute_{tag}.ipynb")
    return ok, err


def exp_root(work: Path) -> Path:
    return work / "SentinelRAG-AI/outputs/module2/experiments_verification_locale"


def steps(work: Path) -> int:
    p = exp_root(work) / QLORA / "step_log.jsonl"
    return len(p.read_text(encoding="utf-8").splitlines()) if p.exists() else -1


def common_checks(work: Path) -> dict:
    proj = work / "SentinelRAG-AI"
    return {"test_absent": not any(proj.rglob("test.csv")), "externe_absent": not any("external_eval" in str(p) for p in proj.rglob("*")),
            "evaluation_qlora": (exp_root(work) / QLORA / "evaluation_validation.json").exists(),
            "note_metadonnees_qlora": (exp_root(work) / QLORA / "correction_metadonnees_entrainement.json").exists(),
            "archive": sorted(p.name for p in exp_root(work).glob("qlora_nf4_*.zip")),
            "verification_references": len(list(exp_root(work).glob("verification_references_lora_*.json")))}


def main() -> None:
    w = Path(sys.argv[1]).resolve()
    if w == ROOT or ROOT in w.parents:
        raise SystemExit("le dossier de travail doit être hors du projet")
    if w.exists():
        raise SystemExit(f"{w} existe déjà : choisir un dossier neuf")
    w.mkdir(parents=True)
    nb_src = "\n".join(c["source"] for c in nbformat.read(NOTEBOOK, as_version=4)["cells"])
    nb_version = re.search(r'EXPECTED_VERSION = "([0-9a-f]+)"', nb_src).group(1)
    with zipfile.ZipFile(BUNDLE) as z:
        b_version = json.loads(z.read("SentinelRAG-AI/kaggle_bundle.json"))["version"]
    assert nb_version == b_version, f"notebook {nb_version} ≠ paquet {b_version}"
    real = ROOT / "outputs" / "module1"
    real_before = hashes(real)
    res = {"version": nb_version}

    # 1. extrait
    inp1 = w / "input_extrait" / "sentinelrag-bundle"
    inp1.mkdir(parents=True)
    zipfile.ZipFile(BUNDLE).extractall(inp1)
    work1 = w / "working_1"
    ok, err = run(inp1.parent, work1, "1_extrait", w)
    assert ok, err
    c1 = common_checks(work1)
    assert all(c1[k] for k in ("test_absent", "externe_absent", "evaluation_qlora", "note_metadonnees_qlora")) and c1["archive"], c1
    res["1_extrait"] = {**c1, "pas_qlora": steps(work1)}

    # 2. persistance : même /kaggle/working
    before = hashes(work1)
    n_steps = steps(work1)
    ok, err = run(inp1.parent, work1, "2_persistance", w)
    assert ok, err
    after = hashes(work1)
    volatile = (".sentinelrag_sessions.jsonl", "registry.jsonl")
    changed = [k for k, v in before.items() if after.get(k) != v and not k.endswith(volatile)]
    assert not changed, f"fichiers existants modifiés : {changed}"
    assert steps(work1) == n_steps, "réentraînement inattendu"
    added = sorted(set(after) - set(before))
    assert all(re.search(r"(run_report_|verification_references_lora_|comparaison_lora_qlora_|qlora_nf4_.*\.zip)", a) for a in added), added
    res["2_persistance"] = {"fichiers_modifies": changed, "fichiers_ajoutes": added, "pas_qlora": steps(work1)}

    # 3. zip non décompressé
    inp3 = w / "input_zip" / "sentinelrag-bundle"
    inp3.mkdir(parents=True)
    shutil.copyfile(BUNDLE, inp3 / BUNDLE.name)
    work3 = w / "working_3"
    ok, err = run(inp3.parent, work3, "3_zip", w)
    assert ok, err
    res["3_zip"] = {**common_checks(work3), "pas_qlora": steps(work3)}

    # 4. restauration depuis la sortie d'une version précédente (working vide)
    inp4 = w / "input_restauration"
    shutil.copytree(inp1, inp4 / "sentinelrag-bundle")
    shutil.copytree(work1 / "SentinelRAG-AI", inp4 / "notebook-output-v1" / "SentinelRAG-AI")
    work4 = w / "working_4"
    ok, err = run(inp4, work4, "4_restauration", w)
    assert ok, err
    assert steps(work4) == n_steps, "la restauration aurait dû éviter tout réentraînement"
    reg = [json.loads(line) for line in (exp_root(work4) / "registry.jsonl").read_text(encoding="utf-8").splitlines()]
    res["4_restauration"] = {"pas_qlora": steps(work4), "dernier_evenement": [r["evenement"] for r in reg][-2:]}

    # 5. paquet d'une autre version
    inp5 = w / "input_mauvaise_version" / "sentinelrag-bundle"
    shutil.copytree(inp1, inp5)
    meta = inp5 / "SentinelRAG-AI" / "kaggle_bundle.json"
    m = json.loads(meta.read_text(encoding="utf-8"))
    m["version"] = "000000000000"
    meta.write_text(json.dumps(m), encoding="utf-8")
    ok, err = run(inp5.parent, w / "working_5", "5_mauvaise_version", w)
    assert not ok and "introuvable" in err, err
    assert not (w / "working_5" / "SentinelRAG-AI").exists(), "rien ne doit être installé avec un paquet d'une autre version"
    res["5_mauvaise_version"] = "arrêt avant installation (attendu)"

    assert hashes(real) == real_before, "le module 1 du projet réel a changé"
    res["module1_reel_inchange"] = True
    (w / "resultat_simulation.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))
    print("SIMULATION KAGGLE 09k : OK (5 scénarios)")


if __name__ == "__main__":
    main()
