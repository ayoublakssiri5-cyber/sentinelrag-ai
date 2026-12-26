"""Archive à déposer sur Google Drive pour exécuter les notebooks des modules 2 à 6 dans Colab.

Contenu : code, configs, notebooks (sans sorties), tests, outils, docs, corpus de démonstration du RAG
(``data/``), splits du module 1, modèle TF-IDF du module 1 (0,58 Mo, empreinte vérifiée) et jeu externe figé du module 2. Exclus : tout autre checkpoint, les données
brutes de l'audit externe, les résultats locaux, ``dist/`` et les caches. Le dossier racine de l'archive
est ``SentinelRAG-AI/``, le nom attendu par la cellule de configuration (``MyDrive/SentinelRAG-AI``).

Tout est écrit dans ``dist/colab/`` : l'archive, les notebooks GPU (05, 06, 08 à 12) et le 07 (CPU,
autonome), chacun importable directement dans Colab (*Fichier → Importer un notebook*) ; la 1re cellule des
notebooks GPU décompresse l'archive depuis Drive. ``ORDRE_EXECUTION.md`` (copie de
``docs/ORDRE_EXECUTION_COLAB.md``) donne l'ordre et les ressources.

Usage : ``python tools/build_colab_upload.py`` (paquet historique, inchangé).

**Paquet 11 bis** (``python tools/build_colab_upload.py --package 11bis``, 2026-12-20) : distinct des archives
historiques, écrit dans ``dist/colab_11bis/<version>/`` (jamais écrasé : refus si le dossier existe). Contient le code,
les configurations, ``data/`` (dont le jeu figé ``rag_eval_politique_v1``, empreintes vérifiées avant l'archivage), le
modèle TF-IDF et ses prédictions de validation de référence, le notebook 11 bis. **Exclut** les jeux protégés (splits et
test du module 1, ``external_eval_v1``) et le notebook 10. Écrit aussi ``PACKAGE_MANIFEST.json`` et ``SHA256SUMS.txt``.
"""

import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

import yaml

from deploy_version import deploy_version

ROOT = Path(__file__).resolve().parents[1]
DST = ROOT / "dist" / "colab" / "sentinelrag_colab_upload.zip"
INCLUDE = ["README.md", "requirements.txt", "requirements-colab.txt", "requirements-colab-module2.txt",
           "configs", "src", "notebooks", "tests", "tools", "docs", "data",
           "outputs/module1/data", "outputs/module2/external_eval", "outputs/module2/external_audit/audit_summary.json",
           "outputs/module1/baseline_tfidf_logreg/model.joblib", "outputs/module1/baseline_tfidf_logreg/val_predictions.csv"]
# Seul artefact entraîné autorisé (0,58 Mo, TF-IDF du module 1 : profils « tfidf » et « question_calibree » du notebook 11) ;
# son empreinte est vérifiée ici et avant chargement dans le notebook (configs/module3_rag.yaml → defense.tfidf_sha256).
ALLOWED_MODEL = "outputs/module1/baseline_tfidf_logreg/model.joblib"
COLAB_NOTEBOOKS = ["05_llm_colab_env_check.ipynb", "06_llm_pilot_lora_fp16.ipynb", "08_lora_fp16_graines_43_44.ipynb",
                   "09_qlora_nf4_vs_lora.ipynb", "10_evaluation_finale_VERROUILLEE.ipynb",
                   "11_rag_securise_llm_banc_adversarial.ipynb", "12_benchmark_efficience_fp16_nf4.ipynb"]  # copiés seuls dans dist/colab/
STANDALONE = ["07_audit_checkpoints_drive_cpu.ipynb"]  # autonome (CPU), sans archive
SKIP_PARTS = {"__pycache__", ".ipynb_checkpoints", "checkpoint", "selected_model", "raw"}


INCLUDE_11BIS = ["README.md", "requirements.txt", "requirements-colab.txt", "requirements-colab-module2.txt",
                 "configs", "src", "notebooks", "tests", "tools", "docs", "data",
                 "outputs/module1/baseline_tfidf_logreg/model.joblib", "outputs/module1/baseline_tfidf_logreg/val_predictions.csv"]
NOTEBOOK_11BIS = "11bis_evaluation_systeme_politique_v1_v2.ipynb"
ZIP_11BIS = "sentinelrag_colab_upload_11bis.zip"
PROTECTED_PREFIXES = ("outputs/module1/data/", "outputs/module2/external_eval/", "outputs/module2/external_audit/")
EXCLUDED_NOTEBOOKS = ("10_evaluation_finale_VERROUILLEE.ipynb",)


def build_11bis() -> Path:
    sys.path.insert(0, str(ROOT / "src"))
    from sentinelrag.adversarial.system_bench import _manifest_ok
    from sentinelrag.evaluation.policy_eval import manifest_id

    version = deploy_version()
    out_dir = ROOT / "dist" / "colab_11bis" / version
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} existe déjà : un paquet par version, jamais écrasé")
    frozen = ROOT / "data" / "rag_eval_politique_v1"
    ok, diff = _manifest_ok(frozen)
    assert ok, f"jeu figé modifié : {diff}"
    expected = yaml.safe_load((ROOT / "configs" / "module3_rag.yaml").read_text(encoding="utf-8"))["defense"]["tfidf_sha256"]
    assert hashlib.sha256((ROOT / ALLOWED_MODEL).read_bytes()).hexdigest() == expected, "empreinte du modèle TF-IDF inattendue"
    nb = json.loads((ROOT / "notebooks" / NOTEBOOK_11BIS).read_text(encoding="utf-8"))
    assert not any(c.get("outputs") for c in nb["cells"] if c["cell_type"] == "code"), "notebook 11 bis non vierge"
    assert f'EXPECTED_VERSION = "{version}"' in "".join(nb["cells"][1]["source"]), \
        "notebook 11 bis généré avec un autre code : python tools/build_notebooks_module2.py 11bis"
    files = []
    for item in INCLUDE_11BIS:
        q = ROOT / item
        files += [q] if q.is_file() else sorted(x for x in q.rglob("*") if x.is_file())
    files = [f for f in files if not SKIP_PARTS & set(f.relative_to(ROOT).parts) and f.suffix != ".pyc"
             and f.name not in EXCLUDED_NOTEBOOKS]
    rels = [f.relative_to(ROOT).as_posix() for f in files]
    assert not [r for r in rels if r.startswith(PROTECTED_PREFIXES)], "jeu protégé dans le paquet"
    out_dir.mkdir(parents=True)
    dst = out_dir / ZIP_11BIS
    with zipfile.ZipFile(dst, "x", zipfile.ZIP_DEFLATED) as z:
        for f, r in zip(files, rels):
            z.write(f, "SentinelRAG-AI/" + r)
        z.writestr("SentinelRAG-AI/deploy_version.json", json.dumps({"version": version}))
    with zipfile.ZipFile(dst) as z:
        assert z.testzip() is None
        names = z.namelist()
        frozen_in_zip = {n.split("data/rag_eval_politique_v1/", 1)[1]: hashlib.sha256(z.read(n)).hexdigest()
                         for n in names if "/data/rag_eval_politique_v1/" in n and not n.endswith("MANIFEST_GEL.json")}
    assert not [n for n in names if n.endswith((".safetensors", ".joblib", ".pt", ".bin")) and n != "SentinelRAG-AI/" + ALLOWED_MODEL]
    man = json.loads((frozen / "MANIFEST_GEL.json").read_text(encoding="utf-8"))
    assert frozen_in_zip == man["empreintes_sha256"], "jeu figé de l'archive différent du manifeste"
    shutil.copyfile(ROOT / "notebooks" / NOTEBOOK_11BIS, out_dir / NOTEBOOK_11BIS)
    proc = ROOT / "docs" / "PROCEDURE_NOTEBOOK11BIS.md"
    if proc.exists():
        shutil.copyfile(proc, out_dir / proc.name)
    sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()  # noqa: E731
    pm = {"paquet": "notebook 11 bis (mesure unique v1 / v2)", "version": version, "archive": ZIP_11BIS, "archive_sha256": sha(dst),
          "fichiers": len(names), "jeu_fige_manifest_id": manifest_id(frozen), "notebook": NOTEBOOK_11BIS,
          "notebook_sha256": sha(out_dir / NOTEBOOK_11BIS), "modele_tfidf_sha256": expected,
          "exclus": list(PROTECTED_PREFIXES) + list(EXCLUDED_NOTEBOOKS),
          "rappel": "distinct de dist/colab/ (paquet historique 1e6c29a10434, conservé)"}
    (out_dir / "PACKAGE_MANIFEST.json").write_text(json.dumps(pm, indent=2, ensure_ascii=False), encoding="utf-8")
    sums = [f"{sha(f)}  {f.name}" for f in sorted(out_dir.iterdir()) if f.is_file() and f.name != "SHA256SUMS.txt"]
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"{dst} : {len(names)} fichiers, {dst.stat().st_size / 1e6:.2f} Mo, sha256 {pm['archive_sha256']} | version {version}")
    return out_dir


def main() -> None:
    if "--package" in sys.argv:
        which = sys.argv[sys.argv.index("--package") + 1]
        if which != "11bis":
            raise SystemExit(f"paquet inconnu : {which}")
        build_11bis()
        return
    files = []
    for item in INCLUDE:
        p = ROOT / item
        files += [p] if p.is_file() else sorted(q for q in p.rglob("*") if q.is_file())
    files = [f for f in files if not SKIP_PARTS & set(f.relative_to(ROOT).parts) and f.suffix != ".pyc"]
    version = deploy_version()
    expected = yaml.safe_load((ROOT / "configs" / "module3_rag.yaml").read_text(encoding="utf-8"))["defense"]["tfidf_sha256"]
    assert hashlib.sha256((ROOT / ALLOWED_MODEL).read_bytes()).hexdigest() == expected, "empreinte du modèle TF-IDF inattendue"
    DST.parent.mkdir(parents=True, exist_ok=True)
    for name in STANDALONE:
        shutil.copyfile(ROOT / "notebooks" / name, DST.parent / name)
    shutil.copyfile(ROOT / "docs" / "ORDRE_EXECUTION_COLAB.md", DST.parent / "ORDRE_EXECUTION.md")
    for name in COLAB_NOTEBOOKS:
        nb = json.loads((ROOT / "notebooks" / name).read_text(encoding="utf-8"))
        assert not any(c.get("outputs") for c in nb["cells"] if c["cell_type"] == "code"), f"{name} non vierge"
        assert f'EXPECTED_VERSION = "{version}"' in "".join(nb["cells"][1]["source"]), (
            f"{name} généré avec un autre code : relancer python tools/build_notebooks_module2.py")
        shutil.copyfile(ROOT / "notebooks" / name, DST.parent / name)
    with zipfile.ZipFile(DST, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, "SentinelRAG-AI/" + f.relative_to(ROOT).as_posix())
        z.writestr("SentinelRAG-AI/deploy_version.json", json.dumps({"version": version}))
    with zipfile.ZipFile(DST) as z:
        assert z.testzip() is None
        names = z.namelist()
    assert not [n for n in names if n.endswith((".safetensors", ".joblib", ".pt", ".bin")) and n != "SentinelRAG-AI/" + ALLOWED_MODEL]
    print(f"{DST} : {len(names)} fichiers, {DST.stat().st_size / 1e6:.2f} Mo, "
          f"sha256 {hashlib.sha256(DST.read_bytes()).hexdigest()}")
    print("notebooks seuls :", ", ".join(str(DST.parent / n) for n in COLAB_NOTEBOOKS + STANDALONE), "| version :", version)


if __name__ == "__main__":
    sys.exit(main())
