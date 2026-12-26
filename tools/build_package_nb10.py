"""Paquet Colab **complet** du notebook 10 : code, configurations, notebooks, outils, données de conception, TF-IDF, et
**les artefacts de la proposition de protocole** (LoRA s42 / s43 / s44, QLoRA s42, DistilBERT s44), chaque poids vérifié
par SHA-256 à la source **et** dans l'archive.

- Adaptateurs : copiés **d'archive à archive** depuis un export ZIP de Google Drive (``--source-adaptateurs``, une ou
  plusieurs parties), sans extraction sur disque ; seuls ``adapter_model.safetensors``, ``adapter_config.json`` et
  ``README.md`` du dossier d'époque retenu sont repris.
- DistilBERT : ``outputs/module1/distilbert/selected_model`` (local) placé sous ``outputs/module3/detectors/distilbert_s44``
  (chemin de la proposition de protocole).
- **Exclus** : jeux protégés (``outputs/module1/data``, ``outputs/module2/external_eval``) — ils sont déjà sur Drive et ne
  sont pas relus ; résultats historiques ; ``dist/`` ; caches.
- Sortie : ``dist/colab_nb10/<version>/sentinelrag_colab_upload_nb10.zip`` (+ notebook 10, ``PACKAGE_MANIFEST.json``,
  ``SHA256SUMS.txt``, ``IMPORT_DRIVE.md``) ; **refus** si le dossier existe ou si l'espace disque est insuffisant.
- ``--simulation`` : vérifie toutes les sources et empreintes, estime la taille, n'écrit rien.
- ``--sans-adaptateurs`` (option 2 choisie le 2026-12-20) : adaptateurs **non inclus** (déjà sur le bon Drive, empreintes
  vérifiées dans l'export du 2026-12-20) ; le notebook 10 vérifie leur présence et leurs empreintes sur Drive et reste
  verrouillé si l'un manque (``tools/verify_drive_notebook10.py``).

À l'extraction dans Colab (cellule de configuration du notebook 10), les fichiers de ``outputs/`` **déjà présents** sur
Drive ne sont jamais écrasés ; le code (``src/``, ``configs/``…) est mis à jour ; rien n'est supprimé.
Usage : ``python tools/build_package_nb10.py --source-adaptateurs <export partie 1.zip> [--source-adaptateurs …] [--simulation]``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path, PurePosixPath

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))

from build_colab_upload import ALLOWED_MODEL, SKIP_PARTS  # noqa: E402
from deploy_version import deploy_version  # noqa: E402
from verify_drive_notebook10 import EXPECTED  # noqa: E402

ZIP_NAME = f"sentinelrag_colab_upload_nb10_{deploy_version()}.zip"  # versionné (2026-12-20) : jamais de remplacement sur Drive
NOTEBOOK = "10_evaluation_finale_VERROUILLEE.ipynb"
CODE = ["README.md", "requirements.txt", "requirements-colab.txt", "requirements-colab-module2.txt", "requirements-light.txt",
        "configs", "src", "notebooks", "tests", "tools", "docs", "data",
        "outputs/module1/baseline_tfidf_logreg/model.joblib", "outputs/module1/baseline_tfidf_logreg/val_predictions.csv"]
PROTECTED = ("outputs/module1/data/", "outputs/module2/external_eval/", "outputs/module2/external_audit/")
ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json", "README.md")
DISTILBERT_SRC = ROOT / "outputs/module1/distilbert/selected_model"
DISTILBERT_DST = "outputs/module3/detectors/distilbert_s44"
MARGIN = 200 * 1024 * 1024


def sha(data_iter) -> str:
    h = hashlib.sha256()
    for b in data_iter:
        h.update(b)
    return h.hexdigest()


def file_chunks(path: Path):
    with open(path, "rb") as f:
        yield from iter(lambda: f.read(1 << 20), b"")


def zip_chunks(z: zipfile.ZipFile, info: zipfile.ZipInfo):
    with z.open(info) as f:
        yield from iter(lambda: f.read(1 << 20), b"")


def plan(sources: list[str], with_adapters: bool = True) -> dict:
    """Liste (chemin dans l'archive, origine) et vérifie toutes les empreintes à la source. Aucune écriture."""
    proto = yaml.safe_load((ROOT / "docs/PROPOSITION_final_protocol.yaml").read_text(encoding="utf-8"))
    cfg = yaml.safe_load((ROOT / "configs/module3_rag.yaml").read_text(encoding="utf-8"))
    items, errors = [], []
    files = []
    for item in CODE:
        p = ROOT / item
        files += [p] if p.is_file() else sorted(q for q in p.rglob("*") if q.is_file())
    for f in files:
        rel = f.relative_to(ROOT).as_posix()
        if SKIP_PARTS & set(Path(rel).parts) or f.suffix == ".pyc" or rel.startswith(PROTECTED):
            continue
        items.append({"arc": rel, "local": f, "octets": f.stat().st_size})
    if hashlib.sha256((ROOT / ALLOWED_MODEL).read_bytes()).hexdigest() != cfg["defense"]["tfidf_sha256"]:
        errors.append("TF-IDF : empreinte inattendue")
    # adaptateurs depuis l'export Drive
    members = {}
    for zp in sources:
        z = zipfile.ZipFile(zp)
        for i in z.infolist():
            parts = PurePosixPath(i.filename.replace("\\", "/")).parts
            if len(parts) > 1 and parts[0] == "SentinelRAG-AI" and not i.is_dir():
                members["/".join(parts[1:])] = (z, i)
    adapters = [a for n, m in proto["models"].items() if m.get("type") == "qwen" for a in m.get("artifacts", [])] if with_adapters else []
    verified = {}
    for a in adapters:
        for name in ADAPTER_FILES:
            rel = f"outputs/{a}/{name}"
            if rel not in members:
                if name != "README.md":
                    errors.append(f"absent de l'export : {rel}")
                continue
            z, i = members[rel]
            items.append({"arc": rel, "zip": (z, i), "octets": i.file_size})
            if name == "adapter_model.safetensors":
                got, exp = sha(zip_chunks(z, i)), EXPECTED[f"{a}/{name}"]
                verified[rel] = got
                if got != exp:
                    errors.append(f"empreinte différente : {rel} ({got[:12]}… ≠ {exp[:12]}…)")
    # DistilBERT local → chemin de la proposition
    for f in sorted(DISTILBERT_SRC.iterdir()):
        if f.is_file():
            rel = f"{DISTILBERT_DST}/{f.name}"
            items.append({"arc": rel, "local": f, "octets": f.stat().st_size})
            if f.name == "model.safetensors":
                got = sha(file_chunks(f))
                verified[rel] = got
                if got != EXPECTED[f"module3/detectors/distilbert_s44/{f.name}"]:
                    errors.append("DistilBERT : empreinte différente")
    declared = {f"outputs/{a}" for n, m in proto["models"].items() for a in m.get("artifacts", [])
                if with_adapters or m.get("type") != "qwen"}
    missing = sorted(d for d in declared if not any(it["arc"].startswith(d) for it in items))
    errors += [f"artefact déclaré absent du paquet : {d}" for d in missing]
    return {"items": items, "verifies_source": verified, "erreurs": errors, "octets": sum(it["octets"] for it in items)}


def build(sources: list[str], simulate: bool, with_adapters: bool = True) -> Path | None:
    version = deploy_version()
    nb = json.loads((ROOT / "notebooks" / NOTEBOOK).read_text(encoding="utf-8"))
    src0 = "".join(nb["cells"][1]["source"])
    assert f'EXPECTED_VERSION = "{version}"' in src0, "notebook 10 généré avec un autre code : python tools/build_notebooks_module2.py 10"
    assert ZIP_NAME in src0, "notebook 10 sans le nom d'archive dédié"
    if not with_adapters:
        assert any("verifier_drive(" in "".join(c["source"]) for c in nb["cells"]), "notebook 10 sans vérification des adaptateurs sur Drive"
    p = plan(sources, with_adapters)
    free = shutil.disk_usage(ROOT).free
    print(f"version {version} | {len(p['items'])} fichiers | {p['octets'] / 1e6:.1f} Mo (non compressés) | "
          f"espace libre {free / 1e6:.0f} Mo | erreurs : {p['erreurs'] or 'aucune'}")
    for k, v in p["verifies_source"].items():
        print(f"  source vérifiée {v[:16]}…  {k}")
    if p["erreurs"]:
        raise SystemExit("paquet refusé : " + " ; ".join(p["erreurs"]))
    if simulate:
        print("simulation : aucune écriture")
        return None
    if free < p["octets"] + MARGIN:
        raise SystemExit(f"espace disque insuffisant : {free / 1e6:.0f} Mo libres, ≈ {(p['octets'] + MARGIN) / 1e6:.0f} Mo nécessaires")
    out = ROOT / "dist" / "colab_nb10" / version
    if out.exists():
        raise FileExistsError(f"{out} existe déjà : jamais écrasé")
    out.mkdir(parents=True)
    dst = out / ZIP_NAME
    with zipfile.ZipFile(dst, "x", zipfile.ZIP_DEFLATED) as z:
        for it in p["items"]:
            arc = "SentinelRAG-AI/" + it["arc"]
            if "local" in it:
                z.write(it["local"], arc)
            else:
                sz, si = it["zip"]
                with sz.open(si) as fin, z.open(zipfile.ZipInfo(arc, date_time=si.date_time), "w", force_zip64=True) as fout:
                    shutil.copyfileobj(fin, fout, 1 << 20)
        z.writestr("SentinelRAG-AI/deploy_version.json", json.dumps({"version": version}))
    # contrôle final dans l'archive écrite
    with zipfile.ZipFile(dst) as z:
        assert z.testzip() is None, "archive corrompue"
        names = z.namelist()
        assert not [n for n in names if n.split("SentinelRAG-AI/", 1)[1].startswith(PROTECTED)], "jeu protégé dans l'archive"
        in_zip = {n.split("SentinelRAG-AI/", 1)[1]: sha(zip_chunks(z, z.getinfo(n))) for n in names
                  if n.endswith(("adapter_model.safetensors", "distilbert_s44/model.safetensors"))}
    for rel, h in p["verifies_source"].items():
        assert in_zip.get(rel) == h, f"empreinte différente dans l'archive : {rel}"
    shutil.copyfile(ROOT / "notebooks" / NOTEBOOK, out / NOTEBOOK)
    shutil.copyfile(ROOT / "docs" / "IMPORT_DRIVE_NB10.md", out / "IMPORT_DRIVE.md")
    pm = {"paquet": "notebook 10 (évaluation finale, verrouillée) — complet avec artefacts", "version": version, "archive": ZIP_NAME,
          "archive_octets": dst.stat().st_size, "archive_sha256": sha(file_chunks(dst)), "fichiers": len(names),
          "artefacts_sha256": in_zip, "tfidf_sha256": hashlib.sha256((ROOT / ALLOWED_MODEL).read_bytes()).hexdigest(),
          "exclus": list(PROTECTED) + ["résultats historiques", "dist/"] + ([] if with_adapters else ["adaptateurs LoRA / QLoRA (déjà sur Drive)"]),
          "sources_adaptateurs": sources,
          "adaptateurs_attendus_sur_drive": None if with_adapters else {k: v for k, v in EXPECTED.items() if k.endswith("adapter_model.safetensors")},
          "protocole_final": "configs/final_protocol.yaml inchangé (brouillon) ; proposition : docs/PROPOSITION_final_protocol.yaml"}
    (out / "PACKAGE_MANIFEST.json").write_text(json.dumps(pm, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "SHA256SUMS.txt").write_text("".join(f"{sha(file_chunks(f))}  {f.name}\n" for f in sorted(out.iterdir())
                                                if f.is_file() and f.name != "SHA256SUMS.txt"), encoding="utf-8")
    print(f"écrit : {dst} ({dst.stat().st_size / 1e6:.1f} Mo, sha256 {pm['archive_sha256']})")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-adaptateurs", action="append", default=[])
    ap.add_argument("--sans-adaptateurs", action="store_true")
    ap.add_argument("--simulation", action="store_true")
    a = ap.parse_args(argv)
    if not a.sans_adaptateurs and not a.source_adaptateurs:
        ap.error("--source-adaptateurs requis (ou --sans-adaptateurs)")
    build(a.source_adaptateurs, a.simulation, with_adapters=not a.sans_adaptateurs)


if __name__ == "__main__":
    main()
