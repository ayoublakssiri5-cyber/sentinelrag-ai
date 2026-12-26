"""Importe une archive téléchargée depuis Colab (notebooks 07 à 12) dans ``outputs/``, sans rien écraser.

L'archive est une donnée non fiable : chaque entrée est contrôlée avant extraction (pas de chemin absolu ni
de ``..``, extensions de résultats seulement : json, jsonl, csv, md, html, npy ; taille totale bornée). Elle
est extraite dans un dossier **neuf** ``outputs/imports_colab/<nom_de_l_archive>/`` puis le journal
d'expériences (``registry.jsonl``) éventuel est résumé.

Usage : ``python tools/import_colab_archive.py <archive.zip> [...]``.
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
DEST_ROOT = ROOT / "outputs" / "imports_colab"
ALLOWED = {".json", ".jsonl", ".csv", ".md", ".html", ".npy"}
MAX_BYTES = 200 * 1024 * 1024


def check_entries(z: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    members, total = [], 0
    for info in z.infolist():
        if info.is_dir():
            continue
        p = PurePosixPath(info.filename)
        if p.is_absolute() or ".." in p.parts or ":" in info.filename or "\\" in info.filename:
            raise ValueError(f"entrée refusée (chemin) : {info.filename}")
        if p.suffix.lower() not in ALLOWED:
            raise ValueError(f"entrée refusée (type) : {info.filename}")
        total += info.file_size
        members.append(info)
    if total > MAX_BYTES:
        raise ValueError(f"archive trop volumineuse une fois décompressée : {total / 1e6:.0f} Mo")
    return members


def import_archive(archive: Path, dest_root: Path = DEST_ROOT) -> Path:
    archive = Path(archive).resolve()
    dest = dest_root / archive.stem
    with zipfile.ZipFile(archive) as z:
        members = check_entries(z)
        dest.mkdir(parents=True, exist_ok=False)
        for info in members:
            target = dest / PurePosixPath(info.filename)
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "xb") as out:
                out.write(src.read())
    return dest


def summarize(dest: Path) -> list[dict]:
    rows = []
    for reg in dest.rglob("registry.jsonl"):
        for line in reg.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("evenement") == "fin_session":
                rows.append({k: r.get(k) for k in ("experience", "session", "termine", "arret", "f1_injection_val", "verdict_stabilite")})
    return rows


def main(paths: list[str]) -> None:
    for p in paths:
        dest = import_archive(Path(p))
        n = sum(1 for f in dest.rglob("*") if f.is_file())
        print(f"importé : {p} -> {dest} ({n} fichiers)")
        for r in summarize(dest):
            print("  ", r)


if __name__ == "__main__":
    main(sys.argv[1:])
