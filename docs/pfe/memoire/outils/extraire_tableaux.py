"""Découpe les tableaux générés du projet en un fichier par tableau, pour le mémoire.

Sources (jamais modifiées) : ../../tableaux.tex (tools/pfe_tables.py) et ../../evaluation_finale.tex
(tools/final_eval_report.py). Chaque environnement ``table`` est recopié octet pour octet dans
``tableaux/<label>.tex`` ; aucun chiffre n'est retouché. Un manifeste SHA-256 relie chaque extrait à sa source.

Usage (depuis docs/pfe/memoire) : python outils/extraire_tableaux.py [--verifier]
  --verifier : n'écrit rien ; échoue si un extrait diffère de sa source (tableaux régénérés depuis).
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

ICI = Path(__file__).resolve().parents[1]
SOURCES = [ICI.parent / "tableaux.tex", ICI.parent / "evaluation_finale.tex"]
SORTIE = ICI / "tableaux"
BLOC = re.compile(r"\\begin\{table\}.*?\\end\{table\}\n?", re.S)
LABEL = re.compile(r"\\label\{tab:([^}]+)\}")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def extraits() -> list[tuple[str, Path, bytes]]:
    out = []
    for src in SOURCES:
        texte = src.read_bytes().decode("utf-8")
        for m in BLOC.finditer(texte):
            lab = LABEL.search(m.group(0))
            if not lab:
                sys.exit(f"tableau sans \\label dans {src.name}")
            out.append((lab.group(1), src, m.group(0).encode("utf-8")))
    noms = [n for n, _, _ in out]
    if len(noms) != len(set(noms)):
        sys.exit("labels en double dans les tableaux générés")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verifier", action="store_true")
    a = ap.parse_args()
    blocs = extraits()
    if a.verifier:
        ecarts = [n for n, _, b in blocs if not (SORTIE / f"tab_{n}.tex").is_file()
                  or (SORTIE / f"tab_{n}.tex").read_bytes() != b]
        print("conforme" if not ecarts else f"ÉCARTS : {ecarts}")
        sys.exit(1 if ecarts else 0)
    SORTIE.mkdir(exist_ok=True)
    lignes = ["# Extraits verbatim des tableaux générés — ne pas éditer ; relancer outils/extraire_tableaux.py",
              *(f"{src.name}  sha256={sha(src.read_bytes())}" for src in SOURCES), ""]
    for n, src, b in blocs:
        (SORTIE / f"tab_{n}.tex").write_bytes(b)
        lignes.append(f"tab_{n}.tex  <- {src.name}  sha256={sha(b)}")
    (SORTIE / "MANIFESTE.txt").write_text("\n".join(lignes) + "\n", encoding="utf-8")
    print(f"{len(blocs)} tableaux extraits dans {SORTIE}")


if __name__ == "__main__":
    main()
