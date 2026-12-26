"""Vérification légère de l'intégrité du projet (aucun calcul, aucun modèle chargé).

Contrôles : chemins des configurations du module 3 ; jeux figés (empreintes de ``MANIFEST_GEL.json``) ; résultats du
module 1 (90 fichiers) ; cohérence version notebook ↔ paquet dans ``dist/kaggle`` ; références ``outputs/…`` et
``data/…`` citées entre accents graves dans ``docs/*.md`` et ``README.md`` (chemins existants). Code de sortie 1 si
une erreur est trouvée. Usage : ``python tools/check_project.py``.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentinelrag.config import load_config  # noqa: E402

_REF = re.compile(r"`((?:outputs|data)/[^`*<>{}|\s]+?)/?`")
_SECRETS = {"clé API Google": re.compile(r"AIza[0-9A-Za-z_\-]{35}"), "jeton Hugging Face": re.compile(r"hf_[A-Za-z0-9]{30,}"),
            "clé d'API LLM": re.compile(r"sk-(?:ant-)?[A-Za-z0-9_\-]{20,}"), "jeton GitHub": re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
            "clé privée": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")}
_SCANNED = ("src", "tools", "app", "configs", "docs", "tests", "notebooks", "data", "dist")
_TEXT_EXT = {".py", ".md", ".yaml", ".yml", ".json", ".jsonl", ".txt", ".ipynb", ".html", ".csv", ".cfg", ".toml"}


def scan_secrets(root: Path) -> list[str]:
    """Motifs de secrets dans les fichiers texte du projet (hors outputs/ : résultats volumineux, sans configuration)."""
    hits = []
    for top in _SCANNED:
        for f in (root / top).rglob("*"):
            if f.is_file() and f.suffix.lower() in _TEXT_EXT and f.stat().st_size < 5_000_000:
                text = f.read_text(encoding="utf-8", errors="ignore")
                hits += [f"{f.relative_to(root).as_posix()} : {name}" for name, rx in _SECRETS.items() if rx.search(text)]
    return hits


def check(root: Path = ROOT) -> dict[str, list[str]]:
    errors, warnings, ok = [], [], []
    cfg = load_config("module3_rag")
    for key, rel in (("corpus", cfg["corpus"]["directory"]), ("questions", cfg["corpus"]["questions"]),
                     ("design", cfg["document_screen"]["design_dir"]), ("eval_v2", cfg["document_screen"]["evaluation_v2_dir"]),
                     ("eval_v3", cfg["document_screen"].get("evaluation_v3_dir", "data/rag_eval_v3"))):
        (ok if (root / rel).exists() else errors).append(f"config module3 {key} : {rel}")
    for name in ("rag_eval_v2", "rag_eval_v3", "rag_eval_politique_v1"):  # politique_v1 : figé le 2026-12-20, mesure unique
        d = root / "data" / name
        man = json.loads((d / "MANIFEST_GEL.json").read_text(encoding="utf-8"))
        now = {q.relative_to(d).as_posix(): hashlib.sha256(q.read_bytes()).hexdigest()
               for q in sorted(d.rglob("*")) if q.is_file() and q.name != "MANIFEST_GEL.json"}
        (ok if now == man["empreintes_sha256"] else errors).append(f"jeu figé {name} intact")
    n1 = sum(1 for p in (root / "outputs/module1").rglob("*") if p.is_file())
    (ok if n1 == 90 else errors).append(f"outputs/module1 : {n1} fichiers (attendu 90)")
    nb, bundle = root / "dist/kaggle/09k_qlora_nf4_kaggle.ipynb", root / "dist/kaggle/sentinelrag_kaggle_bundle.zip"
    if nb.exists() and bundle.exists():
        v_nb = re.search(r'EXPECTED_VERSION = \\"([0-9a-f]+)', nb.read_text(encoding="utf-8")).group(1)
        v_b = json.loads(zipfile.ZipFile(bundle).read("SentinelRAG-AI/kaggle_bundle.json"))["version"]
        (ok if v_nb == v_b else errors).append(f"dist/kaggle : notebook {v_nb} / paquet {v_b}")
    for pkg in sorted((root / "dist" / "colab_11bis").glob("*/PACKAGE_MANIFEST.json")):  # paquets 11 bis (un par version)
        d, pm = pkg.parent, json.loads(pkg.read_text(encoding="utf-8"))
        sums = dict(reversed(line.split("  ", 1)) for line in (d / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() if line)
        bad = [n for n, h in sums.items() if hashlib.sha256((d / n).read_bytes()).hexdigest() != h]
        with zipfile.ZipFile(d / pm["archive"]) as z:
            v_zip = json.loads(z.read("SentinelRAG-AI/deploy_version.json"))["version"]
            protected = [n for n in z.namelist() if "/outputs/module1/data/" in n or "/outputs/module2/external_eval/" in n]
        v_nb = re.search(r'EXPECTED_VERSION = \\"([0-9a-f]+)', (d / pm["notebook"]).read_text(encoding="utf-8")).group(1)
        coherent = not bad and not protected and v_zip == v_nb == pm["version"] == d.name
        (ok if coherent else errors).append(f"dist/colab_11bis/{d.name} : empreintes {'conformes' if not bad else bad}, "
                                            f"notebook {v_nb} / archive {v_zip}, jeux protégés exclus : {not protected}")
    for doc in sorted((root / "docs").glob("*.md")) + [root / "README.md"]:
        for ref in sorted(set(_REF.findall(doc.read_text(encoding="utf-8")))):
            if "…" in ref or "*" in ref or "<" in ref:
                continue
            target = root / ref.rstrip(".,;:")
            if not target.exists() and not any(root.glob(ref.rstrip(".,;:") + "*")):
                warnings.append(f"{doc.name} : référence introuvable `{ref}`")
    secrets = scan_secrets(root)
    (errors.extend(f"secret potentiel : {s}" for s in secrets) if secrets else ok.append("aucun secret détecté (src, tools, app, configs, docs, tests, notebooks, data, dist)"))
    return {"erreurs": errors, "avertissements": warnings, "ok": ok}


def main() -> int:
    r = check()
    for k in ("ok", "avertissements", "erreurs"):
        print(f"== {k} ({len(r[k])})")
        for line in r[k]:
            print("  -", line)
    return 1 if r["erreurs"] else 0


if __name__ == "__main__":
    sys.exit(main())
