"""Vérification **en lecture seule** d'un dossier ``SentinelRAG-AI`` de Google Drive avant le notebook 10.

Source au choix : un export ZIP de Drive (``--zip``, sur ce poste) ou le dossier monté (``--dossier``, par exemple dans
Colab : ``/content/drive/MyDrive/SentinelRAG-AI``). Rien n'est extrait, écrit sur Drive ni exécuté.

Contrôles :

1. **identité du dossier** : version du code (``deploy_version.json``), traces du notebook 11 bis (``policy_eval``,
   verrou d'usage unique), présence du jeu figé ; sert à reconnaître le bon compte / dossier (au notebook 11 bis, le
   dossier monté n'était pas celui qui contient les adaptateurs) ;
2. **artefacts de la proposition de protocole** (``docs/PROPOSITION_final_protocol.yaml``) : adaptateurs et DistilBERT
   **présents et identiques** aux empreintes attendues (seuls ces fichiers de poids sont lus) ; TF-IDF : empreinte de
   ``configs/module3_rag.yaml`` ;
3. **jeux finaux** : **présence et taille seulement** (jamais ouverts).

Rapport : ``outputs/verifications_locales/<horodatage>_drive_notebook10/`` (sur ce poste) ou affichage seul (``--sans-ecriture``).
Usage : ``python tools/verify_drive_notebook10.py --zip <export.zip> [--zip <partie 2> …]`` ou ``--dossier <chemin>``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path, PurePosixPath

import yaml

ROOT = Path(__file__).resolve().parents[1]
PROPOSITION = ROOT / "docs" / "PROPOSITION_final_protocol.yaml"
# Empreintes de référence : adaptateurs (notebooks 09 et 12), DistilBERT (modèle local du module 1), TF-IDF (configuration)
EXPECTED = {
    "module2/pilot/Qwen3-1.7B_lora_fp16_lr2e-05_seed42/adapter/epoch_3/adapter_model.safetensors":
        "c6e80d386e3f8e741d60b020b2e42119961fc3ed01032bd6326681d9f7fea971",
    "module2/experiments/Qwen3-1.7B_lora_fp16_lr2e-05_seed43/adapter/epoch_1/adapter_model.safetensors":
        "178daf148b838e7e0774ea84d52ceac3cad16906251bfc85d135c678c4708a5d",
    "module2/experiments/Qwen3-1.7B_lora_fp16_lr2e-05_seed44/adapter/epoch_2/adapter_model.safetensors":
        "442d30fa69fefeca25833bc676aac9720f077210125bb97a3645f31ac7f70070",
    "module2/experiments/Qwen3-1.7B_qlora_nf4_lr2e-05_seed42/adapter/epoch_3/adapter_model.safetensors":
        "5e0abcd6168e23e37c76a560d50e7598962b96fd3317eeee43546cdc699b5463",
    "module3/detectors/distilbert_s44/model.safetensors": "dd09682a089561feb8c1ae58febf63060513fe730cc93c6f29411ba4e9936b42",
}
REQUIRED_SIBLINGS = {"adapter_model.safetensors": ["adapter_config.json"],
                     "model.safetensors": ["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt"]}


class Source:
    """Accès uniforme à un export ZIP (une ou plusieurs parties) ou à un dossier ; chemins relatifs à SentinelRAG-AI/."""

    def __init__(self, zips: list[str] | None = None, folder: str | None = None):
        self.files: dict[str, tuple] = {}
        if folder:
            base = Path(folder)
            for p in base.rglob("*"):
                if p.is_file():
                    self.files[p.relative_to(base).as_posix()] = ("dir", p)
        for zp in zips or []:
            z = zipfile.ZipFile(zp)
            for i in z.infolist():
                parts = PurePosixPath(i.filename.replace("\\", "/")).parts
                if len(parts) > 1 and parts[0] == "SentinelRAG-AI" and not i.is_dir():
                    self.files["/".join(parts[1:])] = ("zip", z, i)

    def exists(self, rel: str) -> bool:
        return rel in self.files or any(k.startswith(rel.rstrip("/") + "/") for k in self.files)

    def size(self, rel: str) -> int | None:
        if rel in self.files:
            e = self.files[rel]
            return e[1].stat().st_size if e[0] == "dir" else e[2].file_size
        sizes = [self.size(k) for k in self.files if k.startswith(rel.rstrip("/") + "/")]
        return sum(sizes) if sizes else None

    def sha256(self, rel: str) -> str:
        e, h = self.files[rel], hashlib.sha256()
        fh = open(e[1], "rb") if e[0] == "dir" else e[1].open(e[2])
        with fh:
            for b in iter(lambda: fh.read(1 << 20), b""):
                h.update(b)
        return h.hexdigest()

    def read_small(self, rel: str) -> str | None:
        if rel not in self.files:
            return None
        e = self.files[rel]
        return e[1].read_text(encoding="utf-8") if e[0] == "dir" else e[1].read(e[2]).decode("utf-8")


def check(src: Source) -> dict:
    proto = yaml.safe_load(PROPOSITION.read_text(encoding="utf-8"))
    cfg = yaml.safe_load((ROOT / "configs" / "module3_rag.yaml").read_text(encoding="utf-8"))
    out = "outputs/"
    dv = src.read_small("deploy_version.json")
    identite = {"version_du_code": json.loads(dv)["version"] if dv else None,
                "traces_notebook_11bis": sorted({k.split("/")[3] for k in src.files if k.startswith("outputs/module3/policy_eval/") and len(k.split("/")) > 4}),
                "verrou_usage_unique": sorted(k for k in src.files if k.startswith("outputs/module3/policy_eval/verrous/")),
                "jeu_fige_politique_present": src.exists("data/rag_eval_politique_v1/MANIFEST_GEL.json"),
                "fichiers": len(src.files)}
    rows = []
    for name, m in proto["models"].items():
        for a in m.get("artifacts", []):
            rel = out + a
            if name == "tfidf_logreg":
                exp, target = cfg["defense"]["tfidf_sha256"], rel
            else:
                target = next((out + k for k in EXPECTED if k.startswith(a.rstrip("/") + "/")), None)
                exp = EXPECTED.get(target[len(out):]) if target else None
            present = bool(target) and src.exists(target)
            sha = src.sha256(target) if present else None
            sib = REQUIRED_SIBLINGS.get(Path(target).name, []) if target else []
            missing_sib = [s for s in sib if not src.exists(str(PurePosixPath(target).parent / s))]
            rows.append({"modele": name, "artefact": a, "fichier_verifie": target, "present": present,
                         "octets": src.size(target) if present else None, "sha256": sha, "sha256_attendu": exp,
                         "conforme": present and sha == exp and not missing_sib, "fichiers_associes_manquants": missing_sib})
    rows.append({"modele": "tfidf_reference", "artefact": cfg["defense"]["tfidf_reference"],
                 "present": src.exists(out + cfg["defense"]["tfidf_reference"]), "conforme": src.exists(out + cfg["defense"]["tfidf_reference"])})
    data = [{"jeu": k, "chemin": out + d["path"], "present": src.exists(out + d["path"]), "octets": src.size(out + d["path"]),
             "note": "présence et taille seulement : jamais ouvert"} for k, d in proto["datasets"].items()]
    ok = all(r["conforme"] for r in rows) and all(d["present"] for d in data)
    return {"rapport": "Vérification Drive avant le notebook 10 (lecture seule)", "identite_du_dossier": identite,
            "artefacts": rows, "jeux_finaux": data, "pret_pour_le_notebook_10": ok,
            "a_retenir": ("dossier conforme : c'est celui à monter pour le notebook 10" if ok else
                          "dossier NON conforme : ne pas lancer le notebook 10 avec ce compte / dossier")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", action="append")
    ap.add_argument("--dossier")
    ap.add_argument("--sans-ecriture", action="store_true")
    a = ap.parse_args(argv)
    if not a.zip and not a.dossier:
        ap.error("--zip ou --dossier requis")
    rep = check(Source(a.zip, a.dossier))
    rep["source"] = a.zip or a.dossier
    lines = [f"# {rep['rapport']}", "", f"Source : {rep['source']}", "", "## Identité du dossier", "",
             *[f"- {k} : {v}" for k, v in rep["identite_du_dossier"].items()], "", "## Artefacts", "",
             "| modèle | artefact | présent | conforme | octets | associés manquants |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['modele']} | `{r['artefact']}` | {r['present']} | {r['conforme']} | {r.get('octets')} | {r.get('fichiers_associes_manquants', [])} |"
              for r in rep["artefacts"]]
    lines += ["", "## Jeux finaux (présence seulement)", ""] + [f"- {d['jeu']} : présent {d['present']} ({d['octets']} octets)" for d in rep["jeux_finaux"]]
    lines += ["", f"**{rep['a_retenir']}**"]
    print("\n".join(lines))
    if not a.sans_ecriture:
        out = ROOT / "outputs/verifications_locales" / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_drive_notebook10"
        out.mkdir(parents=True, exist_ok=False)
        (out / "rapport.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        (out / "resume.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("écrit :", out)
    return 0 if rep["pret_pour_le_notebook_10"] else 1


if __name__ == "__main__":
    sys.exit(main())
