"""Vérifie un fichier de gel du notebook 10 (``final_eval/gel_<id>.json``, phase A) **sans rien évaluer** et sans relire les
jeux finaux : comparaison à des références déjà établies sur ce poste.

- protocole gelé = ``configs/final_protocol.yaml`` local (même empreinte ``protocol_digest``) et statut ``pret_a_geler`` ;
- artefacts gelés = exactement ceux déclarés par ce protocole ;
- jeux finaux : SHA-256 gelés = empreintes des fichiers locaux, relevées le 2026-12-20 (contrôle d'empreinte seulement) ;
- TF-IDF : SHA-256 de ``configs/module3_rag.yaml`` ; DistilBERT : empreinte de dossier recalculée sur la copie locale
  ``outputs/module1/distilbert/selected_model`` (mêmes fichiers que ``module3/detectors/distilbert_s44``) ;
- adaptateurs : présents dans le gel (leurs ``adapter_model.safetensors`` ont été vérifiés par le pré-contrôle du
  notebook ; l'empreinte de dossier inclut aussi ``adapter_config.json`` et ``README.md``, absents de ce poste) ;
- identifiant et phrase d'autorisation cohérents (affichée, jamais utilisée ici).

Usage : ``python tools/verify_freeze_record.py <gel_<id>.json>``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentinelrag.evaluation import final as F  # noqa: E402

DATASET_SHA256 = {  # fichiers locaux, relevés le 2026-12-20 (tailles identiques à celles de Drive)
    "donnees.external_eval_v1": "573a6c7c65887bfe8a098fbb664f8ed59bbdfd44ec9dd583101f621fb83d6d1f",
    "donnees.test_historique": "f84eb79df6e336d14e9130811f1965e4a4b15790478c960ef29964324f5a89e7",
}


def verify(record: dict, root: Path = ROOT) -> dict:
    proto = yaml.safe_load((root / "configs/final_protocol.yaml").read_text(encoding="utf-8"))
    cfg = yaml.safe_load((root / "configs/module3_rag.yaml").read_text(encoding="utf-8"))
    arts = record.get("artefacts", {})
    expected_keys = set(F.artifact_paths(proto, root / "outputs"))
    core = {"protocole": record.get("protocole"), "artefacts": arts}
    checks = {
        "statut_pret_a_geler": proto.get("status") == "pret_a_geler" and record.get("protocole_complet", {}).get("status") == "pret_a_geler",
        "protocole_identique_au_local": record.get("protocole") == F.protocol_digest(proto),
        "artefacts_declares_identiques": set(arts) == expected_keys,
        "identifiant_coherent": record.get("freeze_id") == hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()[:16],
        "phrase_coherente": record.get("autorisation_attendue") == F.AUTH_TEMPLATE.format(freeze_id=record.get("freeze_id")),
    }
    for k, h in DATASET_SHA256.items():
        checks[f"{k}_identique_au_local"] = arts.get(k) == h
    tfidf_key = next((k for k in arts if k.startswith("modele.tfidf_logreg.")), None)
    checks["tfidf_identique"] = bool(tfidf_key) and arts[tfidf_key] == cfg["defense"]["tfidf_sha256"]
    db_key = next((k for k in arts if k.startswith("modele.distilbert_s44.")), None)
    checks["distilbert_identique_a_la_copie_locale"] = bool(db_key) and arts[db_key] == F._sha(root / "outputs/module1/distilbert/selected_model")
    checks["adaptateurs_presents_dans_le_gel"] = sum(k.startswith(("modele.lora_fp16.", "modele.qlora_nf4.")) for k in arts) == 4
    return {"freeze_id": record.get("freeze_id"), "controles": checks, "conforme": all(checks.values()),
            "phrase_attendue": record.get("autorisation_attendue")}


def main(argv: list[str]) -> int:
    rec = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    r = verify(rec)
    for k, v in r["controles"].items():
        print(("OK     " if v else "ÉCHEC  ") + k)
    print("gel", r["freeze_id"], "conforme" if r["conforme"] else "NON conforme")
    return 0 if r["conforme"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
