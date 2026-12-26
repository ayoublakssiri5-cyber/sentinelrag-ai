"""Vérificateur Drive du notebook 10 (lecture seule) sur un faux dossier : identité, empreintes, fichiers associés,
jeux finaux en présence / taille seulement, verdict non conforme si un artefact manque ou diffère."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import verify_drive_notebook10 as V  # noqa: E402


class TestVerifyDrive(unittest.TestCase):
    def test_fake_folder(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            (d / "deploy_version.json").write_text(json.dumps({"version": "abc"}), encoding="utf-8")
            a = d / "outputs/module2/pilot/Qwen3-1.7B_lora_fp16_lr2e-05_seed42/adapter/epoch_3"
            a.mkdir(parents=True)
            (a / "adapter_model.safetensors").write_bytes(b"faux")  # empreinte différente
            v = d / "outputs/module2/external_eval"
            v.mkdir(parents=True)
            (v / "external_eval_v1.csv").write_text("x", encoding="utf-8")
            rep = V.check(V.Source(folder=str(d)))
            self.assertEqual(rep["identite_du_dossier"]["version_du_code"], "abc")
            s42 = next(r for r in rep["artefacts"] if "seed42" in r["artefact"] and r["modele"] == "lora_fp16")
            self.assertTrue(s42["present"])
            self.assertFalse(s42["conforme"])
            self.assertEqual(s42["fichiers_associes_manquants"], ["adapter_config.json"])
            ext = next(x for x in rep["jeux_finaux"] if x["jeu"] == "external_eval_v1")
            self.assertTrue(ext["present"])
            self.assertEqual(ext["octets"], 1)
            self.assertFalse(rep["pret_pour_le_notebook_10"])


if __name__ == "__main__":
    unittest.main()
