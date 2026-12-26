"""Préparation du notebook 10 (jamais exécuté ici) : proposition de protocole séparée, notebook régénéré (TF-IDF isolé,
pré-contrôle, jeux finaux lus après la vérification des prédicteurs), protocole original intact. Aucun jeu final lu."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentinelrag.evaluation import final as F  # noqa: E402

ORIG = ROOT / "docs" / "archives" / "final_protocol_brouillon_20261130.yaml"  # brouillon d'origine, conservé
CONF = ROOT / "configs" / "final_protocol.yaml"  # v2 approuvée le 2026-12-20
PROP = ROOT / "docs" / "PROPOSITION_final_protocol.yaml"
NB10 = ROOT / "notebooks" / "10_evaluation_finale_VERROUILLEE.ipynb"


class TestProposal(unittest.TestCase):
    def test_original_untouched(self):
        self.assertEqual(hashlib.sha256(ORIG.read_bytes()).hexdigest(), "6a172562fd65769b42fa9c05d63d02b5854355617b4cf7ebd4b5afd59f5152dd")

    def test_configs_is_approved_v2(self):
        c = yaml.safe_load(CONF.read_text(encoding="utf-8"))
        v2 = yaml.safe_load((ROOT / "docs" / "PROPOSITION_final_protocol_v2.yaml").read_text(encoding="utf-8"))
        self.assertEqual(c["status"], "pret_a_geler")
        self.assertEqual({k: v for k, v in c.items() if k != "status"}, {k: v for k, v in v2.items() if k != "status"})

    def test_only_declared_differences(self):
        o, p = (yaml.safe_load(f.read_text(encoding="utf-8")) for f in (ORIG, PROP))
        self.assertEqual((o["status"], p["status"]), ("brouillon", "proposition"))
        for k in ("datasets", "decision", "costs", "reporting"):
            self.assertEqual(o[k], p[k], k)
        self.assertEqual(set(o["models"]), set(p["models"]))
        changed = {m for m in o["models"] if o["models"][m] != p["models"][m]}
        self.assertEqual(changed, {"distilbert_s44", "lora_fp16", "qlora_nf4"})
        for m in changed:
            self.assertEqual({k: v for k, v in o["models"][m].items() if k not in ("artifacts", "a_completer")},
                             {k: v for k, v in p["models"][m].items() if k != "artifacts"}, m)
        self.assertEqual(len(p["models"]["lora_fp16"]["artifacts"]), 3)

    def test_freeze_would_only_check_presence(self):
        p = yaml.safe_load(PROP.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as t, self.assertRaisesRegex(F.FinalEvalLocked, "statut"):
            F.freeze(p, Path(t), Path(t) / "final")  # statut « proposition » : refusé
        with tempfile.TemporaryDirectory() as t, self.assertRaisesRegex(F.FinalEvalLocked, "introuvables"):
            F.freeze({**p, "status": "pret_a_geler"}, Path(t), Path(t) / "final")  # déclarations complètes ; fichiers absents ici


@unittest.skipUnless(NB10.exists(), "notebook 10 non généré")
class TestNotebook10(unittest.TestCase):
    def test_compat_fixes_and_order(self):
        import ast

        code = ["".join(c["source"]) for c in json.loads(NB10.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
        for s in code:
            ast.parse(s)
        joined = "\n".join(code)
        self.assertIn("load_verified_tfidf(", joined)
        self.assertNotIn("TfidfPredictor(", joined)
        self.assertIn('GELER_PROTOCOLE = False', joined)
        self.assertIn('AUTORISATION = ""', joined)
        pre = next(i for i, s in enumerate(code) if "PRECONTROLE" in s)
        freeze = next(i for i, s in enumerate(code) if "F.freeze(" in s)
        self.assertLess(pre, freeze)
        phase_b = next(s for s in code if "load_verified_tfidf(" in s)
        self.assertLess(phase_b.index("PRED = {}"), phase_b.index("DATASETS = "))  # jeux lus après les prédicteurs
        pre_src = code[pre]
        self.assertIn("verifier_drive(Source(folder=str(PROJECT_ROOT)))", pre_src)  # 4 adaptateurs vérifiés sur Drive
        self.assertIn("raise F.FinalEvalLocked", pre_src)                            # verrouillé si un fichier manque
        self.assertRegex(code[0], r"sentinelrag_colab_upload_nb10_[0-9a-f]{12}\.zip")

    def test_drive_check_locks_when_adapters_missing(self):
        sys.path.insert(0, str(ROOT / "tools"))
        from verify_drive_notebook10 import Source, check

        rep = check(Source(folder=str(ROOT)))  # ce poste : pas d'adaptateurs -> non conforme -> le notebook resterait verrouillé
        self.assertFalse(rep["pret_pour_le_notebook_10"])
        self.assertTrue(any(r["modele"] == "lora_fp16" and not r["present"] for r in rep["artefacts"]))


if __name__ == "__main__":
    unittest.main()


PROP2 = ROOT / "docs" / "PROPOSITION_final_protocol_v2.yaml"


class TestProposalV2(unittest.TestCase):
    def test_v2_differs_from_v1_only_by_decisions(self):
        v1, v2 = (yaml.safe_load(f.read_text(encoding="utf-8")) for f in (PROP, PROP2))
        self.assertEqual(v2["status"], "proposition_v2")
        for k in ("datasets", "decision", "models"):
            self.assertEqual(v1[k], v2[k], k)
        self.assertIn("costs", v1)
        self.assertNotIn("costs", v2)  # latence et coûts hors périmètre
        a = v2["analysis"]
        self.assertEqual((a["primary"]["metric"], a["primary"]["dataset"], a["primary"]["model_a"], a["primary"]["model_b"]),
                         ("f1_injection", "external_eval_v1", "lora_fp16", "distilbert_s44"))
        self.assertIsNone(a["primary"]["success_threshold"])
        for x, y in a["secondary"]:
            self.assertIn(x, v2["models"])
            self.assertIn(y, v2["models"])

    def test_v2_freeze_declarations_complete(self):
        p = yaml.safe_load(PROP2.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as t, self.assertRaisesRegex(F.FinalEvalLocked, "introuvables"):
            F.freeze({**p, "status": "pret_a_geler"}, Path(t), Path(t) / "final")

    def test_seed_keys_as_built_by_notebook10(self):
        p = yaml.safe_load(PROP2.read_text(encoding="utf-8"))
        keys = [f"lora_fp16_{Path(a).parts[-3]}" for a in p["models"]["lora_fp16"]["artifacts"]] + \
               [f"qlora_nf4_{Path(a).parts[-3]}" for a in p["models"]["qlora_nf4"]["artifacts"]] + \
               ["distilbert_s44", "qwen3_zero_shot", "tfidf_logreg"] + [f"qwen3_few_shot_seed{s}" for s in (0, 1, 2)]
        members = lambda m: [k for k in keys if k == m or k.startswith(m + "_")]  # noqa: E731
        self.assertEqual(len(members("lora_fp16")), 3)
        self.assertEqual(members("distilbert_s44"), ["distilbert_s44"])
        self.assertEqual(members("qwen3_zero_shot"), ["qwen3_zero_shot"])
        self.assertEqual(len(set(keys)), len(keys))

    def test_primary_comparison_function(self):
        import numpy as np
        import pandas as pd

        y = np.array([1, 0] * 50)
        mk = lambda d: pd.DataFrame({"id": range(100), "label": y, "decision": d})  # noqa: E731
        r = F.seed_aggregated_comparison({"a": mk(y), "b": mk(y)}, mk(1 - y), n_boot=200)
        self.assertEqual(r["delta_f1"], 1.0)
        self.assertTrue(r["ic_exclut_zero"])
        self.assertIsNone(r["seuil_de_succes"])
        bad = mk(y).assign(label=1 - y)
        with self.assertRaises(ValueError):
            F.seed_aggregated_comparison({"a": bad}, mk(y))

    def test_notebook10_report_uses_primary(self):
        code = "\n".join("".join(c["source"]) for c in json.loads(NB10.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code")
        self.assertIn("F.seed_aggregated_comparison(", code)
        self.assertIn('"analyse_principale": PRIMARY', code)
        self.assertIn('"comparaisons_exploratoires": paired', code)
