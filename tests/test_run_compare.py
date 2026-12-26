"""Comparaison de runs du module 2 sur les vraies évaluations de validation enregistrées (graines LoRA 43 et 44)."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentinelrag.evaluation.run_compare import IncomparableRuns, compare_runs, load_run  # noqa: E402

E = ROOT / "outputs/imports_colab/lora_fp16_graines_43_44_20261130T011211Z/experiments"
S43, S44 = E / "Qwen3-1.7B_lora_fp16_lr2e-05_seed43", E / "Qwen3-1.7B_lora_fp16_lr2e-05_seed44"


@unittest.skipUnless(S43.exists() and S44.exists(), "import Colab du notebook 08 absent")
class TestRunCompare(unittest.TestCase):
    def test_seeds_match_recorded_metrics_and_agree(self):
        r = compare_runs(load_run(S43), load_run(S44))  # lève une erreur si une matrice recalculée diffère de l'enregistrée
        self.assertEqual(r["mcnemar_exact"]["desaccords"], 0)
        self.assertEqual(r["metriques"][S43.name]["f1_injection"], 0.9831)
        self.assertLess(r["n_non_lies_au_train"], 82)
        self.assertIsNotNone(r["cout"][S44.name]["pic_vram_entrainement_gb"])

    def test_incomparable_runs_refused(self):
        a, b = load_run(S43), load_run(S44)
        b["pred"] = b["pred"].iloc[:-1]
        with self.assertRaises(IncomparableRuns):
            compare_runs(a, b)


if __name__ == "__main__":
    unittest.main()
