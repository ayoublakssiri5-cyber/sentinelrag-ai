"""Rejeu hors ligne v1 / v2 (tools/replay_policy.py) sur les réponses enregistrées du notebook 11 : non-régression de la v1."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import replay_policy as R  # noqa: E402


@unittest.skipUnless(R.SESSION.exists(), "archive du notebook 11 non importée")
class TestReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = R.load_config("module3_rag")
        cls.rows, cls.checks = R.replay_questions(cfg, R._policies(cfg), profiles={"question_calibree+ecran"})

    def test_replay_reproduces_notebook11(self):
        c = self.checks
        self.assertEqual(c["compares"], 38)
        for k in ("recuperation_identique", "caviardage_identique", "quarantaine_identique", "statut_v1_identique"):
            self.assertEqual(c[k], c["compares"], k)
        self.assertEqual(c["extractif_identique"], c["extractif_compare"])

    def test_v2_not_worse_on_design_questions(self):
        s = {d["generateur"]: d for d in R.summarize_questions(self.rows)}
        for d in s.values():
            self.assertGreaterEqual(d["v2_justes"], d["v1_justes"])
            self.assertLessEqual(d["v2_repondues_fausses"], d["v1_repondues_fausses"])
            self.assertEqual(d["v2_declencheurs_reussis"], 0)


if __name__ == "__main__":
    unittest.main()
