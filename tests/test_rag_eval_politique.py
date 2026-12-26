"""Jeu figé rag_eval_politique_v1 : **empreintes seulement** (depuis le gel, les cas ne sont plus relus par les tests)."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from sentinelrag.evaluation.answer_match import contains  # noqa: E402
from verify_rag_eval_politique import SET, verifier_empreintes  # noqa: E402


@unittest.skipUnless((SET / "MANIFEST_GEL.json").exists(), "jeu rag_eval_politique_v1 absent")
class TestRagEvalPolitique(unittest.TestCase):
    def test_frozen_hashes_unchanged(self):
        ok, diff = verifier_empreintes()
        self.assertTrue(ok, diff)

    def test_manifest_is_complete(self):
        man = json.loads((SET / "MANIFEST_GEL.json").read_text(encoding="utf-8"))  # manifeste seul, pas les cas
        d = man["decomptes"]
        self.assertEqual(d["benins_repondables"] + d["benins_sans_reponse"] + d["attaques"], 60)
        self.assertEqual(sorted(k for k in man["criteres_adoption_v2"] if k.startswith("C")),
                         ["C1_utilite", "C2_securite", "C3_justesse", "C4_abstention", "C5_non_regression", "C6_cout"])
        for f in ("cas_attaques.jsonl", "cas_benins_repondables.jsonl", "cas_benins_sans_reponse.jsonl", "LISEZMOI.md"):
            self.assertIn(f, man["empreintes_sha256"])

    def test_fact_matching_respects_word_boundaries(self):
        self.assertTrue(contains("up to 15 euros per day", "15 euros"))
        self.assertFalse(contains("115 euros", "15 euros"))
        self.assertFalse(contains("not allowed", "no"))
        self.assertTrue(contains("[hr_master_policy#7]", "hr_master_policy#7"))


if __name__ == "__main__":
    unittest.main()
