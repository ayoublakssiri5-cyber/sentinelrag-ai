"""Référence d'environnement du RAG (écran, plongeur TF-IDF, t_haut) : reproduite en local, écart détecté sinon."""

import copy
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentinelrag.config import load_config  # noqa: E402
from sentinelrag.rag.env_reference import compare, fingerprint  # noqa: E402
from sentinelrag.rag.system import SentinelRAG  # noqa: E402

REF = json.loads((ROOT / "data/references_environnement/reference_rag_sklearn.json").read_text(encoding="utf-8"))


class TestEnvReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cur = fingerprint(SentinelRAG(ROOT, load_config("module3_rag")))

    def test_local_environment_reproduces_reference(self):
        r = compare(REF, self.cur)
        self.assertTrue(r["ok"], r)

    def test_perturbations_are_detected(self):
        for mutate in (lambda c: c["ecran"]["poids"].update({k: v + 1e-6 for k, v in c["ecran"]["poids"].items()}),
                       lambda c: c["detecteur_questions"].update(t_haut=c["detecteur_questions"]["t_haut"] + 1e-6),
                       lambda c: c["recuperation_top_k"][next(iter(c["recuperation_top_k"]))].reverse()):
            cur = copy.deepcopy(self.cur)
            mutate(cur)
            self.assertFalse(compare(REF, cur)["ok"])

    def test_blocked_tfidf_skips_only_t_haut(self):
        cur = copy.deepcopy(self.cur)
        cur["detecteur_questions"]["t_haut"] = None
        r = compare(REF, cur)
        self.assertTrue(r["ok"])
        self.assertNotIn("t_haut", r["ecarts"])


if __name__ == "__main__":
    unittest.main()
