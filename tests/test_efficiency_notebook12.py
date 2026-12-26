"""Banc d'efficience du notebook 12 (archive Colab importée) : collecte, cohérence, groupes. CPU, sans calcul."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from efficiency_notebook12 import adapters, collect_notebook12, gpu_pareto, reports, update_status  # noqa: E402
from sentinelrag.efficiency.registry import collect, comparable_groups, status_table  # noqa: E402

SESSION = ROOT / "outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z"


@unittest.skipUnless(SESSION.exists(), "archive du notebook 12 non importée")
class TestNotebook12(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ms = collect_notebook12(ROOT)
        cls.report = json.loads((SESSION / "benchmark_efficience.json").read_text(encoding="utf-8"))

    def test_real_gpu_session_only(self):
        self.assertIn(SESSION / "benchmark_efficience.json", reports(ROOT))
        self.assertFalse(self.report["dry_run"])
        self.assertEqual(self.report["environnement"]["device_name"], "Tesla T4")

    def test_partial_files_equal_report_details(self):
        for name, d in self.report["details"].items():
            self.assertEqual(json.loads((SESSION / f"partiel_{name}.json").read_text(encoding="utf-8")), d, name)

    def test_quality_reproduces_previous_sessions(self):
        q = {m.configuration: m.valeur for m in self.ms if m.metrique == "f1_injection"}
        self.assertEqual(q["lora_fp16_s42"], 0.9831)   # pilote 2026-11-29
        self.assertEqual(q["qlora_nf4_s42"], 0.9667)   # notebook 09
        self.assertEqual(q["qwen_zero_shot_nf4"], 0.0645)  # analyse NF4 du 2026-11-30
        self.assertTrue(self.report["tfidf"]["reference"]["ok"])
        self.assertEqual(self.report["tfidf"]["reference"]["decisions_differentes"], 0)

    def test_adapters_verified(self):
        a = {x["configuration"]: x for x in adapters(ROOT)}
        self.assertTrue(a["lora_fp16_s42"]["ok"] and a["lora_fp16_s42"]["identique_notebook09"])
        self.assertTrue(a["qlora_nf4_s42"]["ok"])
        self.assertIsNone(a["qlora_nf4_s42"]["identique_notebook09"])  # première empreinte : rien à comparer

    def test_tfidf_ram_never_grouped_with_gpu(self):
        for g, rows in comparable_groups(self.ms).items():
            self.assertEqual(len({r["groupe"].split(" · ")[0] for r in rows}), 1, g)
            if any(r["cible"] == "tfidf_logreg" for r in rows) and "qualité" not in g:
                self.assertTrue(g.startswith("CPU Colab"), g)
        self.assertFalse(any(m.cible == "tfidf_logreg" and m.metrique == "vram_apres_chargement" for m in self.ms))

    def test_gpu_pareto_excludes_tfidf(self):
        self.assertNotIn("tfidf_logreg", {x["configuration"] for x in gpu_pareto(ROOT)})

    def test_status_after_notebook12(self):
        ms = collect(ROOT) + self.ms
        st = {r["cible"]: r for r in update_status(status_table(ms), ms, ROOT)}
        self.assertEqual(st["qlora_nf4"]["statut"], "mesure")
        self.assertEqual(st["distilbert"]["statut"], "prepare")  # absent du banc de cette session
        self.assertEqual(st["rag_avec_defense"]["statut"], "partiel")  # LLM réel : notebook 11
        self.assertEqual(st["tfidf_logreg"]["statut"], "mesure")


if __name__ == "__main__":
    unittest.main()
