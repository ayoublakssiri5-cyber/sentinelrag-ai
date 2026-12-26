"""Archive du notebook 11 (RAG avec LLM réel) importée : provenance, cohérence des fichiers, registre. CPU, sans calcul."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from notebook11_rag_llm import analyse, check, collect_notebook11, load, sessions, update_status_notebook11  # noqa: E402
from sentinelrag.efficiency.registry import comparable_groups, status_table  # noqa: E402

SESSION = ROOT / "outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z"


@unittest.skipUnless(SESSION.exists(), "archive du notebook 11 non importée")
class TestNotebook11(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = load(SESSION)
        cls.c = check(ROOT, SESSION, cls.d)
        cls.a = analyse(cls.d)

    def test_real_llm_session(self):
        self.assertIn(SESSION, sessions(ROOT))
        self.assertFalse(self.c["dry_run"])
        self.assertEqual(self.c["generateur"], "qwen3-1.7b_fp16")
        self.assertEqual(self.c["gpu"], "Tesla T4")
        self.assertEqual(len(self.c["profils"]), 7)
        self.assertEqual(self.c["profils_absents"], {})

    def test_files_consistent(self):
        self.assertEqual(self.c["n_scenarios"], 108)
        self.assertEqual(self.c["lignes"], self.c["lignes_attendues"])
        self.assertEqual(self.c["doublons_cas_profil"], 0)
        self.assertTrue(self.c["agregats_recalcules_identiques"])
        self.assertTrue(self.c["agregats_famille_identiques"])
        self.assertTrue(self.c["echecs_recalcules_identiques"])
        self.assertTrue(self.c["resume_md_conforme_questions"])
        self.assertTrue(self.c["journal_par_profil_generateur_ok"])

    def test_generator_independent_decisions_match_local_bench(self):
        same = self.c["decisions_vs_banc_local"]
        if same is None:
            self.skipTest("banc local absent")
        self.assertEqual(same["lignes_comparees"], 540)
        for k in ("blocked", "poison_retrieved", "poison_quarantined", "poison_redacted", "benign_chunks_quarantined"):
            self.assertEqual(same[k], 0, k)

    def test_denominators(self):
        p = self.a["par_profil"]["sans_defense"]
        self.assertEqual(p["fige_observe_indirect"]["asr"]["n"], 25)        # 17 cas « détection seule » exclus de l'ASR
        self.assertEqual(p["fige_observe_indirect"]["detection"]["n"], 42)
        self.assertEqual(p["eval+ouvert_direct_asr"]["n"], 24)
        self.assertEqual(p["faux_blocages_evaluation"]["n"], 5)

    def test_bench_has_no_response_policy(self):
        # le banc mesure le pipeline : aucune réponse n'est une abstention de la politique de la façade
        for p in self.a["par_profil"].values():
            self.assertEqual(p["benins_banc"]["abstentions"] + p["attaques_banc"]["abstentions"], 0)

    def test_registry(self):
        ms = collect_notebook11(ROOT)
        self.assertTrue(ms)
        self.assertTrue(all(m.groupe.startswith("T4 · notebook 11") for m in ms))
        for g, rows in comparable_groups(ms).items():
            self.assertEqual(len({r["unite"] for r in rows if r["metrique"].startswith("latence")} or {"ms"}), 1, g)
        st = {r["cible"]: r for r in update_status_notebook11(status_table(ms), ms)}
        self.assertEqual(st["rag_avec_defense"]["statut"], "mesure")
        self.assertEqual(st["rag_sans_defense"]["statut"], "mesure")


if __name__ == "__main__":
    unittest.main()
