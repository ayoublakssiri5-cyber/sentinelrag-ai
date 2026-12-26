"""Notebook 11 bis généré (jamais exécuté ici) : syntaxe, version du code, verrou par défaut et ordre des cellules,
archive dédiée, aucun accès aux cas du jeu figé avant le verrou. Contrôle du générateur (faute de syntaxe refusée)."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

NB = ROOT / "notebooks" / "11bis_evaluation_systeme_politique_v1_v2.ipynb"


@unittest.skipUnless(NB.exists(), "notebook 11 bis non généré")
class TestNotebook11bis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nb = json.loads(NB.read_text(encoding="utf-8"))
        cls.code = ["".join(c["source"]) for c in cls.nb["cells"] if c["cell_type"] == "code"]

    def test_clean_and_valid_python(self):
        import ast

        for i, src in enumerate(self.code):
            ast.parse(src, filename=f"cellule {i}")
        self.assertFalse(any(c.get("outputs") for c in self.nb["cells"] if c["cell_type"] == "code"))

    def test_version_and_dedicated_archive(self):
        from deploy_version import deploy_version

        self.assertIn(f'EXPECTED_VERSION = "{deploy_version()}"', self.code[0])
        self.assertIn("sentinelrag_colab_upload_11bis.zip", self.code[0])
        self.assertNotIn("sentinelrag_colab_upload.zip", self.code[0])

    def test_locked_by_default_and_lock_before_models(self):
        lock = next(i for i, s in enumerate(self.code) if "MESURE_JEU_FIGE = False" in s)
        self.assertIn('AUTORISATION = ""', self.code[lock])
        self.assertIn("raise PE.PolicyEvalLocked", self.code[lock])
        first_model = next(i for i, s in enumerate(self.code) if "import torch" in s)
        first_cases = next(i for i, s in enumerate(self.code) if "open_frozen_set" in s)
        self.assertLess(lock, first_model)
        self.assertLess(first_model, first_cases)
        joined = "\n".join(self.code)
        self.assertNotIn("load_politique_cases(", joined)  # seulement via open_frozen_set (verrous)
        self.assertNotIn("autorise=True", joined)
        self.assertIn("raise RuntimeError(\"Pas de GPU", joined)  # jamais de mesure avec le modèle minuscule

    def test_measures_criteria_and_export(self):
        joined = "\n".join(self.code)
        for s in ('("v1", "v2")', "run_system_bench", "adoption_criteria", "fingerprint_ok=ENV_RAG", "export_archive",
                  "journal=RUN_DIR", "assert len(ROWS) == len(CASES) * len(PROFILS) * 2", "flush_and_unmount"):
            self.assertIn(s, joined)


class TestGeneratorSyntaxGuard(unittest.TestCase):
    def test_typo_like_notebook11_is_refused(self):
        from build_notebooks import check_cells

        bad = [{"cell_type": "code", "source": 'with open(RUN_DIR / "banc_echecs.json",x "x", encoding="utf-8") as f:\n    pass\n'}]
        with self.assertRaises(SyntaxError):
            check_cells("test.ipynb", bad)
        check_cells("ok.ipynb", [{"cell_type": "code", "source": "x = 1\n"}])


if __name__ == "__main__":
    unittest.main()
