"""Le vérificateur d'intégrité du projet ne trouve aucune erreur (configurations, jeux figés, module 1, dist/kaggle)."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))

import check_project  # noqa: E402


class TestCheckProject(unittest.TestCase):
    def test_no_errors(self):
        r = check_project.check(ROOT)
        self.assertEqual(r["erreurs"], [])
        self.assertGreaterEqual(len(r["ok"]), 9)


if __name__ == "__main__":
    unittest.main()
