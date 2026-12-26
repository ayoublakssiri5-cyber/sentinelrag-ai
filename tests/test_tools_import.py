"""Tests de l'import sûr des archives Colab (``tools/import_colab_archive.py``)."""

import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from import_colab_archive import import_archive, summarize  # noqa: E402


class TestImport(unittest.TestCase):
    def make(self, d: Path, entries: dict) -> Path:
        p = d / "exp_20261201T000000Z.zip"
        with zipfile.ZipFile(p, "w") as z:
            for name, data in entries.items():
                z.writestr(name, data)
        return p

    def test_valid_archive_is_imported_once(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            reg = json.dumps({"evenement": "fin_session", "experience": "x_seed43", "session": "S", "termine": True,
                              "arret": False, "f1_injection_val": 0.98, "verdict_stabilite": "stable"})
            a = self.make(d, {"experiments/registry.jsonl": reg, "experiments/x/run_report_S.json": "{}"})
            dest = import_archive(a, d / "out")
            self.assertEqual(summarize(dest)[0]["experience"], "x_seed43")
            with self.assertRaises(FileExistsError):
                import_archive(a, d / "out")

    def test_dangerous_entries_are_refused(self):
        for bad in ("../evil.json", "/abs.json", "x/model.safetensors", "run.py"):
            with tempfile.TemporaryDirectory() as d:
                a = self.make(Path(d), {bad: "x"})
                with self.assertRaises(ValueError):
                    import_archive(a, Path(d) / "out")
                self.assertFalse((Path(d) / "out").exists())


if __name__ == "__main__":
    unittest.main()
