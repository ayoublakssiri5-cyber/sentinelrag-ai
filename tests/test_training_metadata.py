"""Tests de la correction des métadonnées d'entraînement (``tools/annotate_training_metadata.py``)."""

import json
import sys
import tempfile
import unittest
import importlib.util
if importlib.util.find_spec("torch") is None:  # environnement léger : distinct d'un échec logiciel
    raise unittest.SkipTest("torch absent : test exécutable seulement avec PyTorch (Colab ou environnement complet)")
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from annotate_training_metadata import NOTE, annotate  # noqa: E402
from sentinelrag.config import load_config  # noqa: E402
from sentinelrag.llm import experiment as X  # noqa: E402

CFG = load_config("module2_llm")


def fake_run(d: Path, lrs: list[float], seed: int = 43) -> Path:
    spec = X.spec_from_config(CFG, "fp16", seed)
    run = d / spec.run_name
    X.freeze_spec(run, spec)
    (run / "step_log.jsonl").write_text("\n".join(json.dumps({"step": i + 1, "lr": lr}) for i, lr in enumerate(lrs)), encoding="utf-8")
    return run


class TestTrainingMetadata(unittest.TestCase):
    def test_effective_training_overrides_config_defaults(self):
        s = X.spec_from_config(CFG, "fp16", 43)
        self.assertEqual(s.training["learning_rate"], 2e-4)  # valeur par défaut, non utilisée
        t = s.tcfg()
        self.assertEqual((t["learning_rate"], t["batch_size"], t["grad_accumulation"], t["epochs"]), (2e-5, 4, 2, 3))

    def test_note_is_written_once_without_touching_spec(self):
        with tempfile.TemporaryDirectory() as d:
            run = fake_run(Path(d), [0.0] + [2e-5] * 173)
            spec_before = (run / "spec.json").read_bytes()
            self.assertIsNotNone(annotate(run))
            rec = json.loads((run / NOTE).read_text(encoding="utf-8"))
            self.assertEqual(rec["champs_trompeurs"]["spec.training.learning_rate"], 2e-4)
            self.assertEqual(rec["entrainement_effectif"]["learning_rate"], 2e-5)
            self.assertTrue(rec["verifications_journal"]["pas_coherents"])
            self.assertIsNone(annotate(run))  # déjà présente : rien n'est réécrit
            self.assertEqual((run / "spec.json").read_bytes(), spec_before)

    def test_contradicting_log_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            run = fake_run(Path(d), [2e-4] * 174)
            with self.assertRaises(RuntimeError):
                annotate(run)
            self.assertFalse((run / NOTE).exists())

    def test_early_stop_allowed_when_not_finished(self):
        with tempfile.TemporaryDirectory() as d:
            run = fake_run(Path(d), [0.0, 1e-6, 2e-6])
            with self.assertRaises(RuntimeError):
                annotate(run, finished=True)
            self.assertIsNotNone(annotate(run, finished=False))


if __name__ == "__main__":
    unittest.main()
