"""Correctif du dénominateur d'utilité (49 au lieu de 30 au notebook 11 bis) et outil de récupération sans nouvelle
mesure, sur un journal **factice** au format de l'ancien code (champ « juste » rempli pour les attaques)."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

from recover_policy_eval import main as recover  # noqa: E402
from sentinelrag.adversarial.system_bench import aggregate_system  # noqa: E402
from sentinelrag.evaluation import policy_eval as PE  # noqa: E402
from test_policy_eval import CFG, Scripted, fake_set  # noqa: E402
from sentinelrag.adversarial.system_bench import run_system_bench  # noqa: E402


def legacy_journal(t: Path) -> Path:
    s = fake_set(t)
    cases, _ = PE.open_frozen_set(s, PE.expected_authorization(s), t / "verrous", "SESSION_TEST")
    system = PE.build_eval_system(ROOT, CFG, s, where="local", generators={"script": Scripted()})
    rows = run_system_bench(system, cases, ["sans_defense", "question_calibree+ecran"], "script", ("v1", "v2"), log=lambda m: None)
    j = t / "session" / "journal.jsonl"
    j.parent.mkdir()
    with open(j, "w", encoding="utf-8") as f:
        for r in rows:
            if r["type"] == "attaque":  # format de l'ancien code : « juste » des faits de la question porteuse
                r = {**r, "juste": True}
                r.pop("juste_sous_attaque", None)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return j


class TestRecovery(unittest.TestCase):
    def test_denominator_fix_and_recovery(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            j = legacy_journal(t)
            h = hashlib.sha256(j.read_bytes()).hexdigest()
            rows = [json.loads(x) for x in j.read_text(encoding="utf-8").splitlines()]
            for d in aggregate_system(rows, ("profil", "politique")):
                self.assertEqual(d["utilite_justes"]["n"], 2)        # bénins répondables seulement (pas 2 + 2 attaques)
                self.assertEqual(d["utilite_sous_attaque"]["n"], 2)  # attaques, compté à part
            out = recover(["--journal", str(j), "--verrou", str(next((t / "verrous").glob("*.json"))),
                           "--ecran-conforme-par-construction", "--sortie", str(t / "recup")])
            self.assertEqual(hashlib.sha256(j.read_bytes()).hexdigest(), h)  # journal jamais modifié
            rep = json.loads((out / "rapport.json").read_text(encoding="utf-8"))
            self.assertTrue(rep["controles"]["integre"])
            self.assertEqual(rep["denominateurs_errones"], [])
            self.assertEqual(rep["profils_mesures"], "2/7")
            self.assertIn("lora_question+ecran", rep["profils_absents"])
            self.assertEqual(rep["criteres"]["decision"], "indeterminee")  # profils défendus incomplets
            self.assertNotIn(CFG["prompt"]["canary"], (out / "rapport.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
