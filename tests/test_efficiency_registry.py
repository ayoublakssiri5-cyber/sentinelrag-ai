"""Registre d'efficience (module 6) : collecte depuis les rapports enregistrés, groupes de comparabilité. CPU, sans calcul."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentinelrag.efficiency.registry import TARGETS, checkpoint_sizes, collect, comparable_groups, status_table  # noqa: E402


class TestRegistry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ms = collect(ROOT)

    def test_lora_gpu_measurements_found_with_sources(self):
        lora = [m for m in self.ms if m.cible == "lora_fp16" and m.metrique == "pic_vram_entrainement"]
        self.assertEqual(len(lora), 3)  # graines 42, 43, 44
        self.assertTrue(all(6.0 < m.valeur < 7.0 and m.unite == "Go" and m.source for m in lora))

    def test_groups_never_mix_platforms(self):
        for g, rows in comparable_groups(self.ms).items():
            plat = {r["groupe"].split(" · ")[0] for r in rows}
            self.assertEqual(len(plat), 1, g)
            self.assertEqual(len({r["unite"] for r in rows if r["metrique"] == rows[0]["metrique"]}), 1)

    def test_status_is_honest_for_unmeasured_targets(self):
        st = {r["cible"]: r for r in status_table(self.ms)}
        self.assertEqual(set(st), set(TARGETS))
        self.assertEqual(st["distilbert"]["statut"], "prepare")  # aucune mesure GPU : notebook 12
        self.assertEqual(st["qlora_nf4"]["statut"], "partiel")   # notebook 09 fait, débit par lot : notebook 12
        self.assertIn("notebook 12", st["qlora_nf4"]["manquant"])

    def test_qlora_training_comparable_with_lora(self):
        grp = "T4 · entraînement LoRA · protocole du pilote (lot 4×2, 82 textes de val)"
        q = [m for m in self.ms if m.cible == "qlora_nf4" and m.metrique == "pic_vram_entrainement"]
        self.assertEqual(len(q), 1)  # graine 42 seulement, sans doublon
        self.assertEqual(q[0].groupe, grp)
        self.assertLess(q[0].valeur, min(m.valeur for m in self.ms if m.cible == "lora_fp16" and m.metrique == "pic_vram_entrainement"))

    def test_checkpoint_sizes_local_only(self):
        ck = checkpoint_sizes(ROOT)
        self.assertTrue(any(c["taille_mo"] is None and "Drive" in c["source"] for c in ck))


if __name__ == "__main__":
    unittest.main()
