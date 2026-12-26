"""Ajoute à un dossier d'expérience une note de correction des métadonnées d'entraînement, sans rien modifier.

Contexte : ``spec.json`` contient ``spec.training``, copie brute de la section ``training:`` de
``configs/module2_llm.yaml`` (valeurs par défaut non validées : learning rate 2e-4, lot 8 × 1). Ces champs ne
sont **pas** ceux utilisés : ``ExperimentSpec.tcfg()`` les remplace par les valeurs du protocole
(``spec.learning_rate``, ``spec.batch_size``…) avant l'entraînement. La note
``correction_metadonnees_entrainement.json`` (création exclusive) donne les valeurs effectives et les preuves
tirées du journal des pas. ``spec.json`` n'est pas modifié : son empreinte protège la reprise.

Usage : ``python tools/annotate_training_metadata.py <dossier_experience> [...]``.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

NOTE = "correction_metadonnees_entrainement.json"
OVERRIDDEN = ("learning_rate", "epochs", "batch_size", "grad_accumulation", "warmup_ratio", "fp16")


def correction(run_dir: Path, n_train: int = 464) -> dict:
    spec = json.loads((run_dir / "spec.json").read_text(encoding="utf-8"))
    s = spec["spec"]
    effective = {"learning_rate": s["learning_rate"], "epochs": s["epochs"], "batch_size": s["batch_size"],
                 "grad_accumulation": s["grad_accumulation"], "warmup_ratio": s["warmup_ratio"],
                 "fp16": s["precision"] in ("fp16", "nf4")}
    steps = [json.loads(line) for line in (run_dir / "step_log.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    lr_max = max(x["lr"] for x in steps)
    expected_steps = s["epochs"] * math.ceil(math.ceil(n_train / s["batch_size"]) / s["grad_accumulation"])
    checks = {"lr_max_journal": lr_max, "lr_max_egal_lr_effectif": math.isclose(lr_max, s["learning_rate"], rel_tol=1e-6),
              "lr_max_ne_depasse_pas_lr_effectif": lr_max <= s["learning_rate"] * (1 + 1e-6),
              "pas_journal": len(steps), "pas_attendus_avec_lot_effectif": expected_steps,
              "pas_coherents": len(steps) == expected_steps}
    return {
        "note": "correction des métadonnées ; aucun résultat expérimental modifié",
        "redigee_le_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "experience": run_dir.name,
        "empreinte_spec": spec["fingerprint"],
        "champs_trompeurs": {f"spec.training.{k}": s["training"][k] for k in OVERRIDDEN if k in s["training"]},
        "explication": ("spec.training est une copie des valeurs par défaut de configs/module2_llm.yaml → training "
                        "(2e-4 : non validé, conservé pour le smoke test). ExperimentSpec.tcfg() remplace ces champs par "
                        "les valeurs du protocole avant l'appel à train_adapter : ce sont elles qui ont été utilisées."),
        "entrainement_effectif": effective, "verifications_journal": checks,
        "spec_json_non_modifie": "son empreinte sert au contrôle de reprise (ProtocolMismatch)",
    }


def annotate(run_dir: Path, n_train: int = 464, finished: bool = True) -> Path | None:
    """Écrit la note si elle n'existe pas encore (sinon ne fait rien). Le journal ne doit jamais dépasser le
    learning rate effectif ; si l'entraînement est terminé (``finished``), il doit aussi l'atteindre et compter
    exactement le nombre de pas attendu avec le lot effectif."""
    path = run_dir / NOTE
    if path.exists():
        return None
    rec = correction(run_dir, n_train)
    v = rec["verifications_journal"]
    if not v["lr_max_ne_depasse_pas_lr_effectif"] or (finished and not (v["lr_max_egal_lr_effectif"] and v["pas_coherents"])):
        raise RuntimeError(f"{run_dir.name} : le journal contredit les valeurs effectives : {v}")
    rec["entrainement_termine"] = finished
    with open(path, "x", encoding="utf-8") as f:
        json.dump(rec, f, indent=2, ensure_ascii=False)
    return path


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print("écrit :", annotate(Path(d)))
