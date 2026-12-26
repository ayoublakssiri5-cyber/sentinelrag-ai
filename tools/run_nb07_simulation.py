"""Exécute le notebook 07 sur un Google Drive **simulé**, pour vérifier son fonctionnement hors Colab.

Le Drive simulé est construit dans ``<dossier_de_travail>`` (jamais dans le projet) :

- copies des fichiers protégés et des résultats téléchargés du pilote (octets identiques) ;
- adaptateurs **synthétiques** aux formes réelles de Qwen3-1.7B (28 couches, r = 16, 17 432 576 paramètres) :
  ce ne sont pas les poids du pilote, seulement de quoi exercer les contrôles.

Scénarios : ``conforme`` (NF4 absent : avertissement attendu, aucune inférence) et ``corrompu`` (fichier
tronqué + ``last.old`` : verdict NON CONFORME attendu). Dans les deux cas, les SHA-256 de tous les fichiers
du Drive simulé sont comparés avant et après : seul le nouveau dossier ``verifications/audit_<session>/``
peut apparaître.

Usage : ``python tools/run_nb07_simulation.py <dossier_de_travail>``.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import nbformat
import torch
from nbclient import NotebookClient
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from notebook07_audit import NB07_NAME, PILOT_LOCAL, build_reference  # noqa: E402

HIDDEN, INTER, KV = 2048, 6144, 1024  # Qwen3-1.7B
SHAPES = {"q_proj": (HIDDEN, HIDDEN), "k_proj": (HIDDEN, KV), "v_proj": (HIDDEN, KV), "o_proj": (HIDDEN, HIDDEN),
          "gate_proj": (HIDDEN, INTER), "up_proj": (HIDDEN, INTER), "down_proj": (INTER, HIDDEN)}


def adapter(seed: int, ref: dict) -> dict:
    g = torch.Generator().manual_seed(seed)
    r, t = ref["lora"]["r"], {}
    for layer in range(ref["n_layers"]):
        for mod, (fan_in, fan_out) in SHAPES.items():
            part = "mlp" if mod in ("gate_proj", "up_proj", "down_proj") else "self_attn"
            k = f"base_model.model.model.layers.{layer}.{part}.{mod}"
            t[f"{k}.lora_A.weight"] = torch.randn(r, fan_in, generator=g) * 0.01
            t[f"{k}.lora_B.weight"] = torch.randn(fan_out, r, generator=g) * 0.01
    assert sum(v.numel() for v in t.values()) == ref["trainable_parameters"]
    return t


def build_drive(work: Path, ref: dict) -> Path:
    drive = work / "MyDrive"
    proj = drive / "SentinelRAG-AI"
    for rel in ref["protected_hashes"]:  # copie octet à octet (le test n'est pas lu, seulement copié)
        (proj / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, proj / rel)
    pilot_root = proj / "outputs" / "module2" / "pilot"
    shutil.copytree(PILOT_LOCAL, pilot_root)
    adapter_dir = pilot_root / ref["run_name"] / "adapter"
    cfg = {"r": ref["lora"]["r"], "lora_alpha": ref["lora"]["alpha"], "lora_dropout": ref["lora"]["dropout"],
           "target_modules": ref["lora"]["target_modules"], "base_model_name_or_path": ref["model_name"],
           "revision": None, "peft_type": "LORA"}
    tr = ref["training"]
    for e in range(1, tr["epochs"] + 1):
        d = adapter_dir / f"epoch_{e}"
        d.mkdir(parents=True)
        save_file(adapter(e, ref), str(d / "adapter_model.safetensors"))
        (d / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (d / "README.md").write_text("---\nlibrary_name: peft\n---\n", encoding="utf-8")
    shutil.copytree(adapter_dir / f"epoch_{tr['epochs']}", adapter_dir / "last")
    (adapter_dir / "last" / "README.md").write_text("---\nlibrary_name: peft\nbase_model: x\n---\n", encoding="utf-8")
    torch.save({"epoch": tr["epochs"], "global_step": tr["global_step"], "skipped_steps": tr["skipped_steps"],
                "finished": True, "history": tr["history"], "train_time_s": 1.0, "optimizer": {"state": {}},
                "scheduler": {}, "scaler": {}, "loader_rng": torch.zeros(4, dtype=torch.uint8), "rng": {}},
               adapter_dir / "last" / "training_state.pt")
    (adapter_dir / "last" / "progress.json").write_text(json.dumps(
        {"epoch": tr["epochs"], "global_step": tr["global_step"], "finished": True}), encoding="utf-8")
    return drive


def synthetic_nf4(ref: dict, base: Path) -> None:
    """``.npy`` fp16 (copie exacte des log-probabilités du CSV zero-shot) et NF4 **synthétique** construit
    pour reproduire l'accord et le décalage moyen du rapport : sert seulement à exercer la chaîne."""
    import numpy as np
    import pandas as pd

    fp = pd.read_csv(base / "val_predictions_zero_shot.csv")[["logp_benign", "logp_injection"]].to_numpy()
    m0 = fp[:, 1] - fp[:, 0]
    pos = np.flatnonzero(m0 >= 0)
    n_flip = ref["nf4_reference"]["flips_injection_to_benign"]
    flip, keep = pos[:n_flip], pos[n_flip:]
    shift = np.zeros(len(fp))
    shift[flip] = -1.0 - m0[flip]
    rest = np.setdiff1d(np.arange(len(fp)), np.concatenate([flip, keep]))
    shift[rest] = (len(fp) * ref["nf4_reference"]["margin_shift_mean"] - shift[flip].sum()) / len(rest)
    nf4 = fp.copy()
    nf4[:, 1] += shift
    np.save(base / ref["nf4_files"]["fp16"], fp)
    np.save(base / ref["nf4_files"]["nf4"], nf4)


def hashes(d: Path) -> dict[str, str]:
    return {f.relative_to(d).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(d.rglob("*")) if f.is_file()}


def run(drive: Path, out_nb: Path) -> dict:
    os.environ.update({"SENTINELRAG_DRIVE_ROOT": str(drive), "SENTINELRAG_SIMULATED_COLAB": "1", "PYTHONIOENCODING": "utf-8"})
    nb = nbformat.read(ROOT / "notebooks" / NB07_NAME, as_version=4)
    try:
        NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(drive.parent)}}).execute()
    finally:
        nbformat.write(nb, out_nb)
    audits = sorted((drive / "SentinelRAG-AI/outputs/module2/pilot/verifications").glob("audit_*/checkpoint_audit.json"))
    return json.loads(audits[-1].read_text(encoding="utf-8"))


def scenario(work: Path, ref: dict, name: str) -> dict:
    w = work / name
    if w.exists():
        raise FileExistsError(f"{w} existe déjà : choisir un autre dossier de travail")
    drive = build_drive(w, ref)
    adapter_dir = drive / "SentinelRAG-AI/outputs/module2/pilot" / ref["run_name"] / "adapter"
    if name == "corrompu":
        p = adapter_dir / "epoch_2" / "adapter_model.safetensors"
        p.write_bytes(p.read_bytes()[:-1000])
        (adapter_dir / "last.old").mkdir()
    if name == "nf4_present":
        synthetic_nf4(ref, drive / "SentinelRAG-AI/outputs/module2/pilot" / ref["baselines_dir"])
    before = hashes(drive)
    rep = run(drive, w / f"07_executed_{name}.ipynb")
    after = hashes(drive)
    new = sorted(set(after) - set(before))
    res = {"scenario": name, "verdict": rep["verdict"],
           "non_ok": [(c["id"], c["statut"]) for c in rep["checks"] if c["statut"] != "ok"],
           "non_destructif_notebook": rep["non_destructif"]["ok"],
           "fichiers_existants_inchanges": all(after.get(k) == v for k, v in before.items()),
           "nouveaux_fichiers_hors_verifications": [f for f in new if "/verifications/audit_" not in f],
           "nouveaux_fichiers": new}
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return res


def main() -> None:
    work = Path(sys.argv[1]).resolve()
    if work == ROOT or ROOT in work.parents:
        raise SystemExit("le dossier de travail doit être hors du projet")
    ref = build_reference()
    ok = scenario(work, ref, "conforme")
    bad = scenario(work, ref, "corrompu")
    assert ok["verdict"] == "CONFORME AVEC AVERTISSEMENTS", ok
    assert ok["non_ok"] == [("nf4.fichiers_presents", "avertissement")], ok["non_ok"]
    assert bad["verdict"] == "NON CONFORME"
    assert ("epoch_2.entete_safetensors", "échec") in bad["non_ok"] and ("reprise.fichiers_temporaires", "avertissement") in bad["non_ok"]
    nf4 = scenario(work, ref, "nf4_present")
    assert nf4["verdict"] == "CONFORME" and not nf4["non_ok"], nf4["non_ok"]
    for r in (ok, bad, nf4):
        assert r["non_destructif_notebook"] and r["fichiers_existants_inchanges"] and not r["nouveaux_fichiers_hors_verifications"]
    # chaîne complète : archive du notebook 07 décompressée, puis analyse NF4 locale (sorties hors projet)
    import zipfile

    import analyse_nf4_local

    arch = next((work / "nf4_present/MyDrive/SentinelRAG-AI/outputs/module2/pilot/verifications").glob("audit_*/audit_*.zip"))
    dest = work / "nf4_present" / "verifications_locales"
    zipfile.ZipFile(arch).extractall(dest)
    nf4_dir = next(dest.glob("audit_*/nf4"))
    out = analyse_nf4_local.main(str(nf4_dir), out_root=work / "nf4_present" / "analysis")
    integ = json.loads((out / "nf4_diagnostics.json").read_text(encoding="utf-8"))["integrite"]
    assert integ["coherent"], integ
    print("SIMULATION NOTEBOOK 07 : OK (3 scénarios, aucun fichier existant modifié ; chaîne NF4 locale OK)")


if __name__ == "__main__":
    main()
