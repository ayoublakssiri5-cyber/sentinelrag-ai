"""Notebook 07 : audit en lecture seule des checkpoints du pilote LoRA sur Google Drive (Colab CPU).

Le notebook est **autonome** : il embarque le code de ``tools/checkpoint_audit.py`` et les empreintes
de référence (calculées ici, au moment de la génération, sur les copies locales des résultats du pilote).
Il n'a besoin d'aucun fichier du projet sur Drive en dehors de ceux qu'il audite, et n'installe rien.

Généré par ``python tools/build_notebooks_module2.py 07``.
"""

import hashlib
import json
import sys
from pathlib import Path

import nbformat as nbf
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_notebooks import NB_DIR, code, md  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
AUDIT_SRC_PATH = ROOT / "tools" / "checkpoint_audit.py"
PILOT_SESSION = "20261129T213505Z"
PILOT_LOCAL = ROOT / "outputs" / "module2" / "pilot" / "colab" / PILOT_SESSION
NB05_REPORT = "outputs/module2/env_check/colab/20261129T212158Z/rapport_verification.json"
N_LAYERS = {"Qwen/Qwen3-1.7B": 28}  # num_hidden_layers de la configuration du modèle


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_reference() -> dict:
    """Valeurs attendues : configuration, rapport du pilote et empreintes des fichiers protégés."""
    cfg = yaml.safe_load((ROOT / "configs" / "module2_llm.yaml").read_text(encoding="utf-8"))
    pc = cfg["pilot"]
    model = cfg["models"][pc["model"]]
    run_dir = PILOT_LOCAL / f"{model['name'].split('/')[-1]}_lora_{pc['precision']}_lr{pc['learning_rate']:g}_seed{pc['seed']}"
    rep = json.loads((run_dir / f"pilot_report_{PILOT_SESSION}.json").read_text(encoding="utf-8"))
    tr = rep["entrainement"]
    assert rep["mode"] == "pilote_gpu" and tr["termine"] and rep["fichiers_proteges_intacts"]
    protected = {"outputs/module1/data/train.csv": "train", "outputs/module1/data/val.csv": "val",
                 "outputs/module1/data/test.csv": "test", "outputs/module1/data/split_manifest.json": "split_manifest",
                 "outputs/module2/external_eval/external_eval_v1.csv": "external_eval_v1"}
    prot_hashes = {}
    for rel, key in protected.items():  # empreinte seulement : le contenu du test n'est pas lu
        h = sha256(ROOT / rel)
        assert h == rep["empreintes_fichiers_proteges"][key], f"{rel} local différent du rapport du pilote"
        prot_hashes[rel] = h
    prot_hashes[NB05_REPORT] = sha256(ROOT / NB05_REPORT)
    results = {f.relative_to(PILOT_LOCAL).as_posix(): sha256(f) for f in sorted(PILOT_LOCAL.rglob("*")) if f.is_file()}
    return {
        "run_name": run_dir.name, "pilot_session": PILOT_SESSION, "model_name": model["name"],
        "model_revision": model["revision"], "precision": pc["precision"], "seed": pc["seed"],
        "lora": cfg["lora"], "n_layers": N_LAYERS[model["name"]],
        "trainable_parameters": rep["modele"]["parametres"]["trainable"],
        "training": {"epochs": pc["epochs"], "global_step": tr["pas"], "skipped_steps": tr["pas_sautes"],
                     "history": tr["historique"]},
        "baselines_dir": f"baselines_{model['name'].split('/')[-1]}_{pc['precision']}",
        "nf4_files": {"fp16": "zero_shot_fp_logprobs.npy", "nf4": "zero_shot_nf4_logprobs.npy"},
        "nf4_reference": rep["analyse_nf4"], "n_val": rep["donnees"]["val"],
        "result_hashes": results, "protected_hashes": prot_hashes,
    }


def cells() -> list:
    ref = build_reference()
    src = AUDIT_SRC_PATH.read_text(encoding="utf-8")
    assert "'''" not in src
    return [
        md(f"""
# SentinelRAG AI — Module 2 · Notebook 07
## Audit des checkpoints du pilote LoRA sur Google Drive (CPU, lecture seule)

Ce notebook vérifie, **sans GPU et sans rien modifier**, les résultats du pilote
`{ref['run_name']}` (session `{PILOT_SESSION}`) :

| Contrôle | Comment |
|---|---|
| Checkpoints `epoch_1` à `epoch_{ref['training']['epochs']}` et `last` | inventaire et SHA-256 ; en-tête safetensors (plages d'octets, fichier tronqué) ; tenseurs finis ; rang r = {ref['lora']['r']} ; {ref['n_layers']} couches × 7 modules ; {ref['trainable_parameters']:,} paramètres ; `adapter_config.json` |
| `last` = dernière époque | **poids** comparés tenseur par tenseur ; les métadonnées (README…) peuvent différer et sont seulement signalées |
| Reprise | `progress.json`, `training_state.pt` (pas, pas sautés, historique, optimiseur…) ; `last.tmp`, `last.old`, fichiers partiels |
| Données et résultats protégés | SHA-256 des splits, du jeu externe, du rapport du notebook 05 et des résultats du pilote, comparés aux copies téléchargées |
| Log-probabilités NF4 / fp16 | **copiées** si elles existent, jamais recalculées |

**Non destructif** : les fichiers audités sont ouverts en lecture. Le notebook écrit uniquement dans un
dossier **nouveau** `outputs/module2/pilot/verifications/audit_<session>/` (création exclusive : il échoue
plutôt que d'écraser). L'état de tous les fichiers de `outputs/` est relevé avant et après l'audit.

Le test et `external_eval_v1` ne sont **pas lus** : seule leur empreinte SHA-256 est calculée.

**Colab :** *Exécution → Modifier le type d'exécution → **CPU** → Enregistrer*, puis *Exécution → Tout exécuter*.
"""),
        code(r'''
# --- Configuration : Google Drive, aucune installation ---
import json, os, shutil, sys, time, types, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False
SIMULATION = os.environ.get("SENTINELRAG_SIMULATED_COLAB") == "1"  # test hors Colab uniquement

if IN_COLAB and not SIMULATION:
    from google.colab import drive
    if not Path("/content/drive/MyDrive").is_dir():
        print("Montage de Google Drive : autorisez l'accès avec le compte qui contient SentinelRAG-AI.", flush=True)
        drive.mount("/content/drive")
    DRIVE = Path("/content/drive/MyDrive")
else:
    assert "SENTINELRAG_DRIVE_ROOT" in os.environ, "hors Colab, définir SENTINELRAG_DRIVE_ROOT (Drive simulé)"
    DRIVE = Path(os.environ["SENTINELRAG_DRIVE_ROOT"])
SESSION = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
print("Drive :", DRIVE, "| session :", SESSION, "| GPU :", torch.cuda.is_available(), "(inutile ici)")
print("python", sys.version.split()[0], "| torch", torch.__version__, "| numpy", np.__version__)
'''),
        code("# --- Valeurs de référence (générées en local depuis les copies téléchargées du pilote) ---\n"
             "REFERENCE = json.loads(r'''" + json.dumps(ref, ensure_ascii=False, indent=1) + "''')\n"
             "print(REFERENCE['run_name'], '|', len(REFERENCE['result_hashes']), 'résultats et',\n"
             "      len(REFERENCE['protected_hashes']), 'fichiers protégés à contrôler')"),
        code("# --- Code d'audit : copie de tools/checkpoint_audit.py (testé en local) ---\n"
             "AUDIT_SRC = r'''" + src + "'''\n"
             "audit = types.ModuleType('checkpoint_audit')\n"
             "exec(compile(AUDIT_SRC, 'checkpoint_audit.py', 'exec'), audit.__dict__)\n"
             "import hashlib\n"
             "print('code d\\'audit sha256 :', hashlib.sha256(AUDIT_SRC.encode()).hexdigest()[:16])"),
        md("""
## 1. Localisation du projet et du dossier du pilote
"""),
        code(r'''
projects = audit.find_project(DRIVE)
assert projects, f"aucun dossier SentinelRAG-AI contenant outputs/module2/pilot sous {DRIVE}"
PROJECT = projects[0]
if len(projects) > 1:
    print("⚠ plusieurs dossiers SentinelRAG-AI trouvés, le premier est audité :", projects)
PILOT_ROOT = PROJECT / "outputs" / "module2" / "pilot"
print("projet :", PROJECT)
print("pilotes trouvés :", [p.name for p in audit.find_pilot_dirs(PILOT_ROOT, REFERENCE["model_name"].split("/")[-1],
                                                                  REFERENCE["precision"], REFERENCE["seed"])])
'''),
        md("""
## 2. Audit des checkpoints, de l'état de reprise et des fichiers protégés

Lecture seule. Comptez environ 1 à 3 minutes : environ 0,5 Go est lu sur Drive.
"""),
        code(r'''
OUTPUTS = PROJECT / "outputs"
BEFORE = audit.snapshot(OUTPUTS)
t0 = time.time()
REPORT = audit.audit_pilot(PROJECT, REFERENCE)
REPORT.update(session=SESSION, duree_audit_s=round(time.time() - t0, 1), drive=str(DRIVE), en_colab=IN_COLAB,
              versions={"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__})
display(pd.DataFrame([{"contrôle": c["id"], "statut": c["statut"],
                       "détail": c["detail"] if isinstance(c["detail"], str) else json.dumps(c["detail"], ensure_ascii=False)[:160]}
                      for c in REPORT["checks"]]))
print("VERDICT PROVISOIRE :", REPORT["verdict"])
'''),
        md("""
## 3. Log-probabilités zero-shot fp16 et NF4 (copie, sans nouvelle inférence)

Les fichiers `.npy` écrits par le notebook 06 dans le dossier des références sont relus et contrôlés :
forme (82 × 2), valeurs finies, cohérence avec `val_predictions_zero_shot.csv` (fp16) et avec les chiffres
NF4 du rapport. **S'ils sont absents, c'est indiqué : aucune inférence n'est relancée.**
"""),
        code(r'''
BASE = PILOT_ROOT / REFERENCE["baselines_dir"]
NF4 = {"fichiers": {}, "controles": []}
arrays = {}
for kind, name in REFERENCE["nf4_files"].items():
    p = BASE / name
    if not p.exists():
        NF4["fichiers"][kind] = {"fichier": name, "present": False,
                                 "message": "ABSENT — aucune inférence relancée ; l'analyse NF4 locale le signalera"}
        continue
    raw = p.read_bytes()
    arr = np.load(p)
    arrays[kind] = arr
    NF4["fichiers"][kind] = {"fichier": name, "present": True, "sha256": hashlib.sha256(raw).hexdigest(),
                             "octets": len(raw), "forme": list(arr.shape), "finies": bool(np.isfinite(arr).all())}
    ok = arr.shape == (REFERENCE["n_val"], 2) and np.isfinite(arr).all()
    NF4["controles"].append(audit.check(f"nf4.{kind}_forme", audit.OK if ok else audit.FAIL, NF4["fichiers"][kind]))
if "fp16" in arrays:
    csv = BASE / "val_predictions_zero_shot.csv"
    if csv.exists():
        z = pd.read_csv(csv)
        d = float(np.abs(arrays["fp16"] - z[["logp_benign", "logp_injection"]].to_numpy()).max())
        NF4["controles"].append(audit.check("nf4.fp16_egal_csv_zero_shot", audit.OK if d < 1e-6 else audit.FAIL,
                                            f"écart max {d:.2e} avec val_predictions_zero_shot.csv"))
if {"fp16", "nf4"} <= set(arrays):  # recalcul numpy des chiffres du rapport, à partir des fichiers copiés
    ref = REFERENCE["nf4_reference"]
    m0 = arrays["fp16"][:, 1] - arrays["fp16"][:, 0]
    m1 = arrays["nf4"][:, 1] - arrays["nf4"][:, 0]
    agree = float(((m0 >= 0) == (m1 >= 0)).mean())
    shift = float((m1 - m0).mean())
    ok = abs(agree - ref["decision_agreement"]) < 1e-9 and abs(shift - ref["margin_shift_mean"]) < 1e-6
    NF4["controles"].append(audit.check("nf4.coherent_avec_rapport", audit.OK if ok else audit.FAIL,
                                        {"accord": agree, "accord_rapport": ref["decision_agreement"],
                                         "decalage_marge": shift, "decalage_rapport": ref["margin_shift_mean"]}))
missing = [k for k, v in NF4["fichiers"].items() if not v["present"]]
if missing:
    NF4["controles"].append(audit.check("nf4.fichiers_presents", audit.WARN,
                                        f"absents : {missing} — à signaler, aucune inférence relancée"))
REPORT["nf4"] = NF4
REPORT["checks"] += NF4["controles"]
for c in NF4["controles"]:
    print(f"{c['statut']:>13} | {c['id']} | {c['detail']}")
'''),
        md("""
## 4. Rapport, contrôle de non-destruction et archive

Le dossier de sortie est créé **une seule fois** (`exist_ok=False`), chaque fichier en création exclusive.
L'état (taille, date) de tous les fichiers de `outputs/` est comparé à celui relevé avant l'audit, en
excluant ce nouveau dossier.
"""),
        code(r'''
OUT = PILOT_ROOT / "verifications" / f"audit_{SESSION}"
OUT.mkdir(parents=True, exist_ok=False)
(OUT / "nf4").mkdir()
for kind, info in NF4["fichiers"].items():
    if info["present"]:
        audit.exclusive_write(OUT / "nf4" / info["fichier"], (BASE / info["fichier"]).read_bytes())

AFTER = audit.snapshot(OUTPUTS, exclude=OUT)
changed = sorted(k for k in BEFORE.keys() & AFTER.keys() if BEFORE[k] != AFTER[k])
removed = sorted(BEFORE.keys() - AFTER.keys())
added = sorted(AFTER.keys() - BEFORE.keys())
nd_ok = not changed and not removed
REPORT["non_destructif"] = {"fichiers_suivis": len(BEFORE), "modifies": changed[:20], "supprimes": removed[:20],
                            "ajoutes_hors_dossier_audit": added[:20], "ok": nd_ok}
REPORT["checks"].append(audit.check("audit.non_destructif", audit.OK if nd_ok else audit.FAIL,
                                    f"{len(BEFORE)} fichiers de outputs/ inchangés" if nd_ok else REPORT["non_destructif"]))
REPORT["verdict"] = audit.verdict(REPORT["checks"])
REPORT["dossier_audit"] = str(OUT)
audit.exclusive_write(OUT / "checkpoint_audit.json",
                      json.dumps(REPORT, indent=2, ensure_ascii=False, default=str).encode("utf-8"))
audit.exclusive_write(OUT / "resume_audit.md", audit.summary_markdown(REPORT).encode("utf-8"))

ARCHIVE = OUT / f"audit_checkpoints_{SESSION}.zip"  # rapport, résumé et .npy (pas les poids)
with open(ARCHIVE, "xb") as fh, zipfile.ZipFile(fh, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(OUT.rglob("*")):
        if f.is_file() and f != ARCHIVE:
            z.write(f, f.relative_to(OUT.parent))
counts = pd.Series([c["statut"] for c in REPORT["checks"]]).value_counts().to_dict()
print("VERDICT :", REPORT["verdict"], "|", counts)
for c in REPORT["checks"]:
    if c["statut"] != audit.OK:
        print(f"  {c['statut']} : {c['id']} -> {c['detail']}")
print("rapport :", OUT / "checkpoint_audit.json")
print("archive :", ARCHIVE, f"({ARCHIVE.stat().st_size / 1e3:.0f} Ko)")
'''),
        code(r'''
# --- Téléchargement de l'archive, puis synchronisation de Drive ---
if IN_COLAB and not SIMULATION:
    from google.colab import drive, files
    local_copy = Path("/content") / ARCHIVE.name
    shutil.copyfile(ARCHIVE, local_copy)
    files.download(str(local_copy))
    try:
        drive.flush_and_unmount()
        print("Google Drive synchronisé puis démonté.")
    except Exception as e:  # noqa: BLE001
        print(f"⚠ synchronisation non confirmée ({type(e).__name__}: {e}) : attendez 2 minutes avant de déconnecter.")
else:
    print("hors Colab : pas de téléchargement")
'''),
    ]


def write_cpu(name: str, nb_cells: list) -> Path:
    """Comme ``build_notebooks.write``, mais pour un environnement Colab **CPU** (pas d'accélérateur)."""
    nb = nbf.v4.new_notebook()
    nb["cells"] = nb_cells
    nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                      "language_info": {"name": "python"}, "colab": {"provenance": []}}
    path = NB_DIR / name
    nbf.write(nb, path)
    print("écrit :", path)
    return path


NB07_NAME = "07_audit_checkpoints_drive_cpu.ipynb"
