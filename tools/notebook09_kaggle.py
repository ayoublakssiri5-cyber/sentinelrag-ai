"""Notebook 09k : le notebook 09 (QLoRA NF4 contre LoRA fp16) adapté à **Kaggle Notebooks gratuit**.

Mêmes cellules d'expérience que le notebook 09 (``notebook08_09_experiments.NB09``), avec quatre adaptations :

1. **configuration Kaggle** (remplace celle de Colab) : rien n'est supposé, tout est vérifié à l'exécution :
   GPU présent (sinon arrêt avec la marche à suivre), accès Internet à Hugging Face, paquet SentinelRAG
   déposé comme jeu de données privé (dossier extrait ou zip), persistance de ``/kaggle/working`` ; un seul
   GPU visible (``CUDA_VISIBLE_DEVICES=0``) même avec « T4 x2 », comme le T4 unique de Colab ;
2. **données** : seulement train et val (``load_dev_splits``). Le test et ``external_eval_v1`` ne sont pas dans
   le paquet ; leur absence est vérifiée ;
3. **étape 0** : les adaptateurs LoRA (poids) ne sont **pas** transférés : on vérifie leurs évaluations et
   prédictions de validation (relues pour la comparaison) ; le GPU doit être un T4 (le verdict de stabilité
   du notebook 05 a été obtenu sur T4), sauf dérogation explicite ;
4. **inférence croisée** : QLoRA → base fp16 toujours ; LoRA fp16 → base NF4 seulement si vous ajoutez
   vous-même l'adaptateur du pilote comme jeu de données privé (facultatif).

Écrit ``notebooks/09k_qlora_nf4_kaggle.ipynb`` (appelé par ``tools/build_kaggle_bundle.py``).
"""

from __future__ import annotations

import nbformat as nbf
from build_notebooks import NB_DIR, code, md
from deploy_version import deploy_version
from notebook08_09_experiments import NB09

KSETUP = r'''# --- Configuration Kaggle (GPU, Internet, paquet, persistance) : rien n'est supposé, tout est vérifié ---
import json, os, sys, subprocess, time, zipfile, shutil, hashlib
from pathlib import Path

EXPECTED_VERSION = "__DEPLOY_VERSION__"  # version du code attendue dans le paquet (tools/deploy_version.py)
_T0 = time.time()


def step(msg):
    print(f"[{time.time() - _T0:5.0f} s] {msg}", flush=True)


os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # un seul T4 (« T4 x2 » : la 2e carte n'est pas utilisée)
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
IN_COLAB = False
# « Interactive » (session ouverte) ou « Batch » (Save & Run All) : voir la procédure, pour éviter une double exécution
RUN_TYPE = os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "local")
SIMULATION = os.environ.get("SENTINELRAG_SIMULATED_KAGGLE") == "1"  # vérification locale du code uniquement
ON_KAGGLE = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) or (Path("/kaggle/input").is_dir() and not SIMULATION)
INPUT = Path(os.environ.get("SENTINELRAG_KAGGLE_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("SENTINELRAG_KAGGLE_WORKING", "/kaggle/working"))
step(f"Démarrage (notebook version {EXPECTED_VERSION}) | Kaggle : {ON_KAGGLE} | simulation : {SIMULATION}")

# 1. GPU : jamais supposé
try:
    GPUS = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                          capture_output=True, text=True, timeout=60).stdout.strip()
except (FileNotFoundError, subprocess.TimeoutExpired):
    GPUS = ""
if ON_KAGGLE and not GPUS:
    raise RuntimeError("Aucun GPU dans cette session Kaggle. Panneau de droite → Settings → Accelerator → « GPU T4 x2 », "
                       "puis relancer. Si l'option est grisée : téléphone non vérifié (Settings du compte → Phone "
                       "verification) ou quota hebdomadaire épuisé (visible dans les paramètres du compte).")
step(f"1/5 GPU : {GPUS.splitlines() if GPUS else 'aucun (vérification locale du code)'} ; CUDA_VISIBLE_DEVICES=0")

# 2. Internet (téléchargement de Qwen3-1.7B depuis Hugging Face)
if ON_KAGGLE:
    import urllib.request
    try:
        urllib.request.urlopen("https://huggingface.co/api/models/Qwen/Qwen3-1.7B", timeout=20).read(100)
        step("2/5 Internet : accès à Hugging Face OK")
    except Exception as e:  # noqa: BLE001
        raise RuntimeError("Pas d'accès Internet : Settings → Internet → On (nécessite un téléphone vérifié), "
                           f"puis relancer. Détail : {type(e).__name__}: {e}") from e

# 3. Paquet SentinelRAG (jeu de données privé) : dossier extrait par Kaggle ou zip
def _bundle_roots():
    roots = [p.parent for p in INPUT.rglob("kaggle_bundle.json") if p.parent.name == "SentinelRAG-AI"]
    zips = sorted(INPUT.rglob("sentinelrag_kaggle_bundle*.zip"))
    return roots, zips


ROOTS, ZIPS = _bundle_roots()
PROJECT_ROOT = WORK / "SentinelRAG-AI"
SETUP_LOG = {"gpu": GPUS, "kaggle": ON_KAGGLE, "type_execution": RUN_TYPE}


def _install(read_bytes, names):
    """Copie le paquet dans /kaggle/working : code mis à jour, outputs/ existants jamais écrasés."""
    n_code = n_new = n_kept = 0
    for rel in names:
        target = PROJECT_ROOT / rel
        if rel.startswith("outputs/") and target.exists():
            n_kept += 1
            continue
        data = read_bytes(rel)
        if target.exists() and target.read_bytes() == data:  # code identique : pas de réécriture (caches Python intacts)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        n_new += rel.startswith("outputs/")
        n_code += not rel.startswith("outputs/")
    return {"code": n_code, "donnees_ajoutees": n_new, "resultats_existants_conserves": n_kept}


source = None
for r in ROOTS:
    if json.loads((r / "kaggle_bundle.json").read_text(encoding="utf-8"))["version"] == EXPECTED_VERSION:
        names = [p.relative_to(r).as_posix() for p in r.rglob("*") if p.is_file()]
        SETUP_LOG["installation"] = _install(lambda rel, r=r: (r / rel).read_bytes(), names)
        source = str(r)
        break
if source is None:
    for zp in ZIPS:
        with zipfile.ZipFile(zp) as z:
            meta = json.loads(z.read("SentinelRAG-AI/kaggle_bundle.json"))
            if meta["version"] != EXPECTED_VERSION:
                continue
            names = [n.split("SentinelRAG-AI/", 1)[1] for n in z.namelist() if not n.endswith("/")]
            SETUP_LOG["installation"] = _install(lambda rel, z=z: z.read("SentinelRAG-AI/" + rel), names)
            source = str(zp)
            break
if source is None:
    found = [str(r) for r in ROOTS] + [str(z) for z in ZIPS]
    raise FileNotFoundError(f"Paquet SentinelRAG version {EXPECTED_VERSION} introuvable dans {INPUT} (trouvés : {found}). "
                            "Ajoutez le jeu de données privé contenant sentinelrag_kaggle_bundle.zip : panneau de droite → "
                            "Input → Add Input → Your Datasets. Voir PROCEDURE_KAGGLE.md.")
step(f"3/5 Paquet {source} installé dans {PROJECT_ROOT} : {SETUP_LOG['installation']}")

# Reprise : sorties d'une version précédente de ce notebook ajoutées en entrée (Add Input → Notebook Output)
restored = 0
for prev in INPUT.rglob("SentinelRAG-AI/outputs/module2/experiments*"):  # experiments/ (et sa variante de vérification locale)
    for f in prev.rglob("*"):
        rel = f.relative_to(prev.parents[2])
        target = PROJECT_ROOT / rel
        if f.is_file() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, target)
            restored += 1
SETUP_LOG["fichiers_restaures_depuis_une_version_precedente"] = restored

# Persistance de /kaggle/working entre sessions (option « Persistence : Files only »), constatée et non supposée
marker = WORK / ".sentinelrag_sessions.jsonl"
previous_sessions = marker.read_text(encoding="utf-8").splitlines() if marker.exists() else []
with open(marker, "a", encoding="utf-8") as f:
    f.write(json.dumps({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
PERSISTENCE = {"sessions_precedentes_retrouvees": len(previous_sessions), "fichiers_restaures": restored,
               "constat": ("/kaggle/working a conservé une session précédente : persistance active" if previous_sessions else
                           "aucune session précédente retrouvée : 1re session, ou persistance désactivée (voir procédure)")}
step(f"   Persistance : {PERSISTENCE['constat']} ; fichiers restaurés : {restored}")

# 4. Dépendances (peft, bitsandbytes, accelerate, psutil)
if ON_KAGGLE:
    step("4/5 Installation des dépendances (1 à 3 min)")
    pip = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(PROJECT_ROOT / "requirements-colab-module2.txt")],
                         capture_output=True, text=True)
    if pip.returncode != 0:
        raise RuntimeError("pip install a échoué :\n" + pip.stdout[-1500:] + pip.stderr[-1500:])
else:
    step("4/5 Hors Kaggle : dépendances supposées déjà installées (vérification locale)")

os.environ["SENTINELRAG_ROOT"] = str(PROJECT_ROOT)
os.environ.pop("SENTINELRAG_OUTPUT_DIR", None)
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sentinelrag.config import get_paths, load_config
from sentinelrag.llm.environment import fix_incompatible_torchao
from sentinelrag.utils import environment_info, load_json, save_json

step("5/5 Contrôle de torchao et de peft")
SETUP_LOG["torchao"] = fix_incompatible_torchao()
if SETUP_LOG["torchao"]["restart_required"]:
    raise RuntimeError("torchao vient d'être désinstallé mais reste chargé : Run → Restart & clear cell outputs, puis Run All.")
PATHS = get_paths()
ENV = environment_info()
ENV["plateforme"] = "kaggle" if ON_KAGGLE else "local"
assert not (PATHS.splits / "test.csv").exists(), "test.csv ne doit pas être dans le paquet Kaggle"
assert not (PATHS.outputs / "module2" / "external_eval").exists(), "external_eval_v1 ne doit pas être dans le paquet Kaggle"
print("Projet :", PROJECT_ROOT, "| sorties :", PATHS.outputs / "module2", "| test et jeu externe : absents (vérifié)")
if RUN_TYPE == "Interactive":
    print("⚠ Session interactive : à la fin, enregistrez avec « Save Version → Quick Save » (garde ces sorties). "
          "« Save & Run All » relancerait TOUT dans un nouvel environnement (2e entraînement, quota consommé deux fois).")
SETUP_LOG["setup_duration_s"] = round(time.time() - _T0, 1)
step("Configuration terminée")'''

STEP0 = r'''
import hashlib

ANNOT = {}
exec(compile((PROJECT_ROOT / "tools" / "annotate_training_metadata.py").read_text(encoding="utf-8"),
             "annotate_training_metadata.py", "exec"), ANNOT)

ACCEPTER_GPU_AUTRE_QUE_T4 = False  # True seulement en connaissance de cause (consigné dans le rapport)
GPU_NAME = torch.cuda.get_device_name(0) if HAS_CUDA else None
if HAS_CUDA and "T4" not in GPU_NAME and not ACCEPTER_GPU_AUTRE_QUE_T4:
    raise RuntimeError(f"GPU {GPU_NAME} : le verdict de stabilité (notebook 05) a été obtenu sur T4. Choisissez « GPU T4 x2 » "
                       "ou passez ACCEPTER_GPU_AUTRE_QUE_T4 = True en connaissance de cause.")

# références réelles du paquet (aussi en vérification locale : on contrôle le contenu effectif du paquet)
LORA_RUNS = {42: OUT / EXP["references"]["pilot_run"]}
for s in EXP["repetabilite_lora"]["seeds"]:
    LORA_RUNS[s] = OUT / EXP["root"] / X.spec_from_config(CFG, "fp16", s).run_name
ADAPTERS = []
for s, d in LORA_RUNS.items():
    ev = d / "evaluation_validation.json"
    rec = {"graine": s, "experience": d.name, "evaluation_presente": ev.exists(),
           "poids": "non transférés vers Kaggle (inutiles ici ; restent sur Google Drive)"}
    if ev.exists():
        e = load_json(ev)
        pf = d / e.get("predictions_file", "val_predictions_pilote_retenu.csv")
        rec.update(epoque_retenue=e["selected_epoch"], f1_injection_val=e["metrics"]["f1_injection"],
                   predictions_presentes=pf.exists(), sha256_predictions=hashlib.sha256(pf.read_bytes()).hexdigest() if pf.exists() else None)
    rec["ok"] = bool(rec["evaluation_presente"] and rec.get("predictions_presentes"))
    ADAPTERS.append(rec)
if ADAPTERS:
    display(pd.DataFrame(ADAPTERS)[["graine", "epoque_retenue", "f1_injection_val", "predictions_presentes", "ok"]])
with open(EXP_ROOT / f"verification_references_lora_{SESSION}.json", "x", encoding="utf-8") as f:
    json.dump({"session": SESSION, "gpu": GPU_NAME, "derogation_gpu": ACCEPTER_GPU_AUTRE_QUE_T4, "persistance": PERSISTENCE,
               "references_lora": ADAPTERS}, f, indent=2, ensure_ascii=False)
bad = [a["experience"] for a in ADAPTERS if not a["ok"]]
if bad:
    raise RuntimeError(f"Références de validation LoRA manquantes dans le paquet : {bad} (reconstruire le paquet Kaggle).")
print("références LoRA (évaluations et prédictions de validation, sans poids) : OK | GPU :", GPU_NAME)
'''

CROSS = r'''
CROSS, PROFILE, ABSENT = {}, {}, {}
CROSS_DIR = EXP_ROOT / "inference_croisee"
CROSS_DIR.mkdir(exist_ok=True)
q42 = REPORTS.get(42)
q_adapter = (Path(q42["dossier"]) / "adapter" / f"epoch_{q42['evaluation_validation']['selected_epoch']}"
             if q42 and q42["evaluation_validation"] else None)
# Adaptateur LoRA fp16 du pilote : facultatif, seulement s'il a été ajouté par vous comme jeu de données privé
l_adapter = next((p.parent for p in sorted(INPUT.rglob("adapter_model.safetensors"))
                  if "lora_fp16" in str(p).lower() and "qlora" not in str(p).lower()), None)
if DRY_RUN:
    l_adapter = q_adapter  # vérification locale : l'adaptateur minuscule sert de substitut
n_lat = min(Q["latency_n"], len(VAL))
if Q["cross_precision"] and q_adapter is not None:
    CROSS["qlora_sur_base_fp16"] = X.cross_precision_eval(LOAD, "fp16", q_adapter, EVAL, "qlora_sur_base_fp16", CROSS_DIR, CFG["lora"])
    PROFILE["nf4_qlora"] = X.inference_profile(LOAD, "nf4", q_adapter, EVAL, n_lat)
if Q["cross_precision"] and l_adapter is not None:
    CROSS["lora_fp16_sur_base_nf4"] = X.cross_precision_eval(LOAD, "nf4", l_adapter, EVAL, "lora_fp16_sur_base_nf4", CROSS_DIR, CFG["lora"])
    PROFILE["fp16_lora"] = X.inference_profile(LOAD, "fp16", l_adapter, EVAL, n_lat)
else:
    ABSENT["lora_fp16_sur_base_nf4"] = "adaptateur LoRA fp16 non fourni (facultatif) : inférence croisée LoRA → NF4 non mesurée"
    PROFILE["fp16_base_zero_shot"] = X.inference_profile(LOAD, "fp16", None, EVAL, n_lat)
print("non mesuré :", ABSENT or "rien")
pd.DataFrame([{"configuration": k, "F1 inj.": v["metrics"]["f1_injection"], "rappel": v["metrics"]["recall_injection"],
               "fausses alertes": v["metrics"]["false_positive_rate"], "NLL": v["nll"]} for k, v in CROSS.items()])
'''

HEADER = """
# SentinelRAG AI — Module 2 · Notebook 09k (Kaggle)
## QLoRA NF4 de Qwen3-1.7B, comparé à LoRA fp16 — version **Kaggle Notebooks gratuit**

Même expérience que le notebook 09 de Colab (protocole du pilote, lr 2·10⁻⁵, graine 42, sélection sur la
validation, garde-fou, reprise), adaptée à Kaggle :

| Point | Sur Kaggle |
|---|---|
| GPU | **vérifié** au démarrage (aucune supposition) ; « GPU T4 x2 » requis, une seule carte utilisée |
| Internet | vérifié (téléchargement de Qwen3-1.7B, gratuit, ≈ 3,4 Go, hors de `/kaggle/working`) |
| Code et données | jeu de données **privé** `sentinelrag_kaggle_bundle.zip` : code, train, val, références (≈ 1 Mo, **sans** poids, **sans** test ni `external_eval_v1`) |
| Sauvegarde | `/kaggle/working/SentinelRAG-AI/outputs/` : persistance « Files only » si activée, et sortie de version (*Save Version*) |
| Reprise | même session ou persistance : reprise à l'époque suivante ; sinon, ajoutez la sortie de la version précédente en entrée |
| Comparaison LoRA | évaluations et prédictions de validation des graines 42/43/44 (pas leurs poids) |

**Le problème du biais NF4 vers « benign » reste documenté** : on ne suppose pas que QLoRA reproduira LoRA.
Validation uniquement ; le test et le jeu externe ne sont pas sur Kaggle. **Notebook privé : ne pas le publier.**

**Durée estimée** : 25 à 40 minutes de GPU sur un quota hebdomadaire d'environ 30 h (à vérifier dans vos paramètres Kaggle).
"""

FOOTER = """
## Sauvegarde finale (Kaggle)

L'archive `qlora_nf4_<session>.zip` (rapports, journaux, prédictions ; **sans** poids) est dans
`/kaggle/working/SentinelRAG-AI/outputs/module2/experiments/`. Pour la conserver : **Save Version →
Save & Run All** (ou *Quick Save* après une exécution interactive), puis onglet **Output** de la version →
télécharger l'archive. Les adaptateurs QLoRA restent dans la sortie **privée** de la version.
"""


def _patch_common(src: str) -> str:
    reps = [
        ("from sentinelrag.data.splits import load_splits", "from sentinelrag.data.splits import load_dev_splits"),
        ('PROTECTED = {**{n: PATHS.splits / f"{n}.csv" for n in ("train", "val", "test")},\n'
         '             "split_manifest": PATHS.splits / "split_manifest.json",\n'
         '             "external_eval_v1": OUT / "module2" / "external_eval" / "external_eval_v1.csv"}',
         '# Kaggle : le test et external_eval_v1 ne sont pas déposés ; empreintes de train, val et du manifeste\n'
         'PROTECTED = {**{n: PATHS.splits / f"{n}.csv" for n in ("train", "val")},\n'
         '             "split_manifest": PATHS.splits / "split_manifest.json"}'),
        ('SPLITS, _ = load_splits(PATHS.splits)  # empreintes vérifiées\n'
         'SPLITS.pop("test")                     # le test n\'est ni évalué ni utilisé',
         'SPLITS, _ = load_dev_splits(PATHS.splits)  # train et val seulement (empreintes vérifiées) ; pas de test sur Kaggle'),
    ]
    for a, b in reps:
        assert a in src, f"cellule commune du notebook 09 modifiée : motif introuvable : {a[:60]}"
        src = src.replace(a, b)
    return src


def cells(version: str) -> list:
    out = [md(HEADER)]
    for c in NB09[1:]:
        s = c["source"]
        if "EXPECTED_VERSION" in s:
            out.append(code(KSETUP.replace("__DEPLOY_VERSION__", version)))
        elif "CFG, EXP = load_config" in s:
            out.append(code(_patch_common(s)))
        elif c["cell_type"] == "markdown" and s.startswith("## 0."):
            out.append(md("## 0. Références LoRA (sans poids), GPU T4 et persistance\n\nLes poids LoRA restent sur Google Drive. "
                          "On vérifie que les évaluations et prédictions de validation des graines 42, 43 et 44 sont dans le "
                          "paquet (elles servent à la comparaison appariée), que le GPU est un T4, et on consigne l'état de "
                          "la persistance."))
        elif "def check_adapter" in s:
            out.append(code(STEP0))
        elif "CROSS, PROFILE = {}, {}" in s:
            out.append(code(CROSS))
        elif "COMPARISON = {" in s:
            a = '"inference_croisee": CROSS,'
            assert a in s
            out.append(code(s.replace(a, a + ' "non_mesure": ABSENT, "plateforme": "kaggle" if ON_KAGGLE else "local", '
                                             '"persistance": PERSISTENCE, "gpu": GPU_NAME,')))
        elif c["cell_type"] == "markdown" and s.startswith("## 3."):
            out.append(md("## 3. Inférence croisée et coût d'inférence\n\n- **QLoRA sur base fp16** : toujours mesuré.\n"
                          "- **LoRA fp16 sur base NF4** : seulement si vous avez ajouté l'adaptateur du pilote comme jeu de "
                          "données privé (facultatif, non nécessaire).\n- Coût : latence d'un texte, mémoire."))
        else:
            out.append(c)
    out.append(md(FOOTER))
    for c in out:
        # le code Colab restant (archive_and_sync) est sous « if IN_COLAB », toujours faux ici ; aucun montage de Drive
        assert "drive.mount(" not in c["source"], "montage de Drive dans le notebook Kaggle"
    return out


def build(version: str | None = None):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells(version or deploy_version())
    nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                      "language_info": {"name": "python"},
                      "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True,
                                 "dataSources": [], "language": "python", "sourceType": "notebook"}}
    path = NB_DIR / "09k_qlora_nf4_kaggle.ipynb"
    nbf.write(nb, path)
    print("écrit :", path)
    return path


if __name__ == "__main__":
    build()
