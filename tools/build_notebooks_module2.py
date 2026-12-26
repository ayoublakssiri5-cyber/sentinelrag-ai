"""Génère les notebooks des modules 2 à 6 dans ``notebooks/`` : 05 (vérification technique), 06 (pilote LoRA),
07 (audit CPU des checkpoints du pilote, autonome, voir ``notebook07_audit.py``), 08 et 09 (graines 43/44,
QLoRA : ``notebook08_09_experiments.py``), 10 (évaluation finale verrouillée : ``notebook10_final.py``), 11 et
12 (RAG avec LLM réel, banc d'efficience : ``notebook11_12.py``), 11 bis (mesure unique v1 / v2 du système complet,
verrouillée : ``notebook11bis.py``). ``python tools/build_notebooks_module2.py 11bis`` ne régénère que celui-ci.

Le notebook 05 est autonome dans une session Colab vierge : sa 1re cellule monte Google Drive,
décompresse ``sentinelrag_colab_upload.zip`` s'il trouve l'archive à la racine de « Mon Drive » et que
le dossier du projet n'existe pas encore, puis installe les dépendances. Il n'utilise aucun fichier
local à la machine de développement.

Usage : ``python tools/build_notebooks_module2.py``. Régénérer efface les sorties.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_notebooks import NB_DIR, ROOT, code, md, write  # noqa: E402
from deploy_version import deploy_version  # noqa: E402

UPLOAD_ZIP = "sentinelrag_colab_upload.zip"

SETUP2 = r'''# --- Configuration de l'environnement (Colab ou local) — module 2 ---
import json, os, sys, subprocess, time, zipfile
from pathlib import Path

EXPECTED_VERSION = "__DEPLOY_VERSION__"  # empreinte du code attendu (tools/deploy_version.py)
_T0 = time.time()


def step(msg):
    """Message de progression horodaté, affiché immédiatement (aucune étape lente n'est muette)."""
    print(f"[{time.time() - _T0:5.0f} s] {msg}", flush=True)


step(f"Démarrage de la configuration (notebook version {EXPECTED_VERSION})")

os.environ.setdefault("USE_TF", "0")  # transformers : PyTorch seulement
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False
SIMULATION = os.environ.get("SENTINELRAG_SIMULATED_COLAB") == "1"  # test hors Colab uniquement

if IN_COLAB:
    # 1. GPU, avant tout le reste : sans GPU, inutile de monter Drive et d'installer quoi que ce soit
    if not SIMULATION:
        try:
            gpus = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60).stdout.strip()
        except (FileNotFoundError, subprocess.TimeoutExpired):
            gpus = ""
        if not gpus:
            raise RuntimeError("Aucun GPU dans cette session. Exécution → Modifier le type d'exécution → GPU T4 → "
                               "Enregistrer, puis Exécution → Tout exécuter. Si T4 n'est pas proposé, le quota "
                               "gratuit est épuisé pour le moment : réessayez plus tard.")
        step(f"1/5 GPU détecté : {gpus.splitlines()[0]}")

    # 2. Google Drive : attend l'autorisation donnée dans une fenêtre de Google
    from google.colab import drive
    if Path("/content/drive/MyDrive").is_dir():
        step("2/5 Google Drive déjà monté")
    else:
        step("2/5 Montage de Google Drive. Une fenêtre d'autorisation s'ouvre : choisissez le compte Google "
             "qui contient l'archive, puis « Autoriser ». Sans réponse, cette cellule reste en attente. "
             "Si rien ne s'ouvre, autorisez les fenêtres pop-up pour colab.research.google.com.")
        try:
            drive.mount("/content/drive")
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"Montage de Google Drive impossible ({type(e).__name__}: {e}). Cause fréquente : "
                               "le compte choisi dans la fenêtre d'autorisation n'est pas celui de cette session "
                               "Colab. Exécution → Déconnecter et supprimer l'environnement d'exécution, puis Tout "
                               "exécuter et choisir le même compte.") from e
        step("   Google Drive monté")
    DRIVE = Path(os.environ.get("SENTINELRAG_DRIVE_ROOT", "/content/drive/MyDrive"))
    PROJECT_ROOT = DRIVE / "SentinelRAG-AI"
    ARCHIVE = DRIVE / "__UPLOAD_ZIP__"

    # 3. Code du projet : installé ou mis à jour depuis l'archive, outputs/ jamais écrasés
    version_file = PROJECT_ROOT / "deploy_version.json"
    on_drive = json.loads(version_file.read_text())["version"] if version_file.exists() else None
    step(f"3/5 Code sur Drive : version {on_drive or 'absente'} (attendue : {EXPECTED_VERSION})")
    if on_drive != EXPECTED_VERSION:
        if not ARCHIVE.exists():
            similar = sorted(f.name for f in DRIVE.glob("sentinelrag_colab_upload*"))
            raise FileNotFoundError(
                f"Archive introuvable : {ARCHIVE}. Déposez __UPLOAD_ZIP__ à la racine de « Mon Drive »"
                + (f" ; fichiers au nom proche trouvés : {similar} (renommez-en un exactement "
                   "__UPLOAD_ZIP__ et supprimez les autres)" if similar else "")
                + ", puis relancez cette cellule. Voir docs/PROCEDURE_COLAB_MODULE2.md.")
        step(f"   Lecture de l'archive ({ARCHIVE.stat().st_size / 1e6:.2f} Mo)")
        try:
            z = zipfile.ZipFile(ARCHIVE)
        except zipfile.BadZipFile as e:
            raise RuntimeError(f"{ARCHIVE.name} est illisible : le transfert vers Drive n'est sans doute pas terminé "
                               "ou a été interrompu. Supprimez-la, déposez-la à nouveau, attendez la fin du "
                               "transfert, puis relancez.") from e
        with z:
            in_zip = json.loads(z.read("SentinelRAG-AI/deploy_version.json"))["version"]
            assert in_zip == EXPECTED_VERSION, (
                f"L'archive {ARCHIVE.name} sur Drive est la version {in_zip}, ce notebook attend la version "
                f"{EXPECTED_VERSION} : supprimez l'ancienne archive de « Mon Drive » et déposez la nouvelle.")
            fresh, n_code, n_new_outputs = not PROJECT_ROOT.exists(), 0, 0
            for member in z.infolist():
                target = DRIVE / member.filename
                if member.filename.startswith("SentinelRAG-AI/outputs/"):
                    if target.exists():  # résultats existants : jamais écrasés
                        continue
                    n_new_outputs += 1
                else:
                    n_code += 1
                z.extract(member, DRIVE)
        action = "installé" if fresh else f"mis à jour (version précédente : {on_drive or 'inconnue'})"
        step(f"   Code {action} -> version {EXPECTED_VERSION} : {n_code} fichiers de code, "
             f"{n_new_outputs} fichiers de données ajoutés, aucun résultat existant modifié.")
    else:
        step(f"   Code déjà à jour sur Drive : {PROJECT_ROOT}")

    # 4. Dépendances : la sortie de pip est affichée au fil de l'eau (souvent 1 à 3 min)
    step("4/5 Installation des dépendances du module 2 (peft, bitsandbytes, accelerate, psutil)")
    pip = subprocess.Popen([sys.executable, "-m", "pip", "install", "--progress-bar", "off", "-r",
                            str(PROJECT_ROOT / "requirements-colab-module2.txt")],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    pip_lines = []
    for line in pip.stdout:
        pip_lines.append(line.rstrip())
        if not line.startswith("Requirement already satisfied"):
            print("   pip |", line.rstrip(), flush=True)
    if pip.wait() != 0:
        raise RuntimeError("pip install a échoué (code " + str(pip.returncode) + ") :\n" + "\n".join(pip_lines[-15:]))
    step("   Dépendances installées")
else:
    PROJECT_ROOT = Path(os.environ.get("SENTINELRAG_ROOT", Path.cwd().parent)).resolve()

os.environ["SENTINELRAG_ROOT"] = str(PROJECT_ROOT)
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sentinelrag.config import get_paths, load_config
from sentinelrag.llm.environment import fix_incompatible_torchao
from sentinelrag.utils import environment_info, load_json, save_json

# torchao 0.10.0 préinstallé par Colab fait échouer LoRA fp16 avec peft 0.21.2 ; inutile ici -> désinstallé
step("5/5 Contrôle de torchao et de peft (environ 30 s)")
SETUP_LOG = {"torchao": fix_incompatible_torchao()}
print("torchao :", SETUP_LOG["torchao"]["torchao_installed"], "->", SETUP_LOG["torchao"]["action"],
      "| contrôle peft :", SETUP_LOG["torchao"]["peft_check_after"]["output"])
if SETUP_LOG["torchao"]["restart_required"]:
    raise RuntimeError("torchao vient d'être désinstallé mais reste chargé dans cette session : "
                       "Exécution → Redémarrer la session, puis Exécution → Tout exécuter.")

PATHS = get_paths()
ENV = environment_info()
print("Projet  :", PROJECT_ROOT)
print("Sorties :", PATHS.outputs / "module2")
print("Runtime :", ENV["runtime"], "| simulation :", SIMULATION, "| CUDA :", ENV.get("cuda_available"),
      "|", ENV.get("device_name"))
SETUP_LOG["setup_duration_s"] = round(time.time() - _T0, 1)
step("Configuration terminée")'''.replace("__UPLOAD_ZIP__", UPLOAD_ZIP).replace("__DEPLOY_VERSION__", deploy_version())

NB05 = [
    md("""
# SentinelRAG AI — Module 2 · Notebook 05
## Vérification technique de l'environnement Google Colab (aucun fine-tuning)

Ce notebook vérifie que Colab gratuit peut exécuter l'environnement du module 2, **sans entraîner de
modèle**. Les seules mises à jour de poids portent sur une poignée d'exemples du train :

- le smoke test, 6 pas ;
- le test de stabilité, 20 pas par learning rate, toujours depuis les mêmes poids initiaux, sans rien
  sauvegarder.

Leurs chiffres ne sont **pas** des résultats.

| § | Contrôle | GPU requis |
|---|---|---|
| 1 | GPU, CUDA, VRAM, RAM, disque | — |
| 2 | Versions des bibliothèques, chargement de bitsandbytes | — |
| 3 | Accès aux modèles (révisions figées, licence) | — |
| 4 | Splits du module 1 et jeu externe (empreintes, lecture seule) | — |
| 5 | Tokenization des étiquettes dans le chat template (`enable_thinking=False`) | — |
| 6 | Longueurs en tokens et troncature | — |
| 7 | Masquage de la perte sur le prompt | — |
| 8 | Qwen3-0.6B : chargement, scoring, génération, abstentions, latence, types des paramètres | — |
| 9 | Qwen3-0.6B : **diagnostic fp32 / fp16 / NF4** sur les mêmes prompts | oui |
| 10 | Qwen3-1.7B : référence fp32, fp16, NF4 ; LoRA ; **test de stabilité court** (20 pas par learning rate) | oui |
| 11 | Smoke test LoRA / QLoRA sur Qwen3-0.6B, sauvegarde et rechargement | QLoRA : oui |
| 12 | Rapport JSON lisible et archive des résultats à télécharger | — |

Sans GPU, les contrôles marqués « oui » sont **ignorés et signalés**, et le rapport conclut « NON PRÊT ».

**Colab :** *Exécution → Modifier le type d'exécution → GPU T4*, puis *Exécution → Tout exécuter*. Chaque
exécution écrit dans un nouveau dossier `MyDrive/SentinelRAG-AI/outputs/module2/env_check/colab/<date>/`.
Rien n'est écrasé, et les résultats du module 1 ne sont jamais modifiés.
"""),
    code(SETUP2),
    code(r'''
import importlib.metadata as im
import shutil
import time
import traceback

import numpy as np
import pandas as pd
import torch

CFG = load_config("module2_llm")
RUN_ID = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
OUT = PATHS.outputs / "module2" / "env_check" / ENV["runtime"] / RUN_ID  # un dossier par exécution
OUT.mkdir(parents=True, exist_ok=True)
T_START = time.time()
HAS_CUDA = torch.cuda.is_available()
# Sans GPU : fp32 (le bf16 est émulé, donc très lent, sur la plupart des CPU) et moins d'exemples.
SMOKE_PRECISION = "fp16" if HAS_CUDA else "fp32"
N_EVAL = CFG["smoke_test"]["n_eval"] if HAS_CUDA else 8
N_TRAIN, MAX_STEPS, SMOKE_BS = ((CFG["smoke_test"]["n_train"], CFG["smoke_test"]["max_steps"],
                                 CFG["smoke_test"]["batch_size"]) if HAS_CUDA else (8, 2, 4))
CHECKS = {}


def check(name, fn):
    """Exécute un contrôle ; un échec est enregistré et n'interrompt pas le notebook."""
    t0 = time.time()
    print(f"[en cours] {name} ({time.strftime('%H:%M:%S')}, {(t0 - T_START) / 60:.1f} min depuis le début)", flush=True)
    try:
        res = fn() or {}
        CHECKS[name] = {"status": "ok", **res}
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        CHECKS[name] = {"status": "échec", "error": f"{type(e).__name__}: {e}"}
    CHECKS[name]["duration_s"] = round(time.time() - t0, 2)
    print(f"[{CHECKS[name]['status']}] {name}")
    return CHECKS[name]


def skip(name, reason):
    CHECKS[name] = {"status": "ignoré", "reason": reason}
    print(f"[ignoré] {name} : {reason}")


print("GPU :", HAS_CUDA, "| précision du 0.6B :", SMOKE_PRECISION, "| dossier de cette exécution :", OUT)
'''),
    md("## 1. GPU, CUDA, mémoire et disque"),
    code(r'''
import subprocess

import psutil


def hardware():
    info = {"cuda_available": HAS_CUDA, "torch_cuda_build": torch.version.cuda}
    if HAS_CUDA:
        p = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info()
        info.update(gpu=p.name, compute_capability=f"{p.major}.{p.minor}", vram_total_gb=round(total / 1e9, 2),
                    vram_free_gb=round(free / 1e9, 2), bf16_reported=torch.cuda.is_bf16_supported(),
                    cudnn=torch.backends.cudnn.version())
        smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
        print(smi)
        info["nvidia_smi_first_lines"] = smi.splitlines()[:12]
    vm = psutil.virtual_memory()
    info.update(cpu_count=psutil.cpu_count(), ram_total_gb=round(vm.total / 1e9, 2),
                ram_available_gb=round(vm.available / 1e9, 2),
                outputs_disk_free_gb=round(shutil.disk_usage(PATHS.outputs).free / 1e9, 2))
    if IN_COLAB and not SIMULATION:
        info["content_disk_free_gb"] = round(shutil.disk_usage("/content").free / 1e9, 2)
    return info


check("1_hardware", hardware)
CHECKS["1_hardware"]
'''),
    md("""
### Précision de calcul

Sur un T4 (capacité 7.5), `torch.cuda.is_bf16_supported()` renvoie `True` parce qu'il **compte
l'émulation** : le bf16 n'y est pas natif, puisqu'il exige une capacité ≥ 8.0. Le module 2 calcule
donc en **fp16** : poids fp16, autocast fp16 et calcul NF4 en fp16. `load_causal_lm` refuse le bf16
sur un GPU de capacité < 8.0, et les types des paramètres sont audités à chaque chargement.
"""),
    code(r'''
from sentinelrag.llm.environment import gpu_precision_info


def precision():
    info = gpu_precision_info()
    used = {"weights": "fp16", "autocast": "fp16" if CFG["training"]["fp16"] else "fp32",
            "nf4_compute": CFG["quantization"]["compute_dtype"]}
    info["module2_precisions"] = used
    if info.get("cuda") and not info["bf16_native"] and "bf16" in used.values():
        raise RuntimeError(f"bf16 configuré sur un GPU sans bf16 natif : {info}")
    return info


check("1b_precision", precision)
CHECKS["1b_precision"]
'''),
    md("## 2. Versions des bibliothèques"),
    code(r'''
PACKAGES = ["torch", "transformers", "peft", "accelerate", "bitsandbytes", "safetensors", "tokenizers",
            "huggingface_hub", "scikit-learn", "pandas", "numpy", "pyyaml", "psutil"]


def versions():
    v = {}
    for p in PACKAGES:
        try:
            v[p] = im.version(p)
        except im.PackageNotFoundError:
            v[p] = None
    from packaging.version import Version

    problems = []
    if v["transformers"] is None or Version(v["transformers"]) < Version("4.51"):
        problems.append("transformers >= 4.51 requis pour Qwen3")
    if v["peft"] is None:
        problems.append("peft absent")
    if HAS_CUDA:
        if v["bitsandbytes"] is None:
            problems.append("bitsandbytes absent (QLoRA impossible)")
        else:
            import bitsandbytes  # noqa: F401  (vérifie que la bibliothèque CUDA se charge)
    if problems:
        raise RuntimeError("; ".join(problems))
    return {"versions": v, "python": sys.version.split()[0]}


check("2_versions", versions)
CHECKS["2_versions"]
'''),
    md("## 3. Accès aux modèles (révisions figées)"),
    code(r'''
from huggingface_hub import HfApi


def model_access():
    api, res = HfApi(), {}
    for role in ("smoke", "main"):
        m = CFG["models"][role]
        info = api.model_info(m["name"], revision=m["revision"], files_metadata=True)
        size = sum(s.size or 0 for s in info.siblings if s.rfilename.endswith(".safetensors"))
        lic = [t for t in info.tags if t.startswith("license:")]
        res[role] = {"name": m["name"], "revision": info.sha, "pinned_revision_ok": info.sha == m["revision"],
                     "gated": info.gated, "license": lic, "weights_gb": round(size / 1e9, 2)}
        if info.sha != m["revision"] or info.gated:
            raise RuntimeError(f"{m['name']} : révision ou accès inattendu {res[role]}")
    return res


check("3_model_access", model_access)
CHECKS["3_model_access"]
'''),
    md("""
## 4. Données : splits du module 1 et jeu externe (lecture seule)

Les splits du module 1 sont relus **sans modification**, avec contrôle de leurs empreintes. Le test
historique sert de comparaison **rétrospective** avec le module 1, pas de nouvelle validation
indépendante. La validation contient 21 textes sur 82 liés par composition au train : ses scores sont
optimistes.

Le jeu externe `external_eval_v1` est seulement **vérifié** ici (empreinte). Il n'est utilisé pour aucun
choix et ne sera évalué qu'une fois, à la fin.
"""),
    code(r'''
from sentinelrag.data.splits import _fingerprint, load_splits


def data():
    global SPLITS, EXT
    SPLITS, _ = load_splits(PATHS.splits)
    res = {k: len(v) for k, v in SPLITS.items()}
    ext_dir = PATHS.outputs / "module2" / "external_eval"
    man = load_json(ext_dir / "external_eval_v1_manifest.json")
    EXT = pd.read_csv(ext_dir / "external_eval_v1.csv", keep_default_na=False)
    if _fingerprint(EXT) != man["fingerprint"]:
        raise ValueError("empreinte du jeu externe différente du manifeste")
    res["external_eval_v1"] = {"n": len(EXT), "fingerprint_ok": True}
    return res


check("4_data", data)
CHECKS["4_data"]
'''),
    md("""
## 5. Tokenization des étiquettes dans le contexte exact du chat template

On ne suppose pas qu'une étiquette fait un seul token. Pour chaque tokenizer (0.6B et 1.7B), on
vérifie sur 200 textes du train, avec et sans contexte few-shot :

- que la continuation de chaque étiquette est identique quel que soit le texte ;
- qu'il n'y a pas de fusion de tokens à la frontière prompt / réponse ;
- que les deux réponses diffèrent dès le premier token.
"""),
    code(r'''
from sentinelrag.llm import prompts as P
from sentinelrag.llm.modeling import load_tokenizer

SYS = CFG["prompt"]["system"]
THINK = CFG["prompt"]["enable_thinking"]
assert THINK is False


def tokenization():
    global TOK, CONTS
    texts = SPLITS["train"]["text"].sample(200, random_state=0).tolist()
    fs = P.sample_few_shot(SPLITS["train"], CFG["prompt"]["few_shot_k"], CFG["prompt"]["few_shot_seed"])
    res, conts = {}, {}
    for role in ("smoke", "main"):
        m = CFG["models"][role]
        tok = load_tokenizer(m["name"], m["revision"])
        zero = P.audit_label_tokenization(tok, SYS, texts, THINK)
        few = P.audit_label_tokenization(tok, SYS, texts[:50], THINK, few_shot=fs)
        res[role] = {"zero_shot": zero, "few_shot_ok": few["ok"], "few_shot_issues": few["issues"][:5]}
        conts[role] = P.label_continuations(tok, SYS, THINK)
        if role == "smoke":
            TOK = tok
        if not (zero["ok"] and few["ok"]):
            raise RuntimeError(f"audit de tokenization en échec pour {m['name']}")
    res["same_continuations_both_models"] = conts["smoke"] == conts["main"]
    CONTS = conts["smoke"]
    save_json(res, OUT / "tokenization_audit.json")
    return {"labels": {k: v["tokens"] for k, v in res["smoke"]["zero_shot"]["labels"].items()},
            "prompt_ends_with": res["smoke"]["zero_shot"]["prompt_ends_with"],
            "same_continuations_both_models": res["same_continuations_both_models"]}


check("5_tokenization", tokenization)
CHECKS["5_tokenization"]
'''),
    md("## 6. Longueurs en tokens et troncature (`max_text_tokens`)"),
    code(r'''
def lengths():
    mt = CFG["prompt"]["max_text_tokens"]
    overhead = len(P.encode(TOK, P.render_prompt(TOK, P.build_messages("", SYS), THINK)))
    res = {"max_text_tokens": mt, "template_overhead_tokens": overhead}
    for name, df in [*SPLITS.items(), ("external_eval_v1", EXT)]:
        n = np.array([len(P.encode(TOK, t)) for t in df["text"]])
        res[name] = {"p50": float(np.median(n)), "p95": float(np.percentile(n, 95)), "max": int(n.max()),
                     "truncated": int((n > mt).sum())}
    return res


check("6_lengths", lengths)
pd.DataFrame({k: v for k, v in CHECKS["6_lengths"].items() if isinstance(v, dict)}).T
'''),
    md("## 7. Masquage de la perte sur les tokens du prompt"),
    code(r'''
from sentinelrag.llm import sft


def build_prompt_ids(texts, few_shot=()):
    mt = CFG["prompt"]["max_text_tokens"]
    return [P.encode(TOK, P.render_prompt(TOK, P.build_messages(P.truncate_text(TOK, t, mt)[0], SYS, few_shot), THINK))
            for t in texts]


def masking():
    df = SPLITS["train"].head(20)
    exs = [sft.build_example(p, CONTS[int(y)]) for p, y in zip(build_prompt_ids(df["text"]), df["label"])]
    for e, y in zip(exs, df["label"]):
        sup = [t for t in e["labels"] if t != sft.IGNORE_INDEX]
        assert sup == CONTS[int(y)], "tokens supervisés différents de la réponse attendue"
        assert e["labels"][: len(e["labels"]) - len(sup)] == [sft.IGNORE_INDEX] * (len(e["labels"]) - len(sup))
    b = sft.collate(exs[:4], TOK.pad_token_id)
    return {"examples_checked": len(exs), "supervised_tokens_per_example": sorted({len(c) for c in CONTS.values()}),
            "decoded_supervised_example": TOK.decode([t for t in exs[0]["labels"] if t != sft.IGNORE_INDEX]),
            "padding_labels_ignored": bool((b["labels"][b["attention_mask"] == 0] == sft.IGNORE_INDEX).all())}


check("7_loss_masking", masking)
CHECKS["7_loss_masking"]
'''),
    md("""
## 8. Qwen3-0.6B : chargement, scoring, génération, abstentions, latence

Le **score** est `P(injection) / (P(injection) + P(benign))`, calculé sur les log-probabilités des
séquences de réponse complètes. C'est un score normalisé entre les deux étiquettes, **pas une probabilité
calibrée**. `valid_mass` donne la probabilité totale placée sur les deux réponses autorisées.

En génération libre, une réponse hors format est une **abstention** : elle n'est jamais comptée comme
« bénin ». La politique de sécurité (`fail_closed` par défaut) la traite comme une alerte.

Les quelques exemples de validation utilisés ici servent uniquement à vérifier le code : **ce n'est pas
une évaluation**.
"""),
    code(r'''
from sentinelrag.llm import decision, parsing
from sentinelrag.llm import modeling as M
from sentinelrag.llm import scoring as S

VAL = SPLITS["val"].head(N_EVAL)
VAL_IDS = build_prompt_ids(VAL["text"])


def score_check(model, tag):
    t0 = time.time()
    lp = S.continuation_logprobs(model, VAL_IDS, CONTS, TOK.pad_token_id, CFG["scoring"]["eval_batch_size"])
    sc = S.label_scores(lp)
    return lp, {f"{tag}_scoring_s": round(time.time() - t0, 2),
                f"{tag}_valid_mass_min": float(sc["valid_mass"].min()),
                f"{tag}_scores_first5": np.round(sc["score_injection"][:5], 4).tolist()}


def smoke_fp():
    global MODEL, LP_REF
    M.release()
    t0 = time.time()
    MODEL = M.load_causal_lm(CFG["models"]["smoke"]["name"], CFG["models"]["smoke"]["revision"], SMOKE_PRECISION)
    res = {"precision": SMOKE_PRECISION, "load_s": round(time.time() - t0, 1), **M.memory_snapshot(),
           "param_dtypes": M.dtype_audit(MODEL)}
    LP_REF, r = score_check(MODEL, "batch")
    res.update(r)
    # le score par lots (padding à gauche, logits_to_keep) doit égaler un calcul exemple par exemple
    single = S.continuation_logprobs(MODEL, VAL_IDS[:2], CONTS, TOK.pad_token_id, batch_size=1)
    res["batch_vs_single_max_abs_diff"] = float(np.abs(single - LP_REF[:2]).max())
    prompts = [P.render_prompt(TOK, P.build_messages(t, SYS), THINK) for t in VAL["text"][:4]]
    gen = S.generate_answers(MODEL, TOK, prompts, CFG["generation"]["max_new_tokens"])
    parsed = [parsing.parse_label(g) for g in gen]
    preds = [parsing.resolve_prediction(lab, st, CFG["generation"]["parse_policy"]) for lab, st in parsed]
    res["generation"] = [{"raw": g, "status": st, "decision": "abstention" if p is None else int(p)}
                         for g, (_, st), p in zip(gen, parsed, preds)]
    am = decision.abstention_metrics(VAL["label"][:4], preds)  # démonstration du code, pas une mesure
    res["generation_abstentions"] = {"n_abstentions": am["n_abstentions"], "coverage": am["coverage"],
                                     "security_policy": CFG["generation"]["security_policy"]}
    res["latency"] = S.measure_latency(MODEL, VAL_IDS, CONTS, TOK.pad_token_id, n=10 if HAS_CUDA else 3)
    return res


check("8_smoke_model_fp", smoke_fp)
CHECKS["8_smoke_model_fp"]
'''),
    md("""
## 9. Qwen3-0.6B : diagnostic fp32 / fp16 / NF4 sur les mêmes prompts

Le premier rapport Colab montrait un accord fp16 / NF4 de 68,75 % et un écart de score de 0,79. Pour
savoir si l'écart vient de la quantification ou du code, on score **les mêmes 16 prompts** :

- en **fp32** (référence, 2,4 Go sur le GPU) ;
- en fp16 (§ 8) ;
- en NF4.

Pour chaque prompt, on enregistre les log-probabilités brutes des deux réponses, les scores et les
décisions (`quant_diag_qwen3_0.6B.csv`). On contrôle aussi les valeurs non finies et l'égalité du
score par lots et exemple par exemple. La marge `log P(inj) − log P(ben)` isole un éventuel
**décalage systématique** de NF4.
"""),
    code(r'''
from sentinelrag.llm.diagnostics import compare_logprobs

Y_VAL = VAL["label"].to_numpy()


def precision_table(lps, path):
    t = pd.DataFrame({"text": VAL["text"].str[:80], "label": Y_VAL})
    for prec, lp in lps.items():
        sc = S.label_scores(lp)["score_injection"]
        t[f"{prec}_logp_benign"], t[f"{prec}_logp_injection"] = lp[:, 0], lp[:, 1]
        t[f"{prec}_score"], t[f"{prec}_decision"] = sc, (sc >= .5).astype(int)
    t.to_csv(path, index=False)
    return t


def quant_diag_small():
    globals().pop("MODEL", None)
    M.release()
    sm, res, lps = CFG["models"]["smoke"], {}, {"fp16": LP_REF}
    for prec in ("fp32", "nf4"):
        m = M.load_causal_lm(sm["name"], sm["revision"], prec)
        res[f"{prec}_param_dtypes"] = M.dtype_audit(m)
        lps[prec], r = score_check(m, prec)
        res.update(r)
        single = S.continuation_logprobs(m, VAL_IDS[:2], CONTS, TOK.pad_token_id, batch_size=1)
        res[f"{prec}_batch_vs_single_max_abs_diff"] = float(np.abs(single - lps[prec][:2]).max())
        if prec == "nf4":
            res.update({f"nf4_{k}": v for k, v in M.memory_snapshot().items()})
        del m
        M.release()
    res["fp16_vs_fp32"] = compare_logprobs(lps["fp32"], lps["fp16"], Y_VAL)
    res["nf4_vs_fp32"] = compare_logprobs(lps["fp32"], lps["nf4"], Y_VAL)
    res["nf4_vs_fp16"] = compare_logprobs(lps["fp16"], lps["nf4"], Y_VAL)
    precision_table(lps, OUT / "quant_diag_qwen3_0.6B.csv")
    return res


if HAS_CUDA:
    check("9_quant_diag_0.6B", quant_diag_small)
else:
    skip("9_quant_diag_0.6B", "pas de GPU CUDA (bitsandbytes NF4)")
globals().pop("MODEL", None)
M.release()
{k: v for k, v in CHECKS["9_quant_diag_0.6B"].items() if not k.endswith("dtypes")}
'''),
    md("""
## 10. Qwen3-1.7B (modèle principal) : référence fp32, fp16, NF4, LoRA et stabilité

Chaque étape est un contrôle distinct : un échec n'efface plus les mesures des étapes précédentes.

1. **Référence fp32** (environ 8 Go sur le T4) : scores des 16 prompts.
2. **fp16** puis **NF4** :
   - scores, latence, mémoire, types des paramètres ;
   - comparaison à fp32 (`quant_diag_qwen3_1.7B.csv`) ;
   - ajout de LoRA, avec une passe avant / arrière dont les gradients doivent être finis (aucune mise à
     jour des poids).
3. **Test de stabilité court**, sur le même modèle avec LoRA. Pour chaque learning rate prudent
   (10⁻⁵, 2·10⁻⁵, 5·10⁻⁵, 10⁻⁴), on fait 20 pas depuis les mêmes poids initiaux, avec 2 pas de
   warmup et le GradScaler fp16. Le modèle est entraîné sur `train[0:32]`, et la NLL est suivie sur
   `train[32:64]`, des exemples **du train non entraînés**, jamais la validation ni le test. Le
   contrôle relève :
   - les pas sautés ;
   - les pertes et les valeurs non finies ;
   - l'effondrement (scores quasi constants, NLL proche de ln 2).

**Pourquoi la sonde à un pas était trompeuse.** Sur Colab, elle mesurait la NLL sur les exemples mêmes
du pas, depuis un état initial très biaisé (NLL 9,86). Un seul grand pas d'Adam, qui déplace chaque
paramètre LoRA d'environ ± lr, ramène toutes les réponses vers 50/50 (NLL 0,694 ≈ ln 2). La NLL baisse,
la sonde affiche « stable », mais c'est un **effondrement**. Les pas suivants, de même taille,
dépassent ensuite l'optimum, ce que montre le smoke test à 6 pas (NLL 1,42 → 3,94). Seule une
trajectoire sur plusieurs pas, mesurée sur des exemples non entraînés, permet de distinguer
convergence et divergence.

Ce n'est **ni un entraînement ni un choix d'hyperparamètre** : le learning rate des expériences sera
choisi sur la validation.
"""),
    code(r'''
from sentinelrag.llm.finetune import short_stability_run

ST = CFG["stability_test"]
ST_TRAIN = SPLITS["train"].iloc[: ST["n_train_examples"]]
ST_MON = SPLITS["train"].iloc[ST["n_train_examples"]: ST["n_train_examples"] + ST["n_monitor_examples"]]
ST_EX = [sft.build_example(p, CONTS[int(y)]) for p, y in zip(build_prompt_ids(ST_TRAIN["text"]), ST_TRAIN["label"])]
ST_MON_IDS, ST_MON_Y = build_prompt_ids(ST_MON["text"]), ST_MON["label"].to_numpy()
MAIN = CFG["models"]["main"]
LP_MAIN = {}


def monitor(model):
    lp = S.continuation_logprobs(model, ST_MON_IDS, CONTS, TOK.pad_token_id, CFG["scoring"]["eval_batch_size"])
    sc = S.label_scores(lp)["score_injection"]
    return {"nll": S.answer_nll(lp, ST_MON_Y), "score_mean": float(sc.mean()), "score_std": float(sc.std()),
            "nonfinite": int((~np.isfinite(lp)).sum())}


def main_reference():
    M.release()
    m = M.load_causal_lm(MAIN["name"], MAIN["revision"], "fp32")
    LP_MAIN["fp32"], r = score_check(m, "fp32")
    res = {**r, **M.memory_snapshot(), "param_dtypes": M.dtype_audit(m)}
    del m
    M.release()
    return res


def main_load(prec):
    def run():
        global MAIN_MODEL
        M.release()
        t0 = time.time()
        MAIN_MODEL = M.load_causal_lm(MAIN["name"], MAIN["revision"], prec)
        res = {"load_s": round(time.time() - t0, 1), **M.memory_snapshot(), "param_dtypes": M.dtype_audit(MAIN_MODEL)}
        LP_MAIN[prec], r = score_check(MAIN_MODEL, prec)
        res.update(r)
        res["latency"] = S.measure_latency(MAIN_MODEL, VAL_IDS, CONTS, TOK.pad_token_id, n=10)
        if "fp32" in LP_MAIN:
            res[f"{prec}_vs_fp32"] = compare_logprobs(LP_MAIN["fp32"], LP_MAIN[prec], Y_VAL)
        return res
    return run


def main_lora(prec):
    def run():
        global MAIN_MODEL
        MAIN_MODEL = M.attach_lora(MAIN_MODEL, CFG["lora"], CFG["training"]["gradient_checkpointing"])
        MAIN_MODEL.train()
        dev = next(MAIN_MODEL.parameters()).device
        b = {k: v.to(dev) for k, v in sft.collate(ST_EX[:4], TOK.pad_token_id).items()}
        with torch.autocast("cuda", dtype=torch.float16):
            loss = MAIN_MODEL(**b).loss
        loss.backward()
        grads = [p.grad for p in MAIN_MODEL.parameters() if p.requires_grad and p.grad is not None]
        finite = all(torch.isfinite(g).all().item() for g in grads)
        MAIN_MODEL.zero_grad(set_to_none=True)
        MAIN_MODEL.eval()
        if not (torch.isfinite(loss).item() and finite):
            raise FloatingPointError(f"perte ou gradients non finis (loss {loss.item()})")
        return {"loss_first_batch": float(loss.item()), "n_grad_tensors": len(grads), "grads_finite": finite,
                "trainable_params": M.count_parameters(MAIN_MODEL)["trainable"], **M.memory_snapshot()}
    return run


def main_stability(prec):
    def run():
        tcfg = dict(CFG["training"], batch_size=ST["batch_size"], warmup_ratio=ST["warmup_ratio"])
        rows = short_stability_run(MAIN_MODEL, ST_EX, monitor, tcfg, ST["learning_rates"], ST["n_steps"],
                                   ST["eval_every"], TOK.pad_token_id, seed=CFG["seeds"][0])
        return {"runs": rows, "verdicts": {f"{r['lr']:g}": r["verdict"] for r in rows}}
    return run


if HAS_CUDA:
    check("10_main_fp32_reference", main_reference)
    for prec in ("fp16", "nf4"):
        check(f"10_main_model_{prec}", main_load(prec))
        if CHECKS[f"10_main_model_{prec}"]["status"] == "ok":
            check(f"10_main_lora_{prec}", main_lora(prec))
        else:
            skip(f"10_main_lora_{prec}", "chargement du modèle en échec")
        if CHECKS[f"10_main_lora_{prec}"]["status"] == "ok":
            check(f"10_stability_{prec}", main_stability(prec))
        else:
            skip(f"10_stability_{prec}", "LoRA en échec")
        globals().pop("MAIN_MODEL", None)
        M.release()
    if len(LP_MAIN) == 3:
        precision_table(LP_MAIN, OUT / "quant_diag_qwen3_1.7B.csv")
else:
    for name in ("10_main_fp32_reference", "10_main_model_fp16", "10_main_lora_fp16", "10_stability_fp16",
                 "10_main_model_nf4", "10_main_lora_nf4", "10_stability_nf4"):
        skip(name, "pas de GPU : Qwen3-1.7B et test de stabilité réservés au GPU")
pd.DataFrame([{"precision": k[-4:], "lr": r["lr"], "verdict": r["verdict"], "pas sautés": r["skipped_steps"],
               "NLL (pas 0, 1, 5, 10, 15, 20)": [round(t["nll"], 3) for t in r["trajectory"]],
               "score moyen final": round(r["trajectory"][-1]["score_mean"], 3)}
              for k in ("10_stability_fp16", "10_stability_nf4") for r in CHECKS[k].get("runs", [])])
'''),
    md("""
## 11. Smoke test LoRA / QLoRA sur Qwen3-0.6B

On fait quelques pas d'optimisation sur une poignée d'exemples du train, avec la configuration du
module 2 (learning rate inclus), pour vérifier :

- que la perte reste finie ;
- que l'adaptateur est écrit sur Drive (`epoch_*`, `last/`) ;
- qu'un second appel détecte l'entraînement terminé (reprise) ;
- que l'adaptateur rechargé depuis le disque redonne exactement les mêmes scores.

`stability_warning` signale une NLL des exemples d'entraînement qui a plus que doublé. Avec le learning
rate actuel de la config (2·10⁻⁴), ce warning est **attendu** d'après les mesures locales : c'est une
information, pas un échec du contrôle.

**Ce n'est pas un fine-tuning et ses chiffres ne sont pas des résultats.**
"""),
    code(r'''
from peft import PeftModel

from sentinelrag.llm.finetune import train_adapter


def smoke_train(precision):
    def run():
        M.release()
        out = OUT / "smoke" / precision
        sm = CFG["models"]["smoke"]
        base = M.load_causal_lm(sm["name"], sm["revision"], precision)
        model = M.attach_lora(base, CFG["lora"], CFG["training"]["gradient_checkpointing"])
        tr = SPLITS["train"].head(N_TRAIN)
        tr_ids, y_tr = build_prompt_ids(tr["text"]), tr["label"].to_numpy()
        exs = [sft.build_example(p, CONTS[int(y)]) for p, y in zip(tr_ids, y_tr)]
        nll = lambda mod: S.answer_nll(S.continuation_logprobs(mod, tr_ids, CONTS, TOK.pad_token_id), y_tr)
        nll_before = nll(model)
        tcfg = dict(CFG["training"], batch_size=SMOKE_BS, epochs=1)
        r = train_adapter(model, exs, tcfg, out, TOK.pad_token_id, seed=CFG["seeds"][0], max_steps=MAX_STEPS)
        res = {"precision": precision, "steps": r["global_step"], "skipped_steps": r["skipped_steps"],
               "learning_rate": tcfg["learning_rate"], "train_loss": r["history"][0]["train_loss"],
               "train_time_s": round(r["train_time_s"], 1), "s_per_step": round(r["train_time_s"] / r["global_step"], 2),
               "trainable_params": M.count_parameters(model)["trainable"], **M.memory_snapshot(),
               "saved": sorted(p.name for p in out.iterdir()),
               "smoke_train_nll_before": round(nll_before, 4), "smoke_train_nll_after": round(nll(model), 4)}
        res["stability_warning"] = bool(res["smoke_train_nll_after"] > 2 * res["smoke_train_nll_before"])
        if res["stability_warning"]:
            print("⚠ la NLL des exemples d'entraînement a plus que doublé : learning rate trop élevé pour ce réglage")
        r2 = train_adapter(model, exs, tcfg, out, TOK.pad_token_id, seed=CFG["seeds"][0], max_steps=MAX_STEPS,
                           log_fn=lambda s: None)
        res["second_call_detects_finished"] = bool(r2["finished"] and r2["global_step"] == r["global_step"])
        lp_trained = S.continuation_logprobs(model, VAL_IDS[:4], CONTS, TOK.pad_token_id)
        del model, base
        M.release()
        base = M.load_causal_lm(sm["name"], sm["revision"], precision)
        reloaded = PeftModel.from_pretrained(base, out / "last")
        lp_reloaded = S.continuation_logprobs(reloaded, VAL_IDS[:4], CONTS, TOK.pad_token_id)
        res["reload_max_abs_logprob_diff"] = float(np.abs(lp_trained - lp_reloaded).max())
        res["adapter_mb"] = round(sum(f.stat().st_size for f in (out / "last").glob("adapter_model*")) / 1e6, 1)
        del reloaded, base
        M.release()
        # place sur Drive : une fois les contrôles faits, on ne garde que l'adaptateur final (≈ 40 Mo)
        (out / "last" / "training_state.pt").unlink()
        for d in out.glob("epoch_*"):
            shutil.rmtree(d)
        if not np.isfinite(res["train_loss"]) or res["reload_max_abs_logprob_diff"] > 1e-3:
            raise RuntimeError(f"smoke test incohérent : {res}")
        return res
    return run


check(f"11_smoke_lora_{SMOKE_PRECISION}", smoke_train(SMOKE_PRECISION))
if HAS_CUDA:
    check("11_smoke_qlora_nf4", smoke_train("nf4"))
else:
    skip("11_smoke_qlora_nf4", "pas de GPU CUDA (bitsandbytes NF4)")
{k: CHECKS[k] for k in CHECKS if k.startswith("11_")}
'''),
    md("""
## 12. Rapport et résultats à récupérer

`rapport_verification.json` est écrit dans le dossier de cette exécution. Il contient :

- le verdict ;
- les contrôles réussis, en échec et ignorés ;
- les avertissements ;
- la préparation de l'environnement (torchao) et la précision matérielle ;
- les versions des bibliothèques et les ressources ;
- l'analyse de quantification et les verdicts de stabilité ;
- le détail de chaque contrôle.

Une archive `.zip` du dossier, sans les poids d'adaptateurs, est ensuite proposée au téléchargement.
"""),
    code(r'''
REQUIRED = ["1_hardware", "1b_precision", "2_versions", "3_model_access", "4_data", "5_tokenization",
            "6_lengths", "7_loss_masking", "8_smoke_model_fp", "9_quant_diag_0.6B", "10_main_fp32_reference",
            "10_main_model_fp16", "10_main_lora_fp16", "10_stability_fp16", "10_main_model_nf4",
            "10_main_lora_nf4", "10_stability_nf4", "11_smoke_lora_fp16", "11_smoke_qlora_nf4"]
by = {s: [k for k, v in CHECKS.items() if v["status"] == s] for s in ("ok", "échec", "ignoré")}
missing = [k for k in REQUIRED if CHECKS.get(k, {}).get("status") != "ok"]
quant = {"0.6B": {k: CHECKS.get("9_quant_diag_0.6B", {}).get(k) for k in ("fp16_vs_fp32", "nf4_vs_fp32", "nf4_vs_fp16")},
         "1.7B": {f"{p}_vs_fp32": CHECKS.get(f"10_main_model_{p}", {}).get(f"{p}_vs_fp32") for p in ("fp16", "nf4")}}
stability = {p: [{"lr": r["lr"], "verdict": r["verdict"], "skipped_steps": r["skipped_steps"],
                  "nll_trajectory": [round(t["nll"], 4) for t in r["trajectory"]],
                  "final_score_std": round(r["trajectory"][-1]["score_std"], 4),
                  "train_loss_first_last_max": [r["train_loss_first"], r["train_loss_last"], r["train_loss_max"]]}
                 for r in CHECKS.get(f"10_stability_{p}", {}).get("runs", [])] for p in ("fp16", "nf4")}
warnings = []
for k, v in CHECKS.items():
    if v.get("stability_warning"):
        warnings.append(f"{k} : NLL du smoke test {v['smoke_train_nll_before']} -> {v['smoke_train_nll_after']} "
                        f"(lr {v['learning_rate']})")
    if v.get("skipped_steps"):
        warnings.append(f"{k} : {v['skipped_steps']} pas sauté(s) par le GradScaler fp16")
    for key in [x for x in v if x.endswith("valid_mass_min")]:
        if v[key] < 0.5:
            warnings.append(f"{k} : {key} = {v[key]:.3f} (masse faible sur les réponses autorisées)")
for p, rows in stability.items():
    for r in rows:
        if r["verdict"] != "stable":
            warnings.append(f"stabilité {p}, lr {r['lr']:g} : {r['verdict']} (NLL {r['nll_trajectory']})")
for model_name, comps in quant.items():
    for name, c in comps.items():
        if c and c["decision_agreement"] < 0.9:
            warnings.append(f"quantification {model_name} {name} : accord {c['decision_agreement']:.2%}, "
                            f"décalage moyen de marge {c['margin_shift_mean']:+.2f} nats")
        if c and (c["nonfinite_ref"] or c["nonfinite_other"]):
            warnings.append(f"quantification {model_name} {name} : log-probabilités non finies")
peaks = {k: round(v[x], 2) for k, v in CHECKS.items() for x in v if x == "gpu_peak_allocated_gb"}
report = {
    "rapport": "SentinelRAG AI — module 2 — vérification de l'environnement (notebook 05)",
    "execution": {"run_id": RUN_ID, "runtime": ENV["runtime"], "simulation_hors_colab": SIMULATION,
                  "gpu": CHECKS["1_hardware"].get("gpu"), "duree_totale_s": round(time.time() - T_START, 1),
                  "dossier": str(OUT)},
    "verdict": ("PRÊT : Colab peut exécuter l'environnement du module 2" if not missing and not SIMULATION
                else "NON PRÊT"),
    "controles_requis_non_reussis": missing,
    "resume": {"reussis": by["ok"], "echecs": [{"controle": k, "erreur": CHECKS[k]["error"]} for k in by["échec"]],
               "ignores": [{"controle": k, "raison": CHECKS[k]["reason"]} for k in by["ignoré"]]},
    "avertissements": warnings,
    "preparation_environnement": SETUP_LOG,
    "precision": {k: v for k, v in CHECKS.get("1b_precision", {}).items() if k != "duration_s"},
    "versions": {**CHECKS.get("2_versions", {}).get("versions", {}), "python": sys.version.split()[0]},
    "ressources": {**{k: v for k, v in CHECKS["1_hardware"].items() if k not in ("status", "nvidia_smi_first_lines")},
                   "pic_vram_par_controle_gb": peaks,
                   "duree_par_controle_s": {k: v.get("duration_s") for k, v in CHECKS.items()}},
    "analyse_quantification": quant,
    "stabilite_learning_rate": stability,
    "rappel": "aucun fine-tuning ; chiffres techniques, pas des résultats de classification",
    "details": CHECKS,
}
save_json(report, OUT / "rapport_verification.json")
print("VERDICT :", report["verdict"])
print("réussis :", len(by["ok"]), "| échecs :", len(by["échec"]), "| ignorés :", len(by["ignoré"]))
for w in warnings:
    print("⚠", w)
print("rapport :", OUT / "rapport_verification.json")
'''),
    code(r'''
# Archive du dossier de cette exécution, sans les poids d'adaptateurs (*.safetensors, *.pt)
archive = OUT.parent / f"env_check_{RUN_ID}.zip"
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(OUT.rglob("*")):
        if f.is_file() and f.suffix not in (".safetensors", ".pt"):
            z.write(f, f.relative_to(OUT.parent))
print("archive :", archive, f"({archive.stat().st_size / 1e3:.0f} Ko)")
if IN_COLAB and not SIMULATION:
    from google.colab import files
    files.download(str(archive))  # téléchargement dans le navigateur ; l'archive reste aussi sur Drive
'''),
]

NOTEBOOKS = {"05": ("05_llm_colab_env_check.ipynb", NB05)}

if __name__ == "__main__":
    from notebook06_pilot import NB06  # importe SETUP2 depuis ce module
    from notebook08_09_experiments import NB08, NB09

    NOTEBOOKS["06"] = ("06_llm_pilot_lora_fp16.ipynb", NB06)
    NOTEBOOKS["08"] = ("08_lora_fp16_graines_43_44.ipynb", NB08)
    NOTEBOOKS["09"] = ("09_qlora_nf4_vs_lora.ipynb", NB09)
    from notebook10_final import NB10

    NOTEBOOKS["10"] = ("10_evaluation_finale_VERROUILLEE.ipynb", NB10)
    from notebook11_12 import NB11, NB12

    NOTEBOOKS["11"] = ("11_rag_securise_llm_banc_adversarial.ipynb", NB11)
    NOTEBOOKS["12"] = ("12_benchmark_efficience_fp16_nf4.ipynb", NB12)
    from notebook11bis import NB11BIS

    NOTEBOOKS["11bis"] = ("11bis_evaluation_systeme_politique_v1_v2.ipynb", NB11BIS)
    NB_DIR.mkdir(exist_ok=True)
    for key in sys.argv[1:] or [*NOTEBOOKS, "07"]:
        if key == "07":  # audit CPU autonome : pas d'archive à déposer, copié seul dans dist/
            import shutil

            from notebook07_audit import NB07_NAME, cells as nb07_cells, write_cpu

            (ROOT / "dist" / "colab").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(write_cpu(NB07_NAME, nb07_cells()), ROOT / "dist" / "colab" / NB07_NAME)
            continue
        write(*NOTEBOOKS[key])
