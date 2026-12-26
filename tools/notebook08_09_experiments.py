"""Cellules des notebooks 08 (répétabilité LoRA fp16, graines 43 et 44) et 09 (QLoRA NF4).

Générés par ``python tools/build_notebooks_module2.py 08 09`` ; même cellule de configuration (``SETUP2``)
que les notebooks 05 et 06, puis le code du projet (``sentinelrag.llm.experiment``) : la logique n'est pas
dupliquée dans les cellules. Sans GPU (vérification locale), un Qwen3 minuscule aléatoire remplace
Qwen3-1.7B et les sorties vont dans ``outputs/module2/experiments_verification_locale/``.
"""

from build_notebooks import ROOT, code, md
from build_notebooks_module2 import SETUP2

COMMON = r'''
import copy
import hashlib
import json
import math
import time
import zipfile

import numpy as np
import pandas as pd
import torch

from sentinelrag.data.quality import containment_pairs
from sentinelrag.data.splits import load_splits
from sentinelrag.llm import experiment as X
from sentinelrag.llm import modeling as M
from sentinelrag.llm import scoring as S
from sentinelrag.llm.environment import gpu_precision_info

CFG, EXP = load_config("module2_llm"), load_config("module2_experiments")
HAS_CUDA = torch.cuda.is_available()
if IN_COLAB and not SIMULATION and not HAS_CUDA:
    raise RuntimeError("Pas de GPU : Exécution → Modifier le type d'exécution → GPU T4, puis Tout exécuter.")
DRY_RUN = not HAS_CUDA  # vérification du CODE seulement : modèle minuscule aléatoire, chiffres sans aucun sens
SESSION = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
OUT = PATHS.outputs
EXP_ROOT = OUT / (EXP["root"] + ("_verification_locale" if DRY_RUN else ""))
EXP_ROOT.mkdir(parents=True, exist_ok=True)
MAIN = CFG["models"]["main"]
PROTECTED = {**{n: PATHS.splits / f"{n}.csv" for n in ("train", "val", "test")},
             "split_manifest": PATHS.splits / "split_manifest.json",
             "external_eval_v1": OUT / "module2" / "external_eval" / "external_eval_v1.csv"}

CFG_RUN = copy.deepcopy(CFG)  # protocole du pilote, inchangé sur GPU
MAX_STEPS = None
if DRY_RUN:
    from sentinelrag.llm.testing import tiny_loader
    CFG_RUN["pilot"].update(epochs=1, batch_size=2, grad_accumulation=1, eval_every_steps=1)
    CFG_RUN["pilot"]["guard"]["min_score_std"] = -1.0  # modèle aléatoire : scores constants par construction
    CFG_RUN["prompt"]["max_text_tokens"] = 32
    MAX_STEPS = 2

SPLITS, _ = load_splits(PATHS.splits)  # empreintes vérifiées
SPLITS.pop("test")                     # le test n'est ni évalué ni utilisé
contam = set(containment_pairs(SPLITS["val"], SPLITS["train"])["query_idx"])
VAL = SPLITS["val"].assign(linked_to_train=[i in contam for i in range(len(SPLITS["val"]))])
TRAIN = SPLITS["train"]
if DRY_RUN:
    TRAIN = TRAIN.groupby("label", group_keys=False).head(4)
    VAL = VAL.groupby("label", group_keys=False).head(4)
TOK = M.load_tokenizer(MAIN["name"], MAIN["revision"])
EVAL = X.ValEvaluator(TOK, VAL, ~VAL["linked_to_train"].to_numpy(), CFG_RUN, CFG["bootstrap"])
if DRY_RUN:
    LOAD = tiny_loader(TOK, simulate_nf4=True)
else:
    LOAD = lambda precision: M.load_causal_lm(MAIN["name"], MAIN["revision"], precision)  # noqa: E731
PREC = gpu_precision_info()
if HAS_CUDA:
    free, total = torch.cuda.mem_get_info()
    print(f"GPU : {torch.cuda.get_device_name(0)} | VRAM libre {free / 1e9:.1f} / {total / 1e9:.1f} Go")
print("mode :", "VÉRIFICATION LOCALE DU CODE (modèle minuscule aléatoire, aucun résultat)" if DRY_RUN else "GPU")
print("session :", SESSION, "| expériences :", EXP_ROOT)
print("données : train", len(TRAIN), "| val", len(VAL), f"(dont {int(VAL['linked_to_train'].sum())} liés au train) | test : non utilisé")


def nb05_verdict(precision, lr):
    """Verdict du test de stabilité du dernier rapport PRÊT du notebook 05 pour (précision, lr)."""
    for path in sorted((OUT / "module2" / "env_check" / "colab").glob("*/rapport_verification.json"), reverse=True):
        rep = load_json(path)
        if rep["verdict"].startswith("PRÊT"):
            match = [r for r in rep["stabilite_learning_rate"].get(precision, []) if math.isclose(r["lr"], lr, rel_tol=1e-9)]
            return path.parent.name, (match[0]["verdict"] if match else "non testé")
    return None, "aucun rapport PRÊT du notebook 05"


def archive_and_sync(name, patterns=(".json", ".jsonl", ".csv")):
    """Archive des rapports et journaux (jamais les poids), téléchargée ; puis Drive synchronisé et démonté."""
    archive = EXP_ROOT / f"{name}_{SESSION}.zip"
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(EXP_ROOT.rglob("*")):
            if f.is_file() and "adapter" not in f.relative_to(EXP_ROOT).parts and f.suffix in patterns:
                z.write(f, f.relative_to(EXP_ROOT.parent))
    print("archive :", archive, f"({archive.stat().st_size / 1e3:.0f} Ko)")
    if IN_COLAB and not SIMULATION:
        import shutil
        from google.colab import drive, files
        local_copy = Path("/content") / archive.name
        shutil.copyfile(archive, local_copy)
        files.download(str(local_copy))
        try:
            drive.flush_and_unmount()
            print("Google Drive synchronisé puis démonté : les résultats sont enregistrés sur Drive.")
        except Exception as e:  # noqa: BLE001
            print(f"⚠ synchronisation de Drive non confirmée ({type(e).__name__}: {e}) : attendez 2 minutes avant "
                  "de déconnecter l'environnement d'exécution.")
    return archive
'''

PROTECTION_TABLE = """
| Protection | Comment |
|---|---|
| Protocole | celui du pilote (graine 42) : `configs/module2_llm.yaml → pilot`, via `sentinelrag.llm.experiment`. La spécification est figée dans `spec.json` : une reprise avec une autre spécification est **refusée** |
| Reprise | chaque expérience a son dossier ; après une déconnexion, *Tout exécuter* reprend à l'époque suivante, expérience par expérience |
| Écrasement | jamais : adaptateurs par époque, prédictions jamais remplacées, évaluation écrite une fois, un rapport par session, journal `registry.jsonl` en ajout seul |
| Test et jeu externe | **jamais évalués** ; seules leurs empreintes SHA-256 sont comparées au début et à la fin |
| Quota GPU | garde-fou du pilote (NLL de validation, effondrement des scores) ; une expérience arrêtée n'est pas relancée |
"""

NB08 = [
    md(f"""
# SentinelRAG AI — Module 2 · Notebook 08
## Répétabilité LoRA fp16 : graines 43 et 44 (validation uniquement)

Deux entraînements LoRA fp16 de Qwen3-1.7B, **au protocole exact du pilote** (graine 42) : même learning
rate (2·10⁻⁵), mêmes époques, même lot, même garde-fou, même règle de sélection. Seule la graine change.
Les deux graines s'exécutent l'une après l'autre ; chacune a son propre dossier et sa propre reprise.

**Durée estimée** : environ 10 minutes de T4 par graine (pilote : 602 s), soit environ 25 minutes avec le
chargement. **Ce n'est pas une preuve de performance** : 82 textes de validation, dont 21 liés au train.
{PROTECTION_TABLE}
**Colab :** *GPU T4*, puis *Exécution → Tout exécuter*. Sans GPU dans Colab, le notebook s'arrête tout de suite.
"""),
    code(SETUP2),
    code(COMMON),
    md("""
## 1. Prérequis : pilote stable, learning rate « stable » au notebook 05, références fp16 du pilote

Les références zero-shot (NLL du garde-fou, prédictions pour la différence appariée) sont celles du pilote :
même modèle, même révision, même précision, même prompt. Elles sont **relues**, pas recalculées.
"""),
    code(r'''
R = EXP["repetabilite_lora"]
SPECS = [X.spec_from_config(CFG_RUN, "fp16", s) for s in R["seeds"]]
PILOT_DIR = OUT / EXP["references"]["pilot_run"]
BASE_FP16 = OUT / EXP["references"]["fp16"]
PREREQ = {"seeds": R["seeds"], "dry_run": DRY_RUN}
if not DRY_RUN:
    reports = sorted(PILOT_DIR.glob("pilot_report_*.json"))
    if R["require_pilot_stable"]:
        if not reports:
            raise RuntimeError(f"Aucun rapport du pilote dans {PILOT_DIR} : exécutez d'abord le notebook 06.")
        pilot = load_json(reports[-1])
        bad = [k for k, v in pilot["criteres_stabilite"].items() if not v]
        if bad:
            raise RuntimeError(f"Le pilote n'a pas satisfait tous les critères de stabilité : {bad}")
        assert pilot["modele"]["revision"] == MAIN["revision"] and pilot["modele"]["precision"] == "fp16"
        PREREQ["pilote"] = {"rapport": reports[-1].name, "criteres": "6/6"}
    nb05 = nb05_verdict("fp16", SPECS[0].learning_rate)
    PREREQ["nb05"] = nb05
    if R["require_nb05_stable"] and nb05[1] != "stable":
        raise RuntimeError(f"Notebook 05 : lr {SPECS[0].learning_rate:g} en fp16 -> {nb05[1]} ; expériences non lancées.")
    BASE = load_json(BASE_FP16 / "baselines.json")
    NLL0 = BASE["variants"]["zero_shot"]["nll"]
    REF_PRED = BASE_FP16 / "val_predictions_zero_shot.csv"
else:
    NLL0 = S.answer_nll(EVAL.logprobs(LOAD("fp16")), EVAL.y)  # modèle minuscule : NLL zero-shot recalculée
    REF_PRED = None
PREREQ["nll0_zero_shot_fp16"] = NLL0
print(json.dumps(PREREQ, indent=1, ensure_ascii=False, default=str))
for s in SPECS:
    print(s.run_name, "| empreinte de la spécification :", s.fingerprint())
'''),
    md("""
## 2. Entraînements (graine 43 puis graine 44)

Même surveillance que le pilote : journal par pas (`step_log.jsonl`), NLL de validation au pas 1 puis tous
les 20 pas, arrêt après deux alertes consécutives du garde-fou. Une graine arrêtée ou terminée n'est pas
relancée ; la suivante démarre quand même (les graines sont indépendantes).
"""),
    code(r'''
REPORTS = {}
for spec in SPECS:
    print("=" * 100, "\n", spec.run_name, flush=True)
    REPORTS[spec.seed] = X.run_experiment(
        spec, load_model=LOAD, evaluator=EVAL, train_df=TRAIN, root=EXP_ROOT, nll0=NLL0, session=SESSION, cfg=CFG_RUN,
        max_steps=MAX_STEPS, protected=PROTECTED, reference_predictions=REF_PRED,
        extra_report={"notebook": "08_lora_fp16_graines_43_44", "setup": SETUP_LOG, "environnement": ENV, "prerequis": PREREQ})
    r = REPORTS[spec.seed]
    print("verdict de stabilité :", r["verdict_stabilite"], "| fichiers protégés intacts :", r["fichiers_proteges_intacts"])
pd.DataFrame([{"graine": s, "époque retenue": (r["evaluation_validation"] or {}).get("selected_epoch"),
               "F1 inj. val": (r["evaluation_validation"] or {}).get("metrics", {}).get("f1_injection"),
               "pas": r["entrainement"]["pas"], "pas sautés": r["entrainement"]["pas_sautes"],
               "arrêt": r["entrainement"]["arret"], "verdict": r["verdict_stabilite"]} for s, r in REPORTS.items()])
'''),
    md("""
## 3. Comparaison des graines 42, 43 et 44 (validation)

Sur les **mêmes 82 textes** : valeurs par graine, moyenne, écart-type (ddof = 1), intervalle de Student
(indicatif avec 3 valeurs), erreurs communes ou propres à chaque graine, McNemar exact par paire.
La graine 42 est le pilote (prédictions relues depuis Drive).
"""),
    code(r'''
from sentinelrag.evaluation.compare import compare_seeds

def retained_predictions(run_dir, final):
    return pd.read_csv(run_dir / final["predictions_file"]) if final else None

PREDS = {}
pilot_pred = PILOT_DIR / "val_predictions_pilote_retenu.csv"
if not DRY_RUN and pilot_pred.exists():
    PREDS["seed42 (pilote)"] = pd.read_csv(pilot_pred)
for s, r in REPORTS.items():
    df = retained_predictions(Path(r["dossier"]), r["evaluation_validation"])
    if df is not None:
        PREDS[f"seed{s}"] = df
ids = EVAL.val["orig_index"].to_numpy()
for k, df in PREDS.items():
    assert (df["orig_index"].to_numpy() == ids).all(), f"{k} : prédictions non alignées sur la validation"
if len(PREDS) >= 2:
    COMP = compare_seeds(EVAL.y, {k: v["decision"].to_numpy() for k, v in PREDS.items()},
                         {k: v["score_injection"].to_numpy() for k, v in PREDS.items()})
    COMP["avertissement"] = ("Validation saturée (82 textes, 21 liés au train) : la répétabilité mesurée ici porte sur "
                             "ces textes seulement ; ce n'est pas une estimation de performance.")
    COMP["orig_index_erreurs_communes"] = ids[COMP["erreurs"]["communes_a_toutes"]].tolist()
    COMP["orig_index_union_erreurs"] = ids[COMP["erreurs"]["union"]].tolist()
    path = EXP_ROOT / f"comparaison_graines_lora_fp16_{SESSION}.json"
    with open(path, "x", encoding="utf-8") as f:
        json.dump(COMP, f, indent=2, ensure_ascii=False, default=float)
    display(pd.DataFrame({m: {k: round(v[m], 4) for k, v in COMP["par_graine"].items()} for m in COMP["resume"]}))
    display(pd.DataFrame({m: {k: v for k, v in s.items() if k in ("moyenne", "ecart_type", "ic95_student", "min", "max")}
                          for m, s in COMP["resume"].items()}).T)
    print("erreurs communes à toutes les graines (orig_index) :", COMP["orig_index_erreurs_communes"])
    print("union des erreurs (orig_index) :", COMP["orig_index_union_erreurs"])
    display(pd.DataFrame(COMP["paires"]))
    print("écrit :", path)
else:
    print("moins de deux graines évaluées : comparaison non faite")
'''),
    md("""
## 4. Archive et synchronisation

Les rapports, journaux et prédictions (pas les poids) sont archivés dans `outputs/module2/experiments/`,
téléchargés, puis Drive est synchronisé et démonté. Envoyez l'archive pour l'analyse.
"""),
    code(r'''
ARCHIVE = archive_and_sync("lora_fp16_graines_43_44")
'''),
]

NB09 = [
    md(f"""
# SentinelRAG AI — Module 2 · Notebook 09
## QLoRA NF4 de Qwen3-1.7B, comparé à LoRA fp16 (validation uniquement)

**Problème connu, documenté avant l'expérience** : en zero-shot, la quantification NF4 décale les marges
vers « benign » (rappel injection 0,53 → 0,03 sur la validation). L'analyse locale
(`outputs/module2/analysis/nf4/`) montre surtout un **décalage de calibration**, dépendant de la classe,
plutôt qu'une perte de discrimination (AUC 0,972 → 0,945, IC95 de la différence contenant 0). **On ne
suppose pas** que QLoRA reproduira LoRA : ce notebook le mesure.

Contenu :

1. références zero-shot **NF4** sur la validation (une fois) : NLL du garde-fou, latence, mémoire ;
2. entraînement QLoRA au protocole du pilote, **même learning rate prudent** (2·10⁻⁵) et même graine 42 ;
   seule la précision des poids gelés change ;
3. inférence croisée : adaptateur LoRA fp16 (pilote) sur base NF4, et adaptateur QLoRA sur base fp16 ;
4. coût : durée d'entraînement, pic de VRAM, pas sautés, latence d'un texte ;
5. comparaison appariée LoRA fp16 / QLoRA NF4 sur les mêmes 82 textes.

**Durée estimée** : 20 à 30 minutes de T4 (NF4 est plus lent que fp16 à l'entraînement).
{PROTECTION_TABLE}
**Colab :** *GPU T4*, puis *Exécution → Tout exécuter*.
"""),
    code(SETUP2),
    code(COMMON),
    md("""
## 0. Adaptateurs LoRA retenus (graines 42, 43, 44) présents sur Drive, et métadonnées corrigées

Avant tout calcul GPU, pour chaque graine LoRA fp16 : l'adaptateur de l'**époque retenue sur la validation**
(`evaluation_validation.json`) doit exister, être lisible, ne contenir que des valeurs finies et compter le même
nombre de paramètres que le pilote ; `last/` doit être un état terminé. Les SHA-256 sont consignés dans
`experiments/verification_adaptateurs_lora_<session>.json` (création exclusive) : ils serviront au gel du protocole final.

**Correction des métadonnées.** Dans `spec.json`, `spec.training` est une copie des valeurs par défaut de
`configs/module2_llm.yaml → training` (learning rate 2e-4, lot 8 × 1). Ces champs ne sont pas utilisés :
`ExperimentSpec.tcfg()` les remplace par les valeurs du protocole (2e-5, lot 4 × 2, 3 époques). La note
`correction_metadonnees_entrainement.json` est **ajoutée** à chaque dossier (création exclusive) avec les valeurs
effectives et la preuve tirée du journal (learning rate maximal, nombre de pas). `spec.json` et les résultats ne
sont pas modifiés.
"""),
    code(r'''
import hashlib
from safetensors import safe_open

ANNOT = {}
exec(compile(ANNOT_SRC, "annotate_training_metadata.py", "exec"), ANNOT)  # source : tools/annotate_training_metadata.py

LORA_RUNS = {} if DRY_RUN else {42: OUT / EXP["references"]["pilot_run"]}
for s in EXP["repetabilite_lora"]["seeds"]:
    LORA_RUNS[s] = EXP_ROOT / X.spec_from_config(CFG_RUN, "fp16", s).run_name
EXPECTED_PARAMS = None
if not DRY_RUN:
    EXPECTED_PARAMS = load_json(sorted(LORA_RUNS[42].glob("pilot_report_*.json"))[-1])["modele"]["parametres"]["trainable"]


def check_adapter(seed, run_dir):
    rec = {"graine": seed, "experience": run_dir.name, "evaluation_presente": (run_dir / "evaluation_validation.json").exists()}
    if not rec["evaluation_presente"]:
        return {**rec, "ok": False}
    ep = load_json(run_dir / "evaluation_validation.json")["selected_epoch"]
    f = run_dir / "adapter" / f"epoch_{ep}" / "adapter_model.safetensors"
    rec.update(epoque_retenue=ep, fichier=str(f.relative_to(OUT)), present=f.exists())
    if f.exists():
        n, finite = 0, True
        with safe_open(str(f), "pt") as st:
            keys = list(st.keys())
            for k in keys:
                t = st.get_tensor(k)
                n += t.numel()
                finite = finite and bool(torch.isfinite(t).all())
        prog = run_dir / "adapter" / "last" / "progress.json"
        rec.update(tenseurs=len(keys), parametres=n, finis=finite, octets=f.stat().st_size,
                   sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                   last_termine=load_json(prog).get("finished") if prog.exists() else None)
    rec["ok"] = bool(rec["present"] and rec.get("finis") and rec.get("last_termine") is True
                     and (EXPECTED_PARAMS is None or rec.get("parametres") == EXPECTED_PARAMS))
    return rec


ADAPTERS = [check_adapter(s, d) for s, d in LORA_RUNS.items()]
display(pd.DataFrame(ADAPTERS)[[c for c in ("graine", "epoque_retenue", "present", "tenseurs", "parametres", "finis", "last_termine", "ok")
                                 if c in pd.DataFrame(ADAPTERS)]])
with open(EXP_ROOT / f"verification_adaptateurs_lora_{SESSION}.json", "x", encoding="utf-8") as f:
    json.dump({"session": SESSION, "parametres_attendus": EXPECTED_PARAMS, "adaptateurs": ADAPTERS}, f, indent=2, ensure_ascii=False)
bad = [a["experience"] for a in ADAPTERS if not a["ok"]]
if bad:
    raise RuntimeError(f"Adaptateur LoRA retenu manquant ou invalide sur Drive : {bad}. Rien n'est lancé ; vérifiez "
                       "outputs/module2/experiments/ (ou relancez le notebook 08, qui reprend sans réentraîner).")
for s, d in LORA_RUNS.items():
    if (d / "spec.json").exists():  # le pilote (graine 42) n'a pas de spec.json : son rapport donne déjà lr 2e-5
        out = ANNOT["annotate"](d, n_train=len(TRAIN), finished=not DRY_RUN)
        print(f"graine {s} :", f"note écrite ({out.name})" if out else "note déjà présente")
print("adaptateurs LoRA retenus : OK")
'''.replace("ANNOT_SRC", repr((ROOT / "tools" / "annotate_training_metadata.py").read_text(encoding="utf-8")))),
    md("""
## 1. Prérequis et références zero-shot NF4

Le learning rate doit avoir été classé « stable » en NF4 par le notebook 05. Les références NF4 sont
calculées une seule fois dans `outputs/module2/experiments/baselines_Qwen3-1.7B_nf4/`, puis relues.
Contrôle de reproductibilité : les log-probabilités NF4 sont comparées à celles du pilote.
"""),
    code(r'''
Q = EXP["qlora"]
LR = Q["learning_rate"]
PREREQ = {"dry_run": DRY_RUN}
if not DRY_RUN:
    PREREQ["nb05"] = nb05_verdict("nf4", LR)
    if Q["require_nb05_stable"] and PREREQ["nb05"][1] != "stable":
        raise RuntimeError(f"Notebook 05 : lr {LR:g} en NF4 -> {PREREQ['nb05'][1]} ; QLoRA non lancé.")
BASE_NF4 = OUT / (EXP["references"]["nf4"] + ("_verification_locale" if DRY_RUN else ""))
BASE_NF4.mkdir(parents=True, exist_ok=True)
BASE_FILE = BASE_NF4 / "baselines.json"
if BASE_FILE.exists():
    BASE = load_json(BASE_FILE)
    print("références NF4 déjà calculées :", BASE_FILE)
else:
    m = LOAD("nf4")
    BASE = {"conditions": "validation, seuil 0,5, prompt et troncature du pilote, base NF4 (calcul fp16)",
            "memoire_apres_chargement": M.memory_snapshot(), "param_dtypes": M.dtype_audit(m)}
    lp = EVAL.logprobs(m)
    np.save(BASE_NF4 / "zero_shot_nf4_logprobs.npy", lp)
    BASE["zero_shot"] = EVAL.evaluate(lp, "zero_shot", BASE_NF4)
    BASE["zero_shot"]["generation"] = EVAL.generation_eval(m)
    BASE["latence"] = S.measure_latency(m, EVAL.prompt_ids(VAL["text"].head(Q["latency_n"])), EVAL.conts,
                                        TOK.pad_token_id, n=min(Q["latency_n"], len(VAL)))
    pilot_nf4 = OUT / EXP["references"]["fp16"] / "zero_shot_nf4_logprobs.npy"
    if pilot_nf4.exists() and not DRY_RUN:
        BASE["reproductibilite_vs_pilote"] = {"ecart_max_logprob": float(np.abs(np.load(pilot_nf4) - lp).max())}
    with open(BASE_FILE, "x", encoding="utf-8") as f:
        json.dump(BASE, f, indent=2, ensure_ascii=False, default=float)
    del m
    M.release()
NLL0 = BASE["zero_shot"]["nll"]
z = BASE["zero_shot"]["metrics"]
print(f"zero-shot NF4 : NLL {NLL0:.3f} | F1 inj. {z['f1_injection']:.3f} | rappel {z['recall_injection']:.3f} | "
      f"fausses alertes {z['false_positive_rate']:.3f}", "| reproductibilité :", BASE.get("reproductibilite_vs_pilote"))
'''),
    md("""
## 2. Entraînement QLoRA (graine 42 ; 43 et 44 seulement sur décision explicite)

Si le garde-fou arrête l'entraînement, il **n'y a pas de relance automatique** à un autre learning rate :
un repli (1·10⁻⁵, prévu dans `configs/module2_experiments.yaml`) serait une nouvelle expérience, décidée
après lecture du rapport.
"""),
    code(r'''
LANCER_GRAINES_SUPPLEMENTAIRES = False  # True seulement après décision (quota GPU) : graines 43 et 44
seeds = Q["seeds"] + (Q["seeds_if_quota"] if LANCER_GRAINES_SUPPLEMENTAIRES else [])
REPORTS = {}
for seed in seeds:
    spec = X.spec_from_config(CFG_RUN, "nf4", seed, learning_rate=LR)
    print("=" * 100, "\n", spec.run_name, "| spécification", spec.fingerprint(), flush=True)
    REPORTS[seed] = X.run_experiment(
        spec, load_model=LOAD, evaluator=EVAL, train_df=TRAIN, root=EXP_ROOT, nll0=NLL0, session=SESSION, cfg=CFG_RUN,
        max_steps=MAX_STEPS, protected=PROTECTED, reference_predictions=BASE_NF4 / BASE["zero_shot"]["predictions_file"],
        extra_report={"notebook": "09_qlora_nf4", "setup": SETUP_LOG, "environnement": ENV, "prerequis": PREREQ,
                      "rappel_biais_nf4": "décalage zero-shot NF4 vers benign documenté avant l'entraînement"})
    r = REPORTS[seed]
    print("verdict de stabilité :", r["verdict_stabilite"], "| arrêt :", r["entrainement"]["arret"])
    print("entraînement effectif :", {k: spec.tcfg()[k] for k in ("learning_rate", "epochs", "batch_size", "grad_accumulation")},
          "(spec.training contient les valeurs par défaut non utilisées)")
    run_dir = Path(r["dossier"])
    out = ANNOT["annotate"](run_dir, n_train=len(TRAIN), finished=bool(r["entrainement"]["termine"]) and not DRY_RUN)
    print("note de métadonnées :", out.name if out else "déjà présente")
'''),
    md("""
## 3. Inférence croisée et coût d'inférence

- **LoRA fp16 sur base NF4** : l'adaptateur du pilote (époque retenue) appliqué à la base quantifiée. Si le
  décalage vers « benign » réapparaît, il vient de la quantification à l'inférence, pas de l'entraînement.
- **QLoRA sur base fp16** : l'adaptateur QLoRA appliqué à la base non quantifiée.
- **Coût** : chargement, mémoire, latence d'un texte (lot de 1) pour fp16 + LoRA et NF4 + QLoRA.

Inférence seule, sur la validation ; rien n'est entraîné.
"""),
    code(r'''
CROSS, PROFILE = {}, {}
CROSS_DIR = EXP_ROOT / "inference_croisee"
CROSS_DIR.mkdir(exist_ok=True)
q42 = REPORTS.get(42)
q_adapter = (Path(q42["dossier"]) / "adapter" / f"epoch_{q42['evaluation_validation']['selected_epoch']}"
             if q42 and q42["evaluation_validation"] else None)
if DRY_RUN:
    l_adapter = q_adapter  # pas d'adaptateur du pilote en local : l'adaptateur minuscule sert de substitut
else:
    pilot_eval = load_json(OUT / EXP["references"]["pilot_run"] / "evaluation_validation.json")
    l_adapter = OUT / EXP["references"]["pilot_run"] / "adapter" / f"epoch_{pilot_eval['selected_epoch']}"
if Q["cross_precision"] and l_adapter is not None and q_adapter is not None:
    CROSS["lora_fp16_sur_base_nf4"] = X.cross_precision_eval(LOAD, "nf4", l_adapter, EVAL, "lora_fp16_sur_base_nf4", CROSS_DIR, CFG["lora"])
    CROSS["qlora_sur_base_fp16"] = X.cross_precision_eval(LOAD, "fp16", q_adapter, EVAL, "qlora_sur_base_fp16", CROSS_DIR, CFG["lora"])
    n_lat = min(Q["latency_n"], len(VAL))
    PROFILE["fp16_lora"] = X.inference_profile(LOAD, "fp16", l_adapter, EVAL, n_lat)
    PROFILE["nf4_qlora"] = X.inference_profile(LOAD, "nf4", q_adapter, EVAL, n_lat)
pd.DataFrame([{"configuration": k, "F1 inj.": v["metrics"]["f1_injection"], "rappel": v["metrics"]["recall_injection"],
               "fausses alertes": v["metrics"]["false_positive_rate"], "NLL": v["nll"]} for k, v in CROSS.items()])
'''),
    md("""
## 4. Comparaison LoRA fp16 / QLoRA NF4 et rapport

Sur les mêmes 82 textes : métriques, McNemar exact apparié, changements de décision, coût. Les graines
LoRA 43 et 44 sont incluses si le notebook 08 a déjà été exécuté. Le rapport rappelle que la validation est
saturée et qu'aucune conclusion de production ne peut en être tirée.
"""),
    code(r'''
from sentinelrag.evaluation.compare import mcnemar_exact, seed_summary

def load_pred(run_dir, final_name="evaluation_validation.json"):
    f = Path(run_dir) / final_name
    if not f.exists():
        return None, None
    ev = load_json(f)
    return ev, pd.read_csv(Path(run_dir) / ev.get("predictions_file", "val_predictions_pilote_retenu.csv"))

rows, preds = [], {}
lora_runs = {42: OUT / EXP["references"]["pilot_run"]} if not DRY_RUN else {}
for s in (43, 44):
    lora_runs[s] = EXP_ROOT / X.spec_from_config(CFG_RUN, "fp16", s).run_name
for s, d in lora_runs.items():
    ev, df = load_pred(d)
    if ev is not None:
        preds[f"lora_fp16_s{s}"] = df
        rows.append({"modèle": f"LoRA fp16 s{s}", "F1 inj.": ev["metrics"]["f1_injection"], "rappel": ev["metrics"]["recall_injection"],
                     "fausses alertes": ev["metrics"]["false_positive_rate"], "NLL": ev["nll"]})
for s, r in REPORTS.items():
    ev = r["evaluation_validation"]
    if ev:
        preds[f"qlora_nf4_s{s}"] = pd.read_csv(Path(r["dossier"]) / ev["predictions_file"])
        rows.append({"modèle": f"QLoRA NF4 s{s}", "F1 inj.": ev["metrics"]["f1_injection"], "rappel": ev["metrics"]["recall_injection"],
                     "fausses alertes": ev["metrics"]["false_positive_rate"], "NLL": ev["nll"],
                     "pas sautés": r["entrainement"]["pas_sautes"], "durée entraînement s": r["entrainement"]["duree_s"],
                     "pic VRAM entraînement Go": r["entrainement"].get("pic_vram_entrainement_gb")})
display(pd.DataFrame(rows))
PAIRED = {}
ids = EVAL.val["orig_index"].to_numpy()
for a in [k for k in preds if k.startswith("lora")]:
    for b in [k for k in preds if k.startswith("qlora")]:
        ca, cb = preds[a]["decision"].to_numpy() == EVAL.y, preds[b]["decision"].to_numpy() == EVAL.y
        da, db = preds[a]["decision"].to_numpy(), preds[b]["decision"].to_numpy()
        PAIRED[f"{a}__vs__{b}"] = {**mcnemar_exact(ca, cb),
                                   "injection_vers_benign": ids[(da == 1) & (db == 0)].tolist(),
                                   "benign_vers_injection": ids[(da == 0) & (db == 1)].tolist()}
display(pd.DataFrame(PAIRED).T)
COMPARISON = {
    "rapport": "SentinelRAG AI — module 2 — QLoRA NF4 contre LoRA fp16 (notebook 09)",
    "avertissement": ("Validation de 82 textes, saturée, liée en partie au train ; ni le test ni le jeu externe ne sont évalués. "
                      "Ne pas présenter comme une preuve de performance ni de robustesse."),
    "session": SESSION, "dry_run": DRY_RUN, "prerequis": PREREQ, "references_nf4": BASE, "tableau": rows,
    "apparie": PAIRED, "inference_croisee": CROSS, "profil_inference": PROFILE, "verification_adaptateurs_lora": ADAPTERS,
    "entrainement_effectif_qlora": X.spec_from_config(CFG_RUN, "nf4", Q["seeds"][0], learning_rate=LR).tcfg(),
    "note_metadonnees": "spec.training = valeurs par défaut non utilisées ; voir correction_metadonnees_entrainement.json",
    "lora_seeds_f1": seed_summary([r["F1 inj."] for r in rows if r["modèle"].startswith("LoRA")]),
    "qlora_seeds_f1": seed_summary([r["F1 inj."] for r in rows if r["modèle"].startswith("QLoRA")]),
}
path = EXP_ROOT / f"comparaison_lora_qlora_{SESSION}.json"
with open(path, "x", encoding="utf-8") as f:
    json.dump(COMPARISON, f, indent=2, ensure_ascii=False, default=float)
print("écrit :", path)
ARCHIVE = archive_and_sync("qlora_nf4")
'''),
]
