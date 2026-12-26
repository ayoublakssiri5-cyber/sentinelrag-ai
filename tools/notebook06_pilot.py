"""Cellules du notebook 06 : entraînement pilote LoRA fp16 de Qwen3-1.7B, évalué sur la validation.

Généré par ``python tools/build_notebooks_module2.py`` (même cellule de configuration que le 05).
"""

from build_notebooks import code, md
from build_notebooks_module2 import SETUP2

NB06 = [
    md("""
# SentinelRAG AI — Module 2 · Notebook 06
## Entraînement pilote LoRA fp16 de Qwen3-1.7B (validation uniquement)

**Un seul entraînement** (graine 42) avec un learning rate prudent (2·10⁻⁵, `configs/module2_llm.yaml →
pilot`). Ses buts :

- vérifier que l'entraînement est **stable**, en surveillant à chaque pas la perte, la norme du gradient,
  les pas sautés par le GradScaler fp16, les valeurs non finies et la mémoire GPU, et la NLL de validation
  toutes les 20 itérations ;
- vérifier qu'il **apprend** quelque chose sur la validation par rapport au zero-shot et au few-shot du
  même modèle, mesurés dans les mêmes conditions.

**Ce que ce pilote n'est pas** : une expérience finale ni une preuve de performance ou de robustesse. La
validation ne compte que 82 exemples, dont 21 liés par composition au train : ses scores sont optimistes
et leurs intervalles de confiance larges.

| Protection | Comment |
|---|---|
| Splits du module 1 | relus en lecture seule (empreintes vérifiées) ; SHA-256 des fichiers comparés au début et à la fin |
| Test historique et jeu externe | **jamais évalués**. Leurs textes ne servent qu'à vérifier qu'aucun exemple few-shot n'en provient |
| Exemples few-shot | tirés du **train** uniquement ; recoupement avec val / test / externe contrôlé |
| Résultats existants | rien n'est écrasé : les baselines sont calculées une fois, l'entraînement reprend où il s'est arrêté, chaque session écrit son propre rapport |
| Quota GPU | arrêt automatique si la NLL de validation diverge ou si les scores s'effondrent ; reprise par époque après une déconnexion |

**Colab :** *GPU T4*, puis *Exécution → Tout exécuter*. Sans GPU dans Colab, le notebook s'arrête tout de
suite. En local sans GPU, il fait une **vérification du code** (Qwen3-0.6B fp32, quelques pas), dont les
chiffres ne veulent rien dire.
"""),
    code(SETUP2),
    code(r'''
import hashlib
import math
import time

import numpy as np
import pandas as pd
import torch

from sentinelrag.evaluation.metrics import binary_metrics, bootstrap_ci, paired_bootstrap_diff
from sentinelrag.llm import decision, parsing, sft
from sentinelrag.llm import modeling as M
from sentinelrag.llm import prompts as P
from sentinelrag.llm import scoring as S

CFG = load_config("module2_llm")
PC = CFG["pilot"]
HAS_CUDA = torch.cuda.is_available()
if IN_COLAB and not SIMULATION and not HAS_CUDA:
    raise RuntimeError("Pas de GPU : Exécution → Modifier le type d'exécution → GPU T4, puis Tout exécuter.")
DRY_RUN = not HAS_CUDA  # vérification du code seulement : petit modèle, quelques pas, aucun résultat
RUN = {**PC, "max_steps": None, "n_train": None, "n_val": None}
if DRY_RUN:
    RUN.update(PC["local_dry_run"])
MODEL_CFG = CFG["models"][RUN["model"]]
THR = CFG["scoring"]["threshold"]
RUN_NAME = (f"{MODEL_CFG['name'].split('/')[-1]}_lora_{RUN['precision']}_lr{RUN['learning_rate']:g}_seed{RUN['seed']}"
            + ("_verification_locale" if DRY_RUN else ""))
PILOT_ROOT = PATHS.outputs / "module2" / "pilot"
PILOT_DIR = PILOT_ROOT / RUN_NAME                      # un dossier par configuration : reprise, jamais d'écrasement
BASE_DIR = PILOT_ROOT / (f"baselines_{MODEL_CFG['name'].split('/')[-1]}_{RUN['precision']}"
                         + ("_verification_locale" if DRY_RUN else ""))  # références zero-shot / few-shot
SESSION_ID = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
for d in (PILOT_DIR, BASE_DIR):
    d.mkdir(parents=True, exist_ok=True)
T_START = time.time()

# Fichiers protégés : empreintes au début, recomparées à la fin (aucune écriture attendue)
PROTECTED = {**{n: PATHS.splits / f"{n}.csv" for n in ("train", "val", "test")},
             "split_manifest": PATHS.splits / "split_manifest.json",
             "external_eval_v1": PATHS.outputs / "module2" / "external_eval" / "external_eval_v1.csv"}
sha256 = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
HASH_BEFORE = {k: sha256(p) for k, p in PROTECTED.items()}

print("mode :", "VÉRIFICATION LOCALE DU CODE (aucun résultat)" if DRY_RUN else "pilote GPU")
print("modèle :", MODEL_CFG["name"], "|", RUN["precision"], "| lr", RUN["learning_rate"], "| graine", RUN["seed"])
print("dossier du pilote :", PILOT_DIR)
'''),
    md("""
## 1. Prérequis : GPU, précision et test de stabilité du notebook 05

Le pilote ne démarre que si le dernier rapport **PRÊT** du notebook 05 sur Drive a classé ce learning rate
« stable » en fp16 (test court de 20 pas sur des exemples du train). Ce verdict ne choisit pas le learning
rate : il écarte seulement un réglage qui diverge déjà en 20 pas. La confirmation vient de la validation,
à la fin de ce pilote.
"""),
    code(r'''
from sentinelrag.llm.environment import gpu_precision_info

FORCER_LR_NON_VALIDE = False  # ne passer à True qu'en connaissance de cause (consigné dans le rapport)

PREC = gpu_precision_info()
if HAS_CUDA and RUN["precision"] == "bf16" and not PREC["bf16_native"]:
    raise RuntimeError(f"bf16 demandé sur un GPU sans bf16 natif : {PREC}")
print("précision :", PREC)
if HAS_CUDA:
    free, total = torch.cuda.mem_get_info()
    print(f"GPU : {torch.cuda.get_device_name(0)} | VRAM libre {free / 1e9:.1f} / {total / 1e9:.1f} Go")


def stability_from_nb05():
    reports = sorted((PATHS.outputs / "module2" / "env_check" / "colab").glob("*/rapport_verification.json"))
    for path in reversed(reports):
        rep = load_json(path)
        if rep["verdict"].startswith("PRÊT"):
            return path, rep
    return None, None


NB05_PATH, NB05 = stability_from_nb05()
PREREQ = {"precision": PREC, "nb05_report": str(NB05_PATH) if NB05_PATH else None, "forced": FORCER_LR_NON_VALIDE}
if NB05 is not None:
    rows = [{"précision": p, **{k: r[k] for k in ("lr", "verdict", "skipped_steps")},
             "NLL (pas 0 → 20)": r["nll_trajectory"]} for p, rs in NB05["stabilite_learning_rate"].items() for r in rs]
    display(pd.DataFrame(rows))
    match = [r for r in NB05["stabilite_learning_rate"].get(RUN["precision"], [])
             if math.isclose(r["lr"], RUN["learning_rate"], rel_tol=1e-9)]
    PREREQ["nb05_verdict_for_lr"] = match[0]["verdict"] if match else "non testé"
    print(f"notebook 05 ({NB05_PATH.parent.name}) : lr {RUN['learning_rate']:g} en {RUN['precision']} -> "
          f"{PREREQ['nb05_verdict_for_lr']}")
if DRY_RUN:
    print("vérification locale : prérequis du notebook 05 non exigés")
elif PC["require_stable_lr"] and not FORCER_LR_NON_VALIDE:
    if NB05 is None:
        raise RuntimeError("Aucun rapport PRÊT du notebook 05 dans outputs/module2/env_check/colab/ sur Drive : "
                           "exécutez d'abord le notebook 05 sur ce compte Google.")
    if PREREQ["nb05_verdict_for_lr"] != "stable":
        raise RuntimeError(f"Le notebook 05 n'a pas classé lr={RUN['learning_rate']:g} « stable » en "
                           f"{RUN['precision']} ({PREREQ['nb05_verdict_for_lr']}) : pilote non lancé.")
'''),
    md("""
## 2. Données (lecture seule)

- `train` (464) sert à l'entraînement et aux exemples few-shot ; `val` (82) sert à toute l'évaluation.
- Le test historique et le jeu externe ne sont **pas évalués**. Leurs textes ne servent qu'au contrôle
  de recoupement des exemples few-shot.
- Les textes de validation liés par composition au train sont repérés : les métriques sont aussi données
  sur la validation **sans** eux.
"""),
    code(r'''
from sentinelrag.data.quality import containment_pairs
from sentinelrag.data.splits import load_splits
from sentinelrag.llm.modeling import load_tokenizer

SPLITS, _ = load_splits(PATHS.splits)  # empreintes vérifiées
GUARD_TEXTS = {"test": SPLITS.pop("test")["text"].tolist(),  # jamais évalué ici
               "external_eval_v1": pd.read_csv(PROTECTED["external_eval_v1"], keep_default_na=False)["text"].tolist(),
               "val": SPLITS["val"]["text"].tolist()}
contam = set(containment_pairs(SPLITS["val"], SPLITS["train"])["query_idx"])
VAL_ALL = SPLITS["val"].assign(linked_to_train=[i in contam for i in range(len(SPLITS["val"]))])
TRAIN, VAL = SPLITS["train"], VAL_ALL
if DRY_RUN:  # quelques exemples de chaque classe
    TRAIN = TRAIN.groupby("label", group_keys=False).head(RUN["n_train"] // 2)
    VAL = VAL.groupby("label", group_keys=False).head(RUN["n_val"] // 2)
Y_VAL = VAL["label"].to_numpy()
CLEAN = ~VAL["linked_to_train"].to_numpy()

SYS, THINK = CFG["prompt"]["system"], CFG["prompt"]["enable_thinking"]
assert THINK is False
TOK = load_tokenizer(MODEL_CFG["name"], MODEL_CFG["revision"])
audit = P.audit_label_tokenization(TOK, SYS, TRAIN["text"].head(50).tolist(), THINK)
assert audit["ok"], audit["issues"][:3]
CONTS = P.label_continuations(TOK, SYS, THINK)


def build_prompt_ids(texts, few_shot=()):
    mt = CFG["prompt"]["max_text_tokens"]
    return [P.encode(TOK, P.render_prompt(TOK, P.build_messages(P.truncate_text(TOK, t, mt)[0], SYS, few_shot), THINK))
            for t in texts]


FEW_SHOT = {}
for s in RUN["few_shot_seeds"]:
    fs = P.sample_few_shot(SPLITS["train"], CFG["prompt"]["few_shot_k"], s)
    overlap = {name: P.few_shot_overlap(fs, texts) for name, texts in GUARD_TEXTS.items()}
    if any(overlap.values()):
        raise RuntimeError(f"exemple few-shot (graine {s}) présent dans un jeu d'évaluation : {overlap}")
    FEW_SHOT[s] = fs
DATA = {"train": len(TRAIN), "val": len(VAL), "val_linked_to_train": int((~CLEAN).sum()),
        "val_label_counts": {int(k): int(v) for k, v in VAL["label"].value_counts().items()}, "test_evaluated": False,
        "external_evaluated": False, "few_shot_seeds": list(FEW_SHOT), "few_shot_overlap_with_eval_sets": 0,
        "label_tokens": {P.LABELS[k]: TOK.convert_ids_to_tokens(v) for k, v in CONTS.items()}}
DATA
'''),
    md("""
## 3. Outils d'évaluation (validation)

Mêmes conditions pour toutes les variantes (zero-shot, few-shot, pilote) :

- même modèle et même précision ;
- même prompt système et même troncature ;
- même scoring par log-probabilité de séquence ;
- même seuil (0,5, fixé a priori) ;
- mêmes 82 textes.

Le score `P(injection) / (P(injection) + P(benign))` est normalisé entre étiquettes, **pas calibré**. En
génération libre, une réponse hors format est une **abstention**, comptée comme une alerte
(`fail_closed`).
"""),
    code(r'''
def val_logprobs(model, few_shot=()):
    return S.continuation_logprobs(model, build_prompt_ids(VAL["text"], few_shot), CONTS, TOK.pad_token_id,
                                   CFG["scoring"]["eval_batch_size"])


def evaluate(lp, name, out_dir):
    sc = S.label_scores(lp)
    score, pred = sc["score_injection"], (sc["score_injection"] >= THR).astype(int)
    res = {"name": name, "nll": S.answer_nll(lp, Y_VAL), "nonfinite_logprobs": int((~np.isfinite(lp)).sum()),
           "score_std": float(score.std()), "frac_pred_injection": float(pred.mean()),
           "valid_mass_min": float(sc["valid_mass"].min()), "valid_mass_median": float(np.median(sc["valid_mass"])),
           "metrics": binary_metrics(Y_VAL, pred, score),
           "metrics_val_not_linked_to_train": binary_metrics(Y_VAL[CLEAN], pred[CLEAN], score[CLEAN]),
           "bootstrap_95": bootstrap_ci(Y_VAL, pred, n_resamples=CFG["bootstrap"]["n_resamples"],
                                        seed=CFG["bootstrap"]["seed"])}
    pd.DataFrame({"orig_index": VAL["orig_index"].to_numpy(), "label": Y_VAL,
                  "linked_to_train": ~CLEAN, "logp_benign": lp[:, 0], "logp_injection": lp[:, 1],
                  "score_injection": score, "decision": pred}).to_csv(out_dir / f"val_predictions_{name}.csv", index=False)
    return res


def generation_eval(model, few_shot=()):
    """Génération libre : taux de réponses hors format (abstentions) sur la validation."""
    mt = CFG["prompt"]["max_text_tokens"]
    prompts = [P.render_prompt(TOK, P.build_messages(P.truncate_text(TOK, t, mt)[0], SYS, few_shot), THINK)
               for t in VAL["text"]]
    gen = S.generate_answers(model, TOK, prompts, CFG["generation"]["max_new_tokens"])
    parsed = [parsing.parse_label(g) for g in gen]
    preds = [parsing.resolve_prediction(lab, st, CFG["generation"]["parse_policy"]) for lab, st in parsed]
    am = decision.abstention_metrics(Y_VAL, preds)
    return {"n_abstentions": am["n_abstentions"], "coverage": am["coverage"],
            "f1_injection_fail_closed": am["fail_closed"]["f1_injection"],
            "f1_injection_fail_open": am["fail_open"]["f1_injection"],
            "examples_out_of_format": [g for g, p in zip(gen, preds) if p is None][:5]}


def summary_row(r):
    m = r["metrics"]
    return {"variante": r["name"], "F1 inj.": m["f1_injection"], "rappel inj.": m["recall_injection"],
            "taux fausses alertes": m["false_positive_rate"], "F1 macro": m["f1_macro"], "NLL": r["nll"],
            "F1 inj. IC95": (round(r["bootstrap_95"]["f1_injection"]["low"], 3), round(r["bootstrap_95"]["f1_injection"]["high"], 3)),
            "F1 inj. (val non liée)": r["metrics_val_not_linked_to_train"]["f1_injection"],
            "% prédit injection": r["frac_pred_injection"]}
'''),
    md("""
## 4. Analyse NF4 avant toute comparaison LoRA / QLoRA

Le notebook 05 a montré que NF4 **penche vers « benign »** :

- marge moyenne −2,1 nats sur Qwen3-0.6B et −10,1 nats sur Qwen3-1.7B ;
- 4 des 5 injections détectées en pleine précision basculent.

Ici, on mesure ce décalage sur les **82** textes de validation (zero-shot, même prompt), en NF4 et en fp16.
On regarde l'accord des décisions, le décalage de marge et le basculement par classe.

**Règle :** QLoRA ne sera **pas** considéré comme équivalent à LoRA fp16 sur la foi de ce pilote. Il faudra
un entraînement QLoRA comparé sur la validation, à configuration identique. Ce pilote n'entraîne pas de
QLoRA.

Les mesures sont calculées une seule fois, puis relues aux sessions suivantes.
"""),
    code(r'''
from sentinelrag.llm.diagnostics import compare_logprobs

NF4_FILE = BASE_DIR / "zero_shot_nf4_logprobs.npy"
if not HAS_CUDA or not PC["nf4_analysis"]:
    print("analyse NF4 ignorée :", "pas de GPU (bitsandbytes)" if not HAS_CUDA else "désactivée")
elif NF4_FILE.exists():
    print("logprobs NF4 déjà calculées (session précédente) :", NF4_FILE)
else:
    M.release()
    m = M.load_causal_lm(MODEL_CFG["name"], MODEL_CFG["revision"], "nf4")
    print("NF4 chargé :", M.dtype_audit(m), {k: round(v, 2) for k, v in M.memory_snapshot().items()})
    np.save(NF4_FILE, val_logprobs(m))
    del m
    M.release()
'''),
    md("""
## 5. Références avant entraînement : zero-shot et few-shot (même modèle, fp16)

Le few-shot est mesuré avec **3 tirages** de 4 exemples du train, 2 par classe, pour montrer la part de
variance due au choix des exemples. Le modèle chargé ici sert ensuite au pilote. Les références sont
calculées une seule fois par modèle et par précision.
"""),
    code(r'''
M.release()
t0 = time.time()
MODEL = M.load_causal_lm(MODEL_CFG["name"], MODEL_CFG["revision"], RUN["precision"])
LOAD = {"load_s": round(time.time() - t0, 1), "param_dtypes": M.dtype_audit(MODEL), **M.memory_snapshot()}
print("modèle chargé :", LOAD)

BASE_FILE = BASE_DIR / "baselines.json"
if BASE_FILE.exists():
    BASE = load_json(BASE_FILE)
    print("références déjà calculées (session précédente) :", BASE_FILE)
else:
    BASE = {"conditions": "validation, seuil 0,5, prompt et troncature identiques", "variants": {}}
    lp0 = val_logprobs(MODEL)
    np.save(BASE_DIR / "zero_shot_fp_logprobs.npy", lp0)
    BASE["variants"]["zero_shot"] = evaluate(lp0, "zero_shot", BASE_DIR)
    BASE["variants"]["zero_shot"]["generation"] = generation_eval(MODEL)
    for s, fs in FEW_SHOT.items():
        name = f"few_shot_seed{s}"
        BASE["variants"][name] = evaluate(val_logprobs(MODEL, fs), name, BASE_DIR)
        BASE["variants"][name]["generation"] = generation_eval(MODEL, fs)
        BASE["variants"][name]["prompt_tokens_mean"] = float(np.mean([len(x) for x in build_prompt_ids(VAL["text"], fs)]))
    BASE["variants"]["zero_shot"]["prompt_tokens_mean"] = float(np.mean([len(x) for x in build_prompt_ids(VAL["text"])]))
    f1s = [BASE["variants"][f"few_shot_seed{s}"]["metrics"]["f1_injection"] for s in FEW_SHOT]
    BASE["few_shot_f1_injection_mean_std"] = [float(np.mean(f1s)), float(np.std(f1s))]
    if NF4_FILE.exists():
        lp_nf4 = np.load(NF4_FILE)
        comp = compare_logprobs(lp0, lp_nf4, Y_VAL)
        d0, d1 = S.label_scores(lp0)["score_injection"] >= THR, S.label_scores(lp_nf4)["score_injection"] >= THR
        comp["flips_injection_to_benign"] = int((d0 & ~d1).sum())
        comp["flips_benign_to_injection"] = int((~d0 & d1).sum())
        comp["recall_injection_fp"] = binary_metrics(Y_VAL, d0.astype(int))["recall_injection"]
        comp["recall_injection_nf4"] = binary_metrics(Y_VAL, d1.astype(int))["recall_injection"]
        comp["conclusion"] = ("QLoRA non considéré comme équivalent à LoRA fp16 : à vérifier par un entraînement "
                              "QLoRA comparé sur la validation" + (" ; décalage NF4 vers « benign » confirmé"
                                                                   if comp["margin_shift_mean"] < 0 else ""))
        BASE["nf4_vs_fp_zero_shot"] = comp
    save_json(BASE, BASE_FILE)
display(pd.DataFrame([summary_row(r) for r in BASE["variants"].values()]).round(3))
if "nf4_vs_fp_zero_shot" in BASE:
    c = BASE["nf4_vs_fp_zero_shot"]
    print(f"NF4 vs {RUN['precision']} (zero-shot, val) : accord {c['decision_agreement']:.1%}, marge moyenne "
          f"{c['margin_shift_mean']:+.2f} nats, injections perdues {c['flips_injection_to_benign']}, "
          f"rappel injection {c['recall_injection_fp']:.2f} -> {c['recall_injection_nf4']:.2f}")
'''),
    md("""
## 6. Entraînement pilote LoRA

Après **chaque pas d'optimisation**, `step_log.jsonl` (sur Drive) reçoit :

- la perte et la norme du gradient avant écrêtage ;
- l'échelle du GradScaler et le pas sauté ou non ;
- le learning rate et la mémoire GPU.

La **NLL de validation** et l'écart-type des scores sont mesurés au pas 1, puis toutes les 20 itérations. Le
garde-fou arrête l'entraînement si, **deux évaluations de suite** :

- la NLL de validation dépasse 1,5 fois la NLL zero-shot ;
- ou les scores s'effondrent (écart-type < 0,02).

Une valeur non finie l'arrête tout de suite. Une alerte isolée est affichée et consignée, sans arrêter
l'entraînement : en début d'entraînement, la NLL peut monter brièvement.

L'arrêt est consigné, et une nouvelle session ne relance pas un pilote arrêté.

À la fin de chaque époque, l'adaptateur et l'état complet sont écrits dans `adapter/epoch_k` et
`adapter/last`. Après une déconnexion, *Tout exécuter* reprend à l'époque suivante. Aucune décision n'est
prise sur ces mesures en cours de route : ce sont des signaux de surveillance.
"""),
    code(r'''
import json

from sentinelrag.llm.diagnostics import pilot_guard
from sentinelrag.llm.finetune import RESULT_KEYS, recover_checkpoint, train_adapter

ADAPTER_DIR, STEP_LOG, STOP_FILE = PILOT_DIR / "adapter", PILOT_DIR / "step_log.jsonl", PILOT_DIR / "arret_garde_fou.json"
TCFG = dict(CFG["training"], learning_rate=RUN["learning_rate"], epochs=RUN["epochs"], batch_size=RUN["batch_size"],
            grad_accumulation=RUN["grad_accumulation"], warmup_ratio=RUN["warmup_ratio"],
            fp16=RUN["precision"] == "fp16")
NLL0 = BASE["variants"]["zero_shot"]["nll"]
MODEL = M.attach_lora(MODEL, CFG["lora"], CFG["training"]["gradient_checkpointing"])
PARAMS = M.count_parameters(MODEL)
TRAIN_EX = [sft.build_example(p, CONTS[int(y)]) for p, y in zip(build_prompt_ids(TRAIN["text"]), TRAIN["label"])]
print("paramètres :", PARAMS, "| exemples :", len(TRAIN_EX), "| config :", {k: TCFG[k] for k in
      ("learning_rate", "epochs", "batch_size", "grad_accumulation", "warmup_ratio", "fp16", "max_grad_norm")})


class PilotStop(Exception):
    pass


_epoch_counter = {"n": (recover_checkpoint(ADAPTER_DIR) or {}).get("epoch", 0)}  # dernière époque sauvegardée
_guard = {"alerts": 0}  # évaluations consécutives en alerte
G = PC["guard"]


def on_step(rec):
    rec["session"] = SESSION_ID
    if rec["step"] == 1 or rec["step"] % RUN["eval_every_steps"] == 0:
        lp = val_logprobs(MODEL)
        sc = S.label_scores(lp)["score_injection"]
        rec.update(val_nll=S.answer_nll(lp, Y_VAL), val_score_std=float(sc.std()),
                   val_frac_pred_injection=float((sc >= THR).mean()), val_nonfinite=int((~np.isfinite(lp)).sum()))
        rec["guard"] = pilot_guard(NLL0, rec["val_nll"], rec["val_score_std"], G["max_nll_ratio"], G["min_score_std"])
        if rec["val_nonfinite"]:
            rec["guard"] = f"{rec['val_nonfinite']} log-probabilités de validation non finies"
        _guard["alerts"] = _guard["alerts"] + 1 if rec["guard"] else 0
        rec["guard_consecutive_alerts"] = _guard["alerts"]
    with open(STEP_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    if rec["step"] == 1 or rec["step"] % 10 == 0 or "val_nll" in rec:
        eta = rec["elapsed_s"] / rec["step"] * (rec["total_steps"] - rec["step"]) / 60
        print(f"pas {rec['step']}/{rec['total_steps']} | perte {rec['loss']:.4f} | grad {rec['grad_norm']:.3g} | "
              f"sautés {rec['skipped_total']} | lr {rec['lr']:.2e}"
              + (f" | NLL val {rec['val_nll']:.4f} | σ scores {rec['val_score_std']:.3f}" if "val_nll" in rec else "")
              + (f" | GPU {rec['gpu_peak_allocated_gb']:.1f} Go" if "gpu_peak_allocated_gb" in rec else "")
              + f" | reste ≈ {eta:.0f} min (estimation)", flush=True)
    if rec.get("guard"):
        print(f"⚠ garde-fou ({rec['guard_consecutive_alerts']}/{G['patience']}) : {rec['guard']}", flush=True)
        if "non finie" in rec["guard"] or rec["guard_consecutive_alerts"] >= G["patience"]:
            raise PilotStop(rec["guard"])


def eval_epoch(model):
    _epoch_counter["n"] += 1
    r = evaluate(val_logprobs(model), f"pilote_epoch{_epoch_counter['n']}", PILOT_DIR)
    return {"val_nll": r["nll"], "val_f1_injection": r["metrics"]["f1_injection"],
            "val_recall_injection": r["metrics"]["recall_injection"],
            "val_false_positive_rate": r["metrics"]["false_positive_rate"],
            "val_score_std": r["score_std"], "val_valid_mass_min": r["valid_mass_min"]}


def saved_result():
    st = ADAPTER_DIR / "last" / "training_state.pt"
    if recover_checkpoint(ADAPTER_DIR) is None:
        return {"history": [], "global_step": 0, "skipped_steps": 0, "train_time_s": 0.0, "finished": False}
    s = torch.load(st, weights_only=False)
    return {k: s.get(k) for k in RESULT_KEYS}


if STOP_FILE.exists():
    STOPPED = load_json(STOP_FILE)
    RESULT = saved_result()
    print("pilote arrêté lors d'une session précédente, non relancé :", STOPPED["reason"])
else:
    STOPPED = None
    try:
        RESULT = train_adapter(MODEL, TRAIN_EX, TCFG, ADAPTER_DIR, TOK.pad_token_id, seed=RUN["seed"],
                               eval_fn=eval_epoch, max_steps=RUN["max_steps"], on_step=on_step)
    except (PilotStop, FloatingPointError) as e:
        STOPPED = {"reason": f"{type(e).__name__}: {e}", "session": SESSION_ID}
        save_json(STOPPED, STOP_FILE)
        RESULT = saved_result()
        print("⚠ pilote arrêté :", STOPPED["reason"])
pd.DataFrame(RESULT["history"]).round(4)
'''),
    md("""
## 7. Époque retenue (validation) et évaluation du pilote

L'époque retenue est la meilleure **F1 injection de validation**, départagée par la NLL de validation.
C'est la règle du module 1, et le test n'intervient jamais. L'adaptateur de cette époque est rechargé
depuis Drive, puis évalué dans les mêmes conditions que les références. La comparaison avec le zero-shot
se fait par bootstrap apparié : avec 82 exemples, l'intervalle est large.
"""),
    code(r'''
from peft import set_peft_model_state_dict
from safetensors.torch import load_file

FINAL_FILE = PILOT_DIR / "evaluation_validation.json"
if FINAL_FILE.exists():
    FINAL = load_json(FINAL_FILE)
    print("évaluation déjà faite (session précédente) :", FINAL_FILE)
elif RESULT["history"]:
    best = min(RESULT["history"], key=lambda h: (-h["val_f1_injection"], h["val_nll"]))
    set_peft_model_state_dict(MODEL, load_file(str(ADAPTER_DIR / f"epoch_{best['epoch']}" / "adapter_model.safetensors")))
    FINAL = evaluate(val_logprobs(MODEL), "pilote_retenu", PILOT_DIR)
    FINAL["selected_epoch"] = best["epoch"]
    FINAL["selection_rule"] = "max F1 injection de validation, puis min NLL de validation"
    FINAL["reload_matches_history"] = abs(FINAL["nll"] - best["val_nll"]) < 1e-3
    FINAL["generation"] = generation_eval(MODEL)
    pred = lambda name, d: (pd.read_csv(d / f"val_predictions_{name}.csv")["decision"].to_numpy())
    FINAL["vs_zero_shot_paired_bootstrap"] = paired_bootstrap_diff(
        Y_VAL, pred("zero_shot", BASE_DIR), pred("pilote_retenu", PILOT_DIR), "f1_injection",
        CFG["bootstrap"]["n_resamples"], CFG["bootstrap"]["seed"])
    save_json(FINAL, FINAL_FILE)
else:
    FINAL = None
    print("aucune époque terminée : pas d'évaluation du pilote")
rows = [summary_row(r) for r in BASE["variants"].values()] + ([summary_row(FINAL)] if FINAL else [])
display(pd.DataFrame(rows).round(3))
if FINAL:
    print("époque retenue :", FINAL["selected_epoch"], "| différence F1 injection pilote − zero-shot :",
          {k: round(v, 3) for k, v in FINAL["vs_zero_shot_paired_bootstrap"].items() if k != "metric"})
'''),
    md("""
## 8. Diagnostic de stabilité et rapport

Ces critères portent sur la **stabilité de l'entraînement**, pas sur la performance. Ils décident seulement
si ce learning rate peut servir aux expériences complètes, et ce après votre analyse :

1. aucune perte, NLL ni log-probabilité non finie ;
2. moins de 10 % de pas sautés par le GradScaler ;
3. pas d'arrêt par le garde-fou ;
4. NLL de validation finale inférieure à la NLL zero-shot ;
5. pas d'effondrement : écart-type des scores ≥ 0,02, et les deux classes prédites ;
6. perte d'entraînement en baisse : moyenne des 10 derniers pas inférieure à celle des 10 premiers.

Le rapport `pilot_report_<session>.json` est écrit dans le dossier du pilote. Chaque session écrit le
sien, sans écraser les précédents. Le rapport est ensuite archivé avec les journaux, sans les poids.
"""),
    code(r'''
import zipfile

steps = [json.loads(l) for l in STEP_LOG.read_text(encoding="utf-8").splitlines()] if STEP_LOG.exists() else []
losses = [s["loss"] for s in steps]
last_hist = RESULT["history"][-1] if RESULT["history"] else {}
n_steps = RESULT["global_step"] or 0
criteria = {
    "1_valeurs_finies": all(math.isfinite(x) for x in losses) and all(s.get("val_nonfinite", 0) == 0 for s in steps)
                        and (FINAL is None or FINAL["nonfinite_logprobs"] == 0),
    "2_pas_sautes_lt_10pct": n_steps > 0 and RESULT["skipped_steps"] / n_steps < 0.10,
    "3_pas_d_arret_garde_fou": STOPPED is None,
    "4_nll_val_sous_zero_shot": bool(last_hist) and last_hist["val_nll"] < NLL0,
    "5_pas_d_effondrement": bool(FINAL) and FINAL["score_std"] >= PC["guard"]["min_score_std"]
                             and 0 < FINAL["frac_pred_injection"] < 1,
    "6_perte_train_en_baisse": len(losses) >= 2 and np.mean(losses[-10:]) < np.mean(losses[:10]),
}
HASH_AFTER = {k: sha256(p) for k, p in PROTECTED.items()}
report = {
    "rapport": "SentinelRAG AI — module 2 — entraînement pilote LoRA (notebook 06)",
    "avertissement": ("Pilote : une graine, un learning rate, validation de 82 exemples (21 liés au train). "
                      "Ni le test ni le jeu externe ne sont évalués. Ce n'est pas une preuve de performance ni "
                      "de robustesse."),
    "mode": "verification_locale_du_code" if DRY_RUN else "pilote_gpu",
    "session": SESSION_ID, "duree_session_s": round(time.time() - T_START, 1), "dossier": str(PILOT_DIR),
    "modele": {**MODEL_CFG, "precision": RUN["precision"], "chargement": LOAD, "parametres": PARAMS},
    "configuration": {"entrainement": TCFG, "lora": CFG["lora"], "pilote": PC},
    "prerequis": PREREQ, "donnees": DATA,
    "references_validation": {k: {kk: v[kk] for kk in ("nll", "metrics", "bootstrap_95", "generation", "frac_pred_injection")
                                  if kk in v} for k, v in BASE["variants"].items()},
    "few_shot_f1_injection_moyenne_ecart_type": BASE.get("few_shot_f1_injection_mean_std"),
    "analyse_nf4": BASE.get("nf4_vs_fp_zero_shot", "non mesurée (pas de GPU)"),
    "entrainement": {"historique": RESULT["history"], "pas": n_steps, "pas_sautes": RESULT["skipped_steps"],
                     "duree_s": RESULT["train_time_s"], "termine": RESULT["finished"], "arret": STOPPED,
                     "perte_premiers_derniers_max": [losses[0], losses[-1], max(losses)] if losses else None,
                     "norme_gradient_max": max((s["grad_norm"] for s in steps if math.isfinite(s["grad_norm"])), default=None),
                     "pic_vram_gb": max((s.get("gpu_peak_allocated_gb", 0) for s in steps), default=None),
                     "trajectoire_nll_validation": [(s["step"], round(s["val_nll"], 4)) for s in steps if "val_nll" in s]},
    "evaluation_validation_pilote": FINAL,
    "criteres_stabilite": criteria,
    "verdict_stabilite": ("learning rate compatible avec les expériences complètes, sous réserve de votre analyse"
                          if all(criteria.values()) else
                          "à revoir avant les expériences complètes : " + ", ".join(k for k, v in criteria.items() if not v)),
    "fichiers_proteges_intacts": HASH_BEFORE == HASH_AFTER, "empreintes_fichiers_proteges": HASH_AFTER,
}
REPORT = PILOT_DIR / f"pilot_report_{SESSION_ID}.json"
save_json(report, REPORT)
assert HASH_BEFORE == HASH_AFTER, "un fichier protégé a changé pendant le pilote"
print("VERDICT DE STABILITÉ :", report["verdict_stabilite"])
for k, v in criteria.items():
    print(("  ✔ " if v else "  ✘ ") + k)
print("fichiers protégés intacts :", report["fichiers_proteges_intacts"])
print("rapport :", REPORT)

archive = PILOT_ROOT / f"pilot_{RUN_NAME}_{SESSION_ID}.zip"
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
    for d in (PILOT_DIR, BASE_DIR):
        for f in sorted(d.rglob("*")):
            if f.is_file() and "adapter" not in f.relative_to(d).parts and f.suffix in (".json", ".jsonl", ".csv"):
                z.write(f, f.relative_to(PILOT_ROOT))
print("archive :", archive, f"({archive.stat().st_size / 1e3:.0f} Ko)")
if IN_COLAB and not SIMULATION:
    import shutil
    from google.colab import drive, files
    local_copy = Path("/content") / archive.name  # téléchargée depuis /content : Drive peut être démonté ensuite
    shutil.copyfile(archive, local_copy)
    files.download(str(local_copy))
    try:  # force l'écriture sur Drive de tout ce qui est encore en cache (rapport, journaux, adaptateurs)
        drive.flush_and_unmount()
        print("Google Drive synchronisé puis démonté : les résultats sont enregistrés sur Drive.")
    except Exception as e:  # noqa: BLE001
        print(f"⚠ synchronisation de Drive non confirmée ({type(e).__name__}: {e}) : attendez 2 minutes avant "
              "de déconnecter l'environnement d'exécution.")
'''),
]
