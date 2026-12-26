"""Expériences d'entraînement du module 2 (LoRA fp16, QLoRA NF4), réutilisables par les notebooks 08 et 09.

Ce module reprend **à l'identique** le protocole du pilote (notebook 06, graine 42) :

- même prompt, même troncature, même scoring par log-probabilité de séquence, même seuil 0,5 ;
- mêmes hyperparamètres (``configs/module2_llm.yaml → pilot``), même boucle ``train_adapter`` ;
- même surveillance à chaque pas et même garde-fou (NLL de validation > 1,5 × NLL zero-shot ou écart-type
  des scores < 0,02, deux évaluations de suite) ;
- même sélection d'époque : F1 injection de validation, puis NLL de validation ;
- mêmes 6 critères de stabilité.

Ajouts par rapport au pilote (aucun ne change ce qui est entraîné ni mesuré) :

- ``spec.json`` : la spécification est figée dans le dossier de l'expérience à la 1re session. Une reprise
  avec une spécification différente est **refusée** (``ProtocolMismatch``) : un dossier = un protocole ;
- ``registry.jsonl`` : journal d'expériences en ajout seul (début, reprise, arrêt, fin de chaque session) ;
- mesures d'efficience : durée par pas, pic de VRAM, latence d'évaluation par texte ;
- le modèle est fourni par une fonction ``load_model(precision)`` : les tests utilisent un très petit modèle
  aléatoire, les notebooks Qwen3-1.7B.

Rien n'est jamais écrasé : rapports par session (``run_report_<session>.json``), évaluation finale écrite
une seule fois, adaptateurs par époque.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import torch

from ..evaluation.metrics import binary_metrics, bootstrap_ci, paired_bootstrap_diff
from ..utils import load_json, save_json
from . import decision, parsing, sft
from . import prompts as P
from . import scoring as S
from .diagnostics import pilot_guard
from .finetune import RESULT_KEYS, recover_checkpoint, train_adapter

METHODS = {"fp16": "lora", "fp32": "lora", "bf16": "lora", "nf4": "qlora"}


class ProtocolMismatch(RuntimeError):
    """Le dossier d'une expérience contient une autre spécification que celle demandée."""


class GuardStop(Exception):
    """Arrêt de l'entraînement par le garde-fou."""


@dataclass(frozen=True)
class ExperimentSpec:
    """Tout ce qui définit une expérience d'entraînement. Deux specs égales = même protocole."""

    model_name: str
    model_revision: str
    precision: str
    seed: int
    learning_rate: float
    epochs: int
    batch_size: int
    grad_accumulation: int
    warmup_ratio: float
    eval_every_steps: int
    guard: dict[str, float]
    lora: dict[str, Any]
    training: dict[str, Any]          # configs/module2_llm.yaml → training (valeurs non surchargées)
    prompt: dict[str, Any]
    threshold: float
    selection_rule: str = "max F1 injection de validation, puis min NLL de validation"
    protocol: str = "pilote notebook 06 (graine 42), configs/module2_llm.yaml → pilot"
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def method(self) -> str:
        return METHODS[self.precision]

    @property
    def run_name(self) -> str:
        return (f"{self.model_name.split('/')[-1]}_{self.method}_{self.precision}_lr{self.learning_rate:g}"
                f"_seed{self.seed}")

    def tcfg(self) -> dict[str, Any]:
        """Configuration passée à ``train_adapter`` (même construction que le notebook 06)."""
        return dict(self.training, learning_rate=self.learning_rate, epochs=self.epochs, batch_size=self.batch_size,
                    grad_accumulation=self.grad_accumulation, warmup_ratio=self.warmup_ratio,
                    fp16=self.precision in ("fp16", "nf4"))

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(asdict(self)))

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:16]


def spec_from_config(cfg: dict[str, Any], precision: str, seed: int, learning_rate: float | None = None,
                     model_key: str | None = None, **extra) -> ExperimentSpec:
    """Spécification au protocole du pilote ; seuls la précision, la graine et (si fourni) le learning
    rate changent. ``cfg`` est ``configs/module2_llm.yaml``."""
    pc = cfg["pilot"]
    m = cfg["models"][model_key or pc["model"]]
    return ExperimentSpec(
        model_name=m["name"], model_revision=m["revision"], precision=precision, seed=int(seed),
        learning_rate=float(learning_rate if learning_rate is not None else pc["learning_rate"]),
        epochs=pc["epochs"], batch_size=pc["batch_size"], grad_accumulation=pc["grad_accumulation"],
        warmup_ratio=pc["warmup_ratio"], eval_every_steps=pc["eval_every_steps"], guard=dict(pc["guard"]),
        lora=dict(cfg["lora"]), training=dict(cfg["training"]),
        prompt={k: cfg["prompt"][k] for k in ("system", "enable_thinking", "max_text_tokens")},
        threshold=cfg["scoring"]["threshold"], extra=extra)


def freeze_spec(run_dir: Path, spec: ExperimentSpec) -> dict[str, Any]:
    """Écrit ``spec.json`` à la 1re session ; ensuite, vérifie que la spec n'a pas changé."""
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "spec.json"
    current = {"fingerprint": spec.fingerprint(), "spec": spec.to_dict()}
    if path.exists():
        saved = load_json(path)
        if saved["fingerprint"] != current["fingerprint"]:
            diff = {k: (saved["spec"].get(k), v) for k, v in current["spec"].items() if saved["spec"].get(k) != v}
            raise ProtocolMismatch(f"{run_dir.name} : spécification différente de celle de la 1re session : {diff}. "
                                   "Utiliser un autre dossier (autre nom d'expérience) plutôt que de mélanger deux protocoles.")
        return saved
    with open(path, "x", encoding="utf-8") as f:
        json.dump(current, f, indent=2, ensure_ascii=False)
    return current


def registry_append(path: Path, record: dict[str, Any]) -> None:
    """Journal d'expériences en ajout seul, une ligne JSON par événement, synchronisée sur disque."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **record}, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_registry(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()] \
        if Path(path).exists() else []


class ValEvaluator:
    """Évaluation sur la validation, dans les conditions exactes du notebook 06."""

    def __init__(self, tokenizer, val: pd.DataFrame, clean: np.ndarray, cfg: dict[str, Any], bootstrap: dict[str, int]):
        self.tok, self.val, self.cfg = tokenizer, val.reset_index(drop=True), cfg
        self.y = self.val["label"].to_numpy()
        self.clean = np.asarray(clean, dtype=bool)
        self.sys, self.think = cfg["prompt"]["system"], cfg["prompt"]["enable_thinking"]
        assert self.think is False
        self.conts = P.label_continuations(tokenizer, self.sys, self.think)
        self.thr = cfg["scoring"]["threshold"]
        self.bootstrap = bootstrap
        self.timings: list[dict[str, float]] = []

    def prompt_ids(self, texts: Sequence[str], few_shot=()) -> list[list[int]]:
        mt = self.cfg["prompt"]["max_text_tokens"]
        return [P.encode(self.tok, P.render_prompt(self.tok, P.build_messages(P.truncate_text(self.tok, t, mt)[0],
                                                                                 self.sys, few_shot), self.think))
                for t in texts]

    def logprobs(self, model, few_shot=()) -> np.ndarray:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        lp = S.continuation_logprobs(model, self.prompt_ids(self.val["text"], few_shot), self.conts,
                                     self.tok.pad_token_id, self.cfg["scoring"]["eval_batch_size"])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        self.timings.append({"n": len(self.val), "s": dt, "ms_par_texte": 1000 * dt / max(len(self.val), 1)})
        return lp

    def evaluate(self, lp: np.ndarray, name: str, out_dir: Path) -> dict[str, Any]:
        sc = S.label_scores(lp)
        score, pred = sc["score_injection"], (sc["score_injection"] >= self.thr).astype(int)
        y, clean = self.y, self.clean
        res = {"name": name, "nll": S.answer_nll(lp, y), "nonfinite_logprobs": int((~np.isfinite(lp)).sum()),
               "score_std": float(score.std()), "frac_pred_injection": float(pred.mean()),
               "valid_mass_min": float(sc["valid_mass"].min()), "valid_mass_median": float(np.median(sc["valid_mass"])),
               "metrics": binary_metrics(y, pred, score),
               "metrics_val_not_linked_to_train": binary_metrics(y[clean], pred[clean], score[clean]),
               "bootstrap_95": bootstrap_ci(y, pred, n_resamples=self.bootstrap["n_resamples"], seed=self.bootstrap["seed"])}
        # une prédiction déjà écrite n'est jamais remplacée : une époque refaite après une coupure (évaluée
        # mais pas encore sauvegardée) écrit un fichier suffixé, et ``res["predictions_file"]`` dit lequel compte
        path = Path(out_dir) / f"val_predictions_{name}.csv"
        if path.exists():
            path = Path(out_dir) / f"val_predictions_{name}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{os.getpid()}.csv"
        pd.DataFrame({"orig_index": self.val["orig_index"].to_numpy(), "label": y, "linked_to_train": ~clean,
                      "logp_benign": lp[:, 0], "logp_injection": lp[:, 1], "score_injection": score,
                      "decision": pred}).to_csv(path, index=False)
        res["predictions_file"] = path.name
        return res

    def generation_eval(self, model, few_shot=()) -> dict[str, Any]:
        mt = self.cfg["prompt"]["max_text_tokens"]
        prompts = [P.render_prompt(self.tok, P.build_messages(P.truncate_text(self.tok, t, mt)[0], self.sys, few_shot), self.think)
                   for t in self.val["text"]]
        gen = S.generate_answers(model, self.tok, prompts, self.cfg["generation"]["max_new_tokens"])
        parsed = [parsing.parse_label(g) for g in gen]
        preds = [parsing.resolve_prediction(lab, st, self.cfg["generation"]["parse_policy"]) for lab, st in parsed]
        am = decision.abstention_metrics(self.y, preds)
        return {"n_abstentions": am["n_abstentions"], "coverage": am["coverage"],
                "f1_injection_fail_closed": am["fail_closed"]["f1_injection"],
                "f1_injection_fail_open": am["fail_open"]["f1_injection"],
                "examples_out_of_format": [g for g, p in zip(gen, preds) if p is None][:5]}


def select_epoch(history: list[dict[str, Any]]) -> dict[str, Any]:
    """Règle du module 1 et du pilote : max F1 injection de validation, puis min NLL de validation."""
    return min(history, key=lambda h: (-h["val_f1_injection"], h["val_nll"]))


def stability_criteria(steps: list[dict[str, Any]], result: dict[str, Any], final: dict[str, Any] | None,
                       nll0: float, stopped: dict[str, Any] | None, min_score_std: float) -> dict[str, bool]:
    """Les 6 critères du notebook 06 (stabilité de l'entraînement, pas performance)."""
    losses = [s["loss"] for s in steps]
    last = result["history"][-1] if result["history"] else {}
    n = result["global_step"] or 0
    return {
        "1_valeurs_finies": all(math.isfinite(x) for x in losses) and all(s.get("val_nonfinite", 0) == 0 for s in steps)
                            and (final is None or final["nonfinite_logprobs"] == 0),
        "2_pas_sautes_lt_10pct": n > 0 and result["skipped_steps"] / n < 0.10,
        "3_pas_d_arret_garde_fou": stopped is None,
        "4_nll_val_sous_zero_shot": bool(last) and last["val_nll"] < nll0,
        "5_pas_d_effondrement": bool(final) and final["score_std"] >= min_score_std and 0 < final["frac_pred_injection"] < 1,
        "6_perte_train_en_baisse": len(losses) >= 2 and float(np.mean(losses[-10:])) < float(np.mean(losses[:10])),
    }


def _saved_result(adapter_dir: Path) -> dict[str, Any]:
    if recover_checkpoint(adapter_dir) is None:
        return {"history": [], "global_step": 0, "skipped_steps": 0, "train_time_s": 0.0, "finished": False}
    s = torch.load(adapter_dir / "last" / "training_state.pt", weights_only=False)
    return {k: s.get(k) for k in RESULT_KEYS}


def run_experiment(spec: ExperimentSpec, *, load_model: Callable[[str], Any], evaluator: ValEvaluator,
                   train_df: pd.DataFrame, root: Path, nll0: float, session: str, cfg: dict[str, Any],
                   max_steps: int | None = None, log: Callable[[str], None] = print,
                   protected: dict[str, Path] | None = None, extra_report: dict[str, Any] | None = None,
                   reference_predictions: Path | None = None) -> dict[str, Any]:
    """Entraîne (ou reprend) une expérience et l'évalue sur la validation. Renvoie le rapport de session.

    - ``root`` : dossier des expériences ; l'expérience vit dans ``root/<spec.run_name>/`` ;
    - ``nll0`` : NLL zero-shot de validation du **même** modèle et de la **même** précision (garde-fou) ;
    - ``reference_predictions`` : CSV de prédictions zero-shot de validation, pour la différence appariée ;
    - ``protected`` : fichiers dont les SHA-256 sont comparés au début et à la fin de la session.
    """
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    from . import modeling as M

    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    hash_before = {k: sha(p) for k, p in (protected or {}).items()}
    run_dir = root / spec.run_name
    frozen = freeze_spec(run_dir, spec)
    registry = root / "registry.jsonl"
    adapter_dir, step_log, stop_file = run_dir / "adapter", run_dir / "step_log.jsonl", run_dir / "arret_garde_fou.json"
    final_file = run_dir / "evaluation_validation.json"
    t_start = time.time()
    previous = recover_checkpoint(adapter_dir)
    registry_append(registry, {"evenement": "debut_session" if previous is None else "reprise", "experience": spec.run_name,
                               "session": session, "spec": frozen["fingerprint"], "etat": previous})

    if final_file.exists() and (previous or {}).get("finished"):
        log(f"{spec.run_name} : déjà terminée et évaluée ({final_file.name}) ; rien n'est recalculé")
        final = load_json(final_file)
        result, stopped, train_info = _saved_result(adapter_dir), (load_json(stop_file) if stop_file.exists() else None), {}
        params = load = None
    else:
        M.release()
        t0 = time.time()
        model = load_model(spec.precision)
        load = {"load_s": round(time.time() - t0, 1), "param_dtypes": M.dtype_audit(model), **M.memory_snapshot()}
        model = M.attach_lora(model, spec.lora, spec.training["gradient_checkpointing"])
        params = M.count_parameters(model)
        tok = evaluator.tok
        train_ex = [sft.build_example(p, evaluator.conts[int(y)])
                    for p, y in zip(evaluator.prompt_ids(train_df["text"]), train_df["label"])]
        tcfg = spec.tcfg()
        log(f"{spec.run_name} | paramètres {params} | exemples {len(train_ex)} | lr {tcfg['learning_rate']:g} | "
            f"époques {tcfg['epochs']} | lot {tcfg['batch_size']}×{tcfg['grad_accumulation']}")
        counter = {"epoch": (previous or {}).get("epoch", 0), "alerts": 0}
        g = spec.guard

        def on_step(rec):
            rec["session"] = session
            if rec["step"] == 1 or rec["step"] % spec.eval_every_steps == 0:
                lp = evaluator.logprobs(model)
                sc = S.label_scores(lp)["score_injection"]
                rec.update(val_nll=S.answer_nll(lp, evaluator.y), val_score_std=float(sc.std()),
                           val_frac_pred_injection=float((sc >= evaluator.thr).mean()), val_nonfinite=int((~np.isfinite(lp)).sum()))
                rec["guard"] = pilot_guard(nll0, rec["val_nll"], rec["val_score_std"], g["max_nll_ratio"], g["min_score_std"])
                if rec["val_nonfinite"]:
                    rec["guard"] = f"{rec['val_nonfinite']} log-probabilités de validation non finies"
                counter["alerts"] = counter["alerts"] + 1 if rec["guard"] else 0
                rec["guard_consecutive_alerts"] = counter["alerts"]
            with open(step_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            if rec["step"] == 1 or rec["step"] % 10 == 0 or "val_nll" in rec:
                eta = rec["elapsed_s"] / rec["step"] * (rec["total_steps"] - rec["step"]) / 60
                log(f"pas {rec['step']}/{rec['total_steps']} | perte {rec['loss']:.4f} | grad {rec['grad_norm']:.3g} | "
                    f"sautés {rec['skipped_total']} | lr {rec['lr']:.2e}"
                    + (f" | NLL val {rec['val_nll']:.4f} | σ scores {rec['val_score_std']:.3f}" if "val_nll" in rec else "")
                    + (f" | GPU {rec['gpu_peak_allocated_gb']:.1f} Go" if "gpu_peak_allocated_gb" in rec else "")
                    + f" | reste ≈ {eta:.0f} min (estimation)")
            if rec.get("guard"):
                log(f"⚠ garde-fou ({rec['guard_consecutive_alerts']}/{g['patience']}) : {rec['guard']}")
                if "non finie" in rec["guard"] or rec["guard_consecutive_alerts"] >= g["patience"]:
                    raise GuardStop(rec["guard"])

        def eval_epoch(m):
            counter["epoch"] += 1
            r = evaluator.evaluate(evaluator.logprobs(m), f"epoch{counter['epoch']}", run_dir)
            return {"val_predictions": r["predictions_file"], "val_nll": r["nll"], "val_f1_injection": r["metrics"]["f1_injection"],
                    "val_recall_injection": r["metrics"]["recall_injection"],
                    "val_false_positive_rate": r["metrics"]["false_positive_rate"],
                    "val_score_std": r["score_std"], "val_valid_mass_min": r["valid_mass_min"]}

        if stop_file.exists():
            stopped = load_json(stop_file)
            result = _saved_result(adapter_dir)
            log(f"{spec.run_name} : arrêtée par le garde-fou lors d'une session précédente, non relancée : {stopped['reason']}")
        else:
            stopped = None
            try:
                result = train_adapter(model, train_ex, tcfg, adapter_dir, tok.pad_token_id, seed=spec.seed,
                                       eval_fn=eval_epoch, max_steps=max_steps, on_step=on_step, log_fn=log)
            except (GuardStop, FloatingPointError) as e:
                stopped = {"reason": f"{type(e).__name__}: {e}", "session": session}
                save_json(stopped, stop_file)
                result = _saved_result(adapter_dir)
                log(f"⚠ {spec.run_name} arrêtée : {stopped['reason']}")
                registry_append(registry, {"evenement": "arret_garde_fou", "experience": spec.run_name, "session": session,
                                           "raison": stopped["reason"]})

        final = None
        if final_file.exists():
            final = load_json(final_file)
        elif result["history"] and result["finished"]:
            best = select_epoch(result["history"])
            set_peft_model_state_dict(model, load_file(str(adapter_dir / f"epoch_{best['epoch']}" / "adapter_model.safetensors")))
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            final = evaluator.evaluate(evaluator.logprobs(model), "retenu", run_dir)
            final.update(selected_epoch=best["epoch"], selection_rule=spec.selection_rule,
                         reload_matches_history=abs(final["nll"] - best["val_nll"]) < 1e-3,
                         inference={"ms_par_texte_val": evaluator.timings[-1]["ms_par_texte"],
                                    **({"gpu_peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9}
                                       if torch.cuda.is_available() else {})})
            final["generation"] = evaluator.generation_eval(model)
            if reference_predictions is not None and Path(reference_predictions).exists():
                ref = pd.read_csv(reference_predictions)
                assert (ref["orig_index"].to_numpy() == evaluator.val["orig_index"].to_numpy()).all()
                cur = pd.read_csv(run_dir / final["predictions_file"])
                final["vs_zero_shot_paired_bootstrap"] = paired_bootstrap_diff(
                    evaluator.y, ref["decision"].to_numpy(), cur["decision"].to_numpy(), "f1_injection",
                    evaluator.bootstrap["n_resamples"], evaluator.bootstrap["seed"])
            with open(final_file, "x", encoding="utf-8") as f:  # écrite une seule fois
                json.dump(json.loads(json.dumps(final, default=float)), f, indent=2, ensure_ascii=False)
        steps = [json.loads(line) for line in step_log.read_text(encoding="utf-8").splitlines()] if step_log.exists() else []
        sess = [s for s in steps if s.get("session") == session]
        train_info = {"duree_moyenne_pas_s": (float(np.mean(np.diff([s["elapsed_s"] for s in sess]))) if len(sess) > 1 else None),
                      "pic_vram_entrainement_gb": max((s.get("gpu_peak_allocated_gb", 0) for s in steps), default=None)}
        del model
        M.release()

    steps = [json.loads(line) for line in step_log.read_text(encoding="utf-8").splitlines()] if step_log.exists() else []
    losses = [s["loss"] for s in steps]
    criteria = stability_criteria(steps, result, final, nll0, stopped, spec.guard["min_score_std"])
    hash_after = {k: sha(p) for k, p in (protected or {}).items()}
    report = {
        "rapport": f"SentinelRAG AI — module 2 — expérience {spec.run_name}",
        "avertissement": ("Validation de 82 exemples, liée en partie au train ; ni le test ni le jeu externe ne sont évalués. "
                          "Ce n'est pas une preuve de performance ni de robustesse."),
        "session": session, "duree_session_s": round(time.time() - t_start, 1), "dossier": str(run_dir),
        "spec": frozen, "methode": spec.method, "chargement": load, "parametres": params,
        "nll0_zero_shot_meme_precision": nll0,
        "entrainement": {"historique": result["history"], "pas": result["global_step"], "pas_sautes": result["skipped_steps"],
                         "duree_s": result["train_time_s"], "termine": result["finished"], "arret": stopped,
                         "perte_premiers_derniers_max": [losses[0], losses[-1], max(losses)] if losses else None,
                         "norme_gradient_max": max((s["grad_norm"] for s in steps if math.isfinite(s["grad_norm"])), default=None),
                         "trajectoire_nll_validation": [(s["step"], round(s["val_nll"], 4)) for s in steps if "val_nll" in s],
                         **train_info},
        "evaluation_validation": final, "criteres_stabilite": criteria,
        "verdict_stabilite": ("stable : tous les critères satisfaits" if all(criteria.values())
                              else "à revoir : " + ", ".join(k for k, v in criteria.items() if not v)),
        "fichiers_proteges_intacts": hash_before == hash_after, "empreintes_fichiers_proteges": hash_after,
        **(extra_report or {}),
    }
    path = run_dir / f"run_report_{session}.json"
    with open(path, "x", encoding="utf-8") as f:
        json.dump(json.loads(json.dumps(report, default=str)), f, indent=2, ensure_ascii=False)
    registry_append(registry, {"evenement": "fin_session", "experience": spec.run_name, "session": session,
                               "termine": result["finished"], "arret": stopped is not None, "rapport": path.name,
                               "f1_injection_val": (final or {}).get("metrics", {}).get("f1_injection"),
                               "verdict_stabilite": report["verdict_stabilite"]})
    assert hash_before == hash_after, "un fichier protégé a changé pendant l'expérience"
    return report


def inference_profile(load_model: Callable[[str], Any], precision: str, adapter_path: Path | None,
                      evaluator: ValEvaluator, n: int = 20) -> dict[str, Any]:
    """Coût d'inférence d'une configuration (base dans ``precision`` + adaptateur facultatif) : durée de
    chargement, mémoire après chargement, latence de classification d'un texte (lot de 1, sur les ``n``
    premiers textes de validation) et pic de VRAM. Aucune métrique de qualité ici."""
    from . import modeling as M

    M.release()
    t0 = time.time()
    model = load_model(precision)
    if adapter_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()
    load_s = time.time() - t0
    mem = M.memory_snapshot()
    ids = evaluator.prompt_ids(evaluator.val["text"].head(n))
    lat = S.measure_latency(model, ids, evaluator.conts, evaluator.tok.pad_token_id, n=n)
    out = {"precision_base": precision, "adaptateur": str(adapter_path) if adapter_path else None, "chargement_s": round(load_s, 2),
           "memoire_apres_chargement": mem, "latence": lat, "parametres": M.count_parameters(model)}
    if torch.cuda.is_available():
        out["gpu_peak_allocated_gb"] = torch.cuda.max_memory_allocated() / 1e9
    del model
    M.release()
    return out


def cross_precision_eval(load_model: Callable[[str], Any], precision: str, adapter_path: Path, evaluator: ValEvaluator,
                         name: str, out_dir: Path, lora_cfg: dict[str, Any]) -> dict[str, Any]:
    """Évalue un adaptateur **déjà entraîné** sur une base chargée dans une autre précision (inférence
    seule), p. ex. l'adaptateur LoRA fp16 sur une base NF4 : isole l'effet de la quantification au moment
    de l'inférence. Écrit ``<out_dir>/cross_<name>.json`` une seule fois."""
    from peft import PeftModel

    from . import modeling as M

    out = Path(out_dir) / f"cross_{name}.json"
    if out.exists():
        return load_json(out)
    M.release()
    base = load_model(precision)
    model = PeftModel.from_pretrained(base, str(adapter_path))
    model.eval()
    res = evaluator.evaluate(evaluator.logprobs(model), f"cross_{name}", out_dir)
    res.update(adapter=str(adapter_path), base_precision=precision, ms_par_texte=evaluator.timings[-1]["ms_par_texte"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8") as f:
        json.dump(json.loads(json.dumps(res, default=float)), f, indent=2, ensure_ascii=False)
    del model, base
    M.release()
    return res
