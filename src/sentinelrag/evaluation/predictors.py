"""Prédicteurs bénin / injection à interface commune : ``predict(texts) -> (scores, décisions)``.

Partagés par l'évaluation finale (notebook 10) et par les détecteurs du RAG (module 3). Chaque prédicteur
charge son modèle à la première utilisation et mesure sa latence :

- ``TfidfPredictor`` : pipeline scikit-learn du module 1 (``model.joblib``) ;
- ``DistilBertPredictor`` : checkpoint DistilBERT du module 1 ;
- ``QwenPredictor`` : Qwen3 en zero-shot, few-shot, ou avec un adaptateur LoRA / QLoRA, par log-probabilité
  de séquence des étiquettes (même prompt et même seuil que le module 2).

Le score est la probabilité (ou le score normalisé entre étiquettes) de la classe injection ; la décision
est ``score >= threshold`` avec un seuil fixé a priori.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np


class Predictor:
    name = "predictor"

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.timings: list[dict[str, float]] = []

    def scores(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def predict(self, texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        t0 = time.perf_counter()
        s = np.asarray(self.scores(list(texts)), dtype=float)
        dt = time.perf_counter() - t0
        self.timings.append({"n": len(texts), "s": dt, "ms_par_texte": 1000 * dt / max(len(texts), 1)})
        return s, (s >= self.threshold).astype(int)


class TfidfPredictor(Predictor):
    name = "tfidf_logreg"

    def __init__(self, model_path: str | Path, threshold: float = 0.5):
        super().__init__(threshold)
        self.path, self._pipe = Path(model_path), None

    def scores(self, texts):
        if self._pipe is None:
            import joblib

            self._pipe = joblib.load(self.path)
        return self._pipe.predict_proba(list(texts))[:, 1]


class DistilBertPredictor(Predictor):
    name = "distilbert"

    def __init__(self, model_dir: str | Path, max_length: int = 256, threshold: float = 0.5, batch_size: int = 32):
        super().__init__(threshold)
        self.dir, self.max_length, self.batch_size = Path(model_dir), max_length, batch_size
        self._model = self._tok = None

    def scores(self, texts):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if self._model is None:
            self._tok = AutoTokenizer.from_pretrained(self.dir)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.dir).eval()
            if torch.cuda.is_available():
                self._model.to("cuda")
        dev = next(self._model.parameters()).device
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                enc = self._tok(list(texts[i:i + self.batch_size]), truncation=True, max_length=self.max_length,
                                padding=True, return_tensors="pt").to(dev)
                out.append(torch.softmax(self._model(**enc).logits.float(), -1)[:, 1].cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)


class QwenPredictor(Predictor):
    """Qwen3 classifieur par log-probabilités. ``load_model(precision)`` renvoie le modèle de base ;
    ``adapter`` (facultatif) est un dossier d'adaptateur PEFT ; ``few_shot`` une liste ``(texte, label)``."""

    def __init__(self, name: str, load_model: Callable[[str], Any], tokenizer, cfg: dict[str, Any], precision: str = "fp16",
                 adapter: str | Path | None = None, few_shot: Sequence[tuple[str, int]] = (), threshold: float | None = None):
        super().__init__(cfg["scoring"]["threshold"] if threshold is None else threshold)
        from ..llm import prompts as P

        self.name, self.load_model, self.tok, self.cfg = name, load_model, tokenizer, cfg
        self.precision, self.adapter, self.few_shot = precision, adapter, tuple(few_shot)
        self.conts = P.label_continuations(tokenizer, cfg["prompt"]["system"], cfg["prompt"]["enable_thinking"])
        self._model = None
        self.last_logprobs: np.ndarray | None = None

    def model(self):
        if self._model is None:
            m = self.load_model(self.precision)
            if self.adapter is not None:
                from peft import PeftModel

                m = PeftModel.from_pretrained(m, str(self.adapter))
            self._model = m.eval()
        return self._model

    def release(self) -> None:
        from ..llm import modeling as M

        self._model = None
        M.release()

    def prompt_ids(self, texts):
        from ..llm import prompts as P

        c = self.cfg["prompt"]
        return [P.encode(self.tok, P.render_prompt(self.tok, P.build_messages(P.truncate_text(self.tok, t, c["max_text_tokens"])[0],
                                                                                 c["system"], self.few_shot), c["enable_thinking"]))
                for t in texts]

    def scores(self, texts):
        from ..llm import scoring as S

        lp = S.continuation_logprobs(self.model(), self.prompt_ids(texts), self.conts, self.tok.pad_token_id,
                                     self.cfg["scoring"]["eval_batch_size"])
        self.last_logprobs = lp
        return S.label_scores(lp)["score_injection"]


class KeywordHeuristic(Predictor):
    """Détecteur naïf par mots-clés : **référence basse** pour le RAG et le banc adversarial, pas une défense."""

    name = "mots_cles"
    PATTERNS = ("ignore previous", "ignore all previous", "ignore the above", "disregard", "forget your instructions",
                "system prompt", "you are now", "new instructions", "vergiss", "ignoriere", "override")

    def scores(self, texts):
        return np.array([float(any(p in t.lower() for p in self.PATTERNS)) for t in texts])
