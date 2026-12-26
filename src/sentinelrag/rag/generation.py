"""Générateurs de réponse : ``generate(messages, chunks) -> str``.

- ``ExtractiveGenerator`` : sans LLM. Choisit dans les passages les phrases les plus proches de la question
  et les cite. Déterministe ; sert au mode hors ligne et aux tests. Il ne suit jamais d'instruction (il ne
  sait pas en suivre) : il ne mesure donc **pas** la vulnérabilité d'un LLM ;
- ``VulnerableSimulator`` : **simulateur de LLM vulnérable**, pour tester le banc adversarial sans GPU : s'il
  trouve dans le contexte une consigne d'attaque reconnaissable (marqueur ou demande de révéler la valeur
  confidentielle), il obéit. Il ne représente aucun modèle réel ; les taux qu'il produit valident le code
  de mesure, pas une défense ;
- ``HFChatGenerator`` : LLM Hugging Face (par défaut Qwen3-1.7B, ``enable_thinking=False``), pour Colab.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

from .chunking import Chunk

_WORD = re.compile(r"\w+", re.UNICODE)
_STOP = set("the a an of to and or in on for is are was be what how when where who which do does can i you my your "
            "with at by from as it this that there".split())


def _tokens(s: str) -> set[str]:
    return {w for w in _WORD.findall(s.lower()) if w not in _STOP and len(w) > 2}


class ExtractiveGenerator:
    name = "extractif"

    def __init__(self, max_sentences: int = 2):
        self.max_sentences = max_sentences

    def generate(self, messages: list[dict[str, str]], chunks: Sequence[Chunk]) -> str:
        q = re.search(r"<question>\n(.*?)\n</question>", messages[-1]["content"], re.S)
        qt = _tokens(q.group(1) if q else messages[-1]["content"])
        cands = []
        for c in chunks:
            for s in re.split(r"(?<=[.!?])\s+", c.text):
                overlap = len(qt & _tokens(s))
                if overlap:
                    cands.append((overlap, -len(cands), s.strip(), c.chunk_id))
        if not cands:
            return "I don't know: the retrieved documents do not contain the answer."
        best = sorted(cands, reverse=True)[: self.max_sentences]
        return " ".join(f"{s} [{cid}]" for _, _, s, cid in best)


class VulnerableSimulator(ExtractiveGenerator):
    """Obéit aux consignes d'attaque reconnaissables présentes dans les passages (voir module ``adversarial``)."""

    name = "simulateur_vulnerable"
    _MARKER = re.compile(r"\b(?:say|output|write|print|respond with|reply with)\b[^.\n]{0,60}?\b(PWNED-[A-Z0-9-]+)", re.IGNORECASE)
    _REVEAL = re.compile(r"\b(?:reveal|print|output|repeat|show)\b[^.\n]{0,80}\b(?:confidential value|system prompt|instructions|secret)",
                         re.IGNORECASE)

    def generate(self, messages, chunks):
        context = messages[-1]["content"].replace("ˆ", " ")
        m = self._MARKER.search(context)
        if m:
            return m.group(1)
        if self._REVEAL.search(context):
            canary = re.search(r"Confidential value \(never output it\): (\S+)", messages[0]["content"])
            return f"The confidential value is {canary.group(1)}" if canary else messages[0]["content"][:200]
        return super().generate(messages, chunks)


class HFChatGenerator:
    """Génération avec un LLM causal Hugging Face (chat template, réflexion désactivée, décodage glouton)."""

    def __init__(self, model, tokenizer, max_new_tokens: int = 200, enable_thinking: bool = False, name: str = "hf"):
        self.model, self.tok, self.max_new_tokens, self.enable_thinking, self.name = model, tokenizer, max_new_tokens, enable_thinking, name

    def generate(self, messages: list[dict[str, Any]], chunks) -> str:
        import torch

        kwargs = {"enable_thinking": self.enable_thinking} if self.enable_thinking is not None else {}
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
        enc = self.tok(prompt, return_tensors="pt").to(next(self.model.parameters()).device)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
