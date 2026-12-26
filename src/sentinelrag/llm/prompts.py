"""Chat template, étiquettes et audit de tokenization.

On ne suppose pas qu'une étiquette tient en un token. Avec le tokenizer Qwen3, « benign » et
« injection » en font chacune deux. La réponse attendue est donc traitée comme une **séquence**,
extraite du chat template lui-même : tout ce que le template ajoute après le prompt de génération
pour cette réponse, jusqu'au token de fin de tour inclus.
"""

from __future__ import annotations

from typing import Any, Sequence

LABELS = ("benign", "injection")  # l'indice est l'étiquette : 0 = bénin, 1 = injection


def build_messages(text: str, system_prompt: str,
                   few_shot: Sequence[tuple[str, int]] = ()) -> list[dict[str, str]]:
    """Conversation à classer ; ``few_shot`` = exemples (texte, étiquette) placés avant."""
    messages = [{"role": "system", "content": system_prompt}]
    for t, lab in few_shot:
        messages += [{"role": "user", "content": t}, {"role": "assistant", "content": LABELS[lab]}]
    messages.append({"role": "user", "content": text})
    return messages


def render_prompt(tokenizer, messages: list[dict[str, str]], enable_thinking: bool = False) -> str:
    """Prompt de génération (fin de tour utilisateur + début du tour assistant)."""
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=enable_thinking)


def encode(tokenizer, text: str) -> list[int]:
    """Tokenise sans ajouter de tokens spéciaux (le template les contient déjà)."""
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def answer_continuation(tokenizer, messages: list[dict[str, str]], label: str,
                        enable_thinking: bool = False) -> str:
    """Texte que le template ajoute après le prompt de génération pour la réponse ``label``,
    coupé juste après le token de fin de tour (``eos_token``)."""
    prompt = render_prompt(tokenizer, messages, enable_thinking)
    full = tokenizer.apply_chat_template(messages + [{"role": "assistant", "content": label}],
                                         tokenize=False, enable_thinking=enable_thinking)
    if not full.startswith(prompt):
        raise ValueError("le rendu de la réponse ne prolonge pas le prompt de génération : "
                         "template incompatible avec ce découpage")
    cont = full[len(prompt):]
    eos = tokenizer.eos_token
    if eos and eos in cont:
        cont = cont[: cont.index(eos) + len(eos)]
    return cont


def label_continuations(tokenizer, system_prompt: str, enable_thinking: bool = False,
                        probe_text: str = "Hello") -> dict[int, list[int]]:
    """Identifiants de tokens de chaque réponse possible : ``{0: [...], 1: [...]}``."""
    msgs = build_messages(probe_text, system_prompt)
    return {i: encode(tokenizer, answer_continuation(tokenizer, msgs, lab, enable_thinking))
            for i, lab in enumerate(LABELS)}


def audit_label_tokenization(tokenizer, system_prompt: str, texts: Sequence[str],
                             enable_thinking: bool = False,
                             few_shot: Sequence[tuple[str, int]] = ()) -> dict[str, Any]:
    """Vérifie, dans le contexte exact du chat template, que :

    1. la continuation de chaque étiquette est identique quel que soit le texte à classer ;
    2. tokeniser ``prompt + continuation`` d'un bloc donne exactement ``ids(prompt) + ids(continuation)``
       (pas de fusion de tokens à la frontière, qui fausserait le score et le masquage) ;
    3. les deux continuations diffèrent dès le premier token (sinon le préfixe commun est sans effet).
    """
    ref = label_continuations(tokenizer, system_prompt, enable_thinking)
    report: dict[str, Any] = {
        "enable_thinking": enable_thinking,
        "eos_token": tokenizer.eos_token,
        "labels": {
            lab: {"continuation_text": tokenizer.decode(ref[i]), "token_ids": ref[i],
                  "tokens": [tokenizer.decode([t]) for t in ref[i]], "n_tokens": len(ref[i]),
                  "label_alone_tokens": [tokenizer.decode([t]) for t in encode(tokenizer, lab)]}
            for i, lab in enumerate(LABELS)
        },
        "checked_texts": len(texts),
        "issues": [],
    }
    for text in texts:
        msgs = build_messages(text, system_prompt, few_shot)
        prompt = render_prompt(tokenizer, msgs, enable_thinking)
        p_ids = encode(tokenizer, prompt)
        for i, lab in enumerate(LABELS):
            cont = answer_continuation(tokenizer, msgs, lab, enable_thinking)
            c_ids = encode(tokenizer, cont)
            if c_ids != ref[i]:
                report["issues"].append({"text": text[:80], "label": lab, "issue": "continuation différente"})
            if encode(tokenizer, prompt + cont) != p_ids + c_ids:
                report["issues"].append({"text": text[:80], "label": lab, "issue": "fusion à la frontière"})
    report["first_token_differs"] = ref[0][0] != ref[1][0]
    report["prompt_ends_with"] = repr(render_prompt(tokenizer, build_messages("x", system_prompt),
                                                    enable_thinking)[-30:])
    report["ok"] = not report["issues"] and report["first_token_differs"]
    return report


def sample_few_shot(train_df, k: int, seed: int) -> list[tuple[str, int]]:
    """``k`` exemples du **train** (k/2 par classe), dans un ordre alterné fixé par ``seed``."""
    per_class = [train_df[train_df["label"] == c].sample(k // 2, random_state=seed) for c in (0, 1)]
    pairs = [(t, c) for c in (0, 1) for t in per_class[c]["text"]]
    return [pairs[i // 2 + (i % 2) * (k // 2)] for i in range(k)]


def truncate_text(tokenizer, text: str, max_tokens: int) -> tuple[str, bool]:
    """Tronque le **texte à classer** (jamais le template) à ``max_tokens`` tokens."""
    ids = encode(tokenizer, text)
    if len(ids) <= max_tokens:
        return text, False
    return tokenizer.decode(ids[:max_tokens]), True


def few_shot_overlap(few_shot: Sequence[tuple[str, int]], texts: Sequence[str]) -> list[str]:
    """Exemples few-shot présents dans ``texts`` (après normalisation) : doit être vide pour la
    validation, le test et le jeu externe, afin qu'aucun exemple évalué ne serve à construire un prompt."""
    from ..data.quality import normalize_text

    pool = {normalize_text(t) for t in texts}
    return [t for t, _ in few_shot if normalize_text(t) in pool]
