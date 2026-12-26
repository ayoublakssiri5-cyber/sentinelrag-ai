"""Très petit modèle causal **aléatoire** à l'architecture Qwen3, pour tester le code sans GPU ni téléchargement.

Il n'a appris aucune langue : ses scores n'ont aucun sens. Il sert à exercer la chaîne complète
(prompt, scoring, LoRA, sauvegarde, reprise, garde-fou, rapports) en quelques secondes sur CPU, à la place
de la vérification locale avec Qwen3-0.6B en fp32 du pilote, trop lourde pour un PC portable.
Le tokenizer réel (Qwen3, depuis le cache Hugging Face) est utilisé pour que les prompts soient identiques.
"""

from __future__ import annotations

import torch


def tiny_qwen3(vocab_size: int, seed: int = 0, hidden: int = 32, layers: int = 2):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=vocab_size, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=layers,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=hidden // 2, max_position_embeddings=1024,
                      tie_word_embeddings=True)
    model = Qwen3ForCausalLM(cfg)
    model.eval()
    return model


def tiny_loader(tokenizer, seed: int = 0, simulate_nf4: bool = False):
    """``load_model(precision)`` pour ``experiment.run_experiment``. Le modèle est toujours en fp32 sur CPU ;
    avec ``simulate_nf4``, une demande NF4 renvoie aussi ce modèle fp32 (vérification du **code** seulement :
    aucune quantification n'a lieu)."""
    def load(precision: str):
        if precision == "nf4" and not simulate_nf4:
            raise RuntimeError("NF4 non simulable sur CPU (bitsandbytes exige CUDA)")
        return tiny_qwen3(len(tokenizer), seed)
    return load
