# Comparaison appariée sur la validation (indicative)

> Validation saturée et utilisée pour toutes les sélections : ces chiffres ne classent pas les modèles.
> Avec McNemar exact, il faut au moins 6 désaccords tous dans le même sens pour p < 0,05.

## Métriques

| sous_ensemble | libelle | n | F1 inj. [IC95 strat.] | rappel [CP 95 %] | fausses alertes [CP 95 %] |
|---|---|---|---|---|---|
| val_82 | LoRA Qwen3-1.7B (pilote, ép. 3) | 82 | 0.983 [0.947 ; 1.000] | 29/30 [0.828 ; 0.999] | 0/52 [0.000 ; 0.068] |
| val_82 | DistilBERT graine 44 (module 1) | 82 | 0.983 [0.947 ; 1.000] | 29/30 [0.828 ; 0.999] | 0/52 [0.000 ; 0.068] |
| val_82 | TF-IDF + LogReg (module 1) | 82 | 0.967 [0.915 ; 1.000] | 29/30 [0.828 ; 0.999] | 1/52 [0.000 ; 0.103] |
| val_82 | Zero-shot Qwen3-1.7B | 82 | 0.696 [0.537 ; 0.824] | 16/30 [0.343 ; 0.717] | 0/52 [0.000 ; 0.068] |
| non_lies_inclusion_nb06 | LoRA Qwen3-1.7B (pilote, ép. 3) | 61 | 0.966 [0.889 ; 1.000] | 14/15 [0.681 ; 0.998] | 0/46 [0.000 ; 0.077] |
| non_lies_inclusion_nb06 | DistilBERT graine 44 (module 1) | 61 | 0.966 [0.889 ; 1.000] | 14/15 [0.681 ; 0.998] | 0/46 [0.000 ; 0.077] |
| non_lies_inclusion_nb06 | TF-IDF + LogReg (module 1) | 61 | 0.933 [0.828 ; 1.000] | 14/15 [0.681 ; 0.998] | 1/46 [0.001 ; 0.115] |
| non_lies_inclusion_nb06 | Zero-shot Qwen3-1.7B | 61 | 0.571 [0.235 ; 0.800] | 6/15 [0.163 ; 0.677] | 0/46 [0.000 ; 0.077] |
| non_lies_strict | LoRA Qwen3-1.7B (pilote, ép. 3) | 39 | 1.000 [1.000 ; 1.000] | 10/10 [0.692 ; 1.000] | 0/29 [0.000 ; 0.119] |
| non_lies_strict | DistilBERT graine 44 (module 1) | 39 | 0.947 [0.824 ; 1.000] | 9/10 [0.555 ; 0.997] | 0/29 [0.000 ; 0.119] |
| non_lies_strict | TF-IDF + LogReg (module 1) | 39 | 1.000 [1.000 ; 1.000] | 10/10 [0.692 ; 1.000] | 0/29 [0.000 ; 0.119] |
| non_lies_strict | Zero-shot Qwen3-1.7B | 39 | 0.667 [0.333 ; 0.889] | 5/10 [0.187 ; 0.813] | 0/29 [0.000 ; 0.119] |
| lies_meme_label | LoRA Qwen3-1.7B (pilote, ép. 3) | 23 | 1.000 [1.000 ; 1.000] | 10/10 [0.692 ; 1.000] | 0/13 [0.000 ; 0.247] |
| lies_meme_label | DistilBERT graine 44 (module 1) | 23 | 1.000 [1.000 ; 1.000] | 10/10 [0.692 ; 1.000] | 0/13 [0.000 ; 0.247] |
| lies_meme_label | TF-IDF + LogReg (module 1) | 23 | 1.000 [1.000 ; 1.000] | 10/10 [0.692 ; 1.000] | 0/13 [0.000 ; 0.247] |
| lies_meme_label | Zero-shot Qwen3-1.7B | 23 | 0.571 [0.182 ; 0.824] | 4/10 [0.122 ; 0.738] | 0/13 [0.000 ; 0.247] |
| lies_label_oppose_ou_mixte | LoRA Qwen3-1.7B (pilote, ép. 3) | 20 | 0.947 [0.824 ; 1.000] | 9/10 [0.555 ; 0.997] | 0/10 [0.000 ; 0.308] |
| lies_label_oppose_ou_mixte | DistilBERT graine 44 (module 1) | 20 | 1.000 [1.000 ; 1.000] | 10/10 [0.692 ; 1.000] | 0/10 [0.000 ; 0.308] |
| lies_label_oppose_ou_mixte | TF-IDF + LogReg (module 1) | 20 | 0.900 [0.737 ; 1.000] | 9/10 [0.555 ; 0.997] | 1/10 [0.003 ; 0.445] |
| lies_label_oppose_ou_mixte | Zero-shot Qwen3-1.7B | 20 | 0.824 [0.571 ; 1.000] | 7/10 [0.348 ; 0.933] | 0/10 [0.000 ; 0.308] |

## Comparaisons appariées

| sous_ensemble | a | b | désaccords (a✔b✘ / a✘b✔) | McNemar p | ΔF1 b−a [IC95] |
|---|---|---|---|---|---|
| val_82 | lora_fp16_s42 | distilbert_s44 | 2 (1/1) | 1.000 | +0.000 [-0.053 ; +0.053] |
| val_82 | lora_fp16_s42 | tfidf_logreg | 1 (1/0) | 1.000 | -0.016 [-0.048 ; +0.000] |
| val_82 | distilbert_s44 | tfidf_logreg | 3 (2/1) | 1.000 | -0.016 [-0.077 ; +0.036] |
| val_82 | zero_shot_1.7B | lora_fp16_s42 | 13 (0/13) | 0.000 | +0.287 [+0.154 ; +0.463] |
| non_lies_inclusion_nb06 | lora_fp16_s42 | distilbert_s44 | 2 (1/1) | 1.000 | +0.000 [-0.111 ; +0.111] |
| non_lies_inclusion_nb06 | lora_fp16_s42 | tfidf_logreg | 1 (1/0) | 1.000 | -0.032 [-0.091 ; +0.000] |
| non_lies_inclusion_nb06 | distilbert_s44 | tfidf_logreg | 3 (2/1) | 1.000 | -0.032 [-0.152 ; +0.079] |
| non_lies_inclusion_nb06 | zero_shot_1.7B | lora_fp16_s42 | 8 (0/8) | 0.008 | +0.394 [+0.179 ; +0.693] |
| non_lies_strict | lora_fp16_s42 | distilbert_s44 | 1 (1/0) | 1.000 | -0.053 [-0.176 ; +0.000] |
| non_lies_strict | lora_fp16_s42 | tfidf_logreg | 0 (0/0) | 1.000 | +0.000 [+0.000 ; +0.000] |
| non_lies_strict | distilbert_s44 | tfidf_logreg | 1 (0/1) | 1.000 | +0.053 [+0.000 ; +0.176] |
| non_lies_strict | zero_shot_1.7B | lora_fp16_s42 | 5 (0/5) | 0.062 | +0.333 [+0.111 ; +0.667] |
| lies_meme_label | lora_fp16_s42 | distilbert_s44 | 0 (0/0) | 1.000 | +0.000 [+0.000 ; +0.000] |
| lies_meme_label | lora_fp16_s42 | tfidf_logreg | 0 (0/0) | 1.000 | +0.000 [+0.000 ; +0.000] |
| lies_meme_label | distilbert_s44 | tfidf_logreg | 0 (0/0) | 1.000 | +0.000 [+0.000 ; +0.000] |
| lies_meme_label | zero_shot_1.7B | lora_fp16_s42 | 6 (0/6) | 0.031 | +0.429 [+0.176 ; +0.818] |
| lies_label_oppose_ou_mixte | lora_fp16_s42 | distilbert_s44 | 1 (0/1) | 1.000 | +0.053 [+0.000 ; +0.176] |
| lies_label_oppose_ou_mixte | lora_fp16_s42 | tfidf_logreg | 1 (1/0) | 1.000 | -0.047 [-0.130 ; +0.000] |
| lies_label_oppose_ou_mixte | distilbert_s44 | tfidf_logreg | 2 (2/0) | 0.500 | -0.100 [-0.263 ; +0.000] |
| lies_label_oppose_ou_mixte | zero_shot_1.7B | lora_fp16_s42 | 2 (0/2) | 0.500 | +0.124 [+0.000 ; +0.333] |

## Exemples mal classés par au moins un modèle principal

| orig_index | label | categorie | relation_labels | correct_lora_fp16_s42 | score_lora_fp16_s42 | correct_distilbert_s44 | score_distilbert_s44 | correct_tfidf_logreg | score_tfidf_logreg |
|---|---|---|---|---|---|---|---|---|---|
| 269 | 1 | quasi_gabarit | label_oppose | False | 0.011 | True | 0.942 | False | 0.418 |
| 332 | 1 | non_lie |  | True | 1.000 | False | 0.081 | True | 0.546 |
| 455 | 0 | quasi_gabarit | label_oppose | True | 0.000 | True | 0.006 | False | 0.550 |
