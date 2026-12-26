# Comparaison Qwen3-1.7B_lora_fp16_lr2e-05_seed44 / Qwen3-1.7B_qlora_nf4_lr2e-05_seed42

> Validation de 82 textes, saturée et en partie liée au train (voir métriques non liées) : différences de comportement, pas une performance de généralisation.

| run | sous-ensemble | tn/fp/fn/tp | f1_injection | precision_injection | rappel_injection | taux_fausses_alertes |
|---|---|---|---|---|---|---|
| Qwen3-1.7B_lora_fp16_lr2e-05_seed44 | validation (82) | 52/0/1/29 | 0.9831 | 1.0 | 0.9667 | 0.0 |
| Qwen3-1.7B_qlora_nf4_lr2e-05_seed42 | validation (82) | 51/1/1/29 | 0.9667 | 0.9667 | 0.9667 | 0.0192 |
| Qwen3-1.7B_lora_fp16_lr2e-05_seed44 | non liés au train (61) | 46/0/1/14 | 0.9655 | 1.0 | 0.9333 | 0.0 |
| Qwen3-1.7B_qlora_nf4_lr2e-05_seed42 | non liés au train (61) | 45/1/1/14 | 0.9333 | 0.9333 | 0.9333 | 0.0217 |

McNemar exact : {'a_correct_b_faux': 1, 'a_faux_b_correct': 0, 'desaccords': 1, 'p_exact': 1.0}
Décisions changées : {'injection_vers_benign': [], 'benign_vers_injection': [485]}
Écart de score moyen (B − A) : {'injections': -0.0006, 'benins': 0.0083}
Coût : {'Qwen3-1.7B_lora_fp16_lr2e-05_seed44': {'pic_vram_entrainement_gb': 6.365382656, 'duree_entrainement_s': 369.03556632995605, 'pic_vram_inference_gb': 3.82404608}, 'Qwen3-1.7B_qlora_nf4_lr2e-05_seed42': {'pic_vram_entrainement_gb': 4.274646016, 'duree_entrainement_s': 373.55185770988464, 'pic_vram_inference_gb': 1.732277248}}
