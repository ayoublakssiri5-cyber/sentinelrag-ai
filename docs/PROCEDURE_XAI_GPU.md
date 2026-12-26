# Module 4 — procédure GPU (préparée, **non exécutée**) pour expliquer DistilBERT et Qwen3

> Rien de ce qui suit n'a été exécuté. Les explications **mesurées** à ce jour sont toutes sur CPU : SHAP linéaire exact
> (écran de documents, TF-IDF), occlusion de l'écran, fidélité et stabilité (`docs/RESULTATS_CONSOLIDES.md` § 1).
> Une exécution GPU demande votre autorisation explicite.

## Objectif et données

- Expliquer les **erreurs de validation** déjà étudiées (269, 332, 455) et 3 exemples bien classés, pour DistilBERT
  graine 44 et Qwen3-1.7B LoRA fp16 graine 42 (et QLoRA NF4 s42). **Validation seulement** : `analysis_common` refuse le
  test et `external_eval_v1`.
- Aucun réglage ne découle de ces explications.

## Méthodes

| Modèle | Méthode | Fonction | Coût estimé (T4) |
|---|---|---|---|
| DistilBERT s44 | occlusion par mot + fidélité (50 retraits aléatoires) | `explain.attributions.occlusion`, `explain.faithfulness` | < 5 min |
| DistilBERT s44 | SHAP par partition (Owen), `max_evals` 500 | `explain.attributions.shap_partition` (bibliothèque `shap`) | ≈ 10 min |
| Qwen3 LoRA / QLoRA | occlusion par mot sur le score `sequence_logprob` (mêmes prompts que le module 2) | `occlusion(score_fn=QwenPredictor.scores)` | ≈ 15–25 min (≈ 25 passes par texte) |

Stabilité (`explain.api.stability`) sur les mêmes textes ; figures `explain.api.plot_explanation` (exact / approximation
indiqué). Le SHAP par partition de Qwen3 (> 500 passes par texte) n'est pas prévu : coût disproportionné sur T4.

## Mise en œuvre prévue

1. Paquet construit à la version courante ; DistilBERT : `sentinelrag_module1_model.zip` (déjà sur Drive).
2. Cellule unique appelant `tools/explain_val_errors.py` (DistilBERT activé automatiquement quand torch est présent :
   correctif du 2026-12-20), puis occlusion Qwen3 avec `QwenPredictor` chargé comme au notebook 12.
3. Archive des `attributions.json`, `explications.html`, figures ; import et comparaison avec les explications CPU.

## Limites

Occlusion : textes hors distribution, interactions ignorées. SHAP par partition : dépend du masqueur et de la
partition. Aucune attribution n'est une preuve causale.
