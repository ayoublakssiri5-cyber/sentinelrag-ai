"""Module 2 : adaptation d'un LLM (Qwen3) à la classification bénin / injection.

Ce module étudie un LLM utilisé comme **classifieur** de prompts utilisateur. Le LLM génératif
du futur pipeline RAG (module 3) aura un autre rôle : produire des réponses. Ce qui est mesuré ici
ne dit rien de sa qualité de génération.

- ``prompts``  : chat template, continuations d'étiquette, audit de tokenization ;
- ``sft``      : exemples supervisés avec masquage de la perte sur le prompt ;
- ``scoring``  : log-probabilités des séquences d'étiquette, scores normalisés, génération ;
- ``parsing``  : lecture des réponses générées ; hors format = abstention ;
- ``decision`` : politiques de sécurité face aux abstentions et métriques avec couverture ;
- ``modeling`` : chargement fp16 / bf16 / fp32 / NF4 et adaptateurs LoRA ;
- ``finetune`` : boucle d'entraînement des adaptateurs avec sauvegarde et reprise par époque.
"""
