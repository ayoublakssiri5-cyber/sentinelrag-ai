# dist/ : ce qu'il faut importer, et ce qui est archivé

| Chemin | Contenu | Usage |
|---|---|---|
| `colab/sentinelrag_colab_upload.zip` | code, configs, notebooks, corpus RAG, splits et jeu externe figé (aucun poids) | à déposer à la racine de **Mon Drive** (remplace l'ancienne archive) |
| `colab/05_…` et `colab/06_…` | vérification de l'environnement, pilote LoRA | **déjà exécutés** (2026-11-29) ; à relancer seulement en cas de besoin |
| `colab/07_audit_checkpoints_drive_cpu.ipynb` | audit CPU des checkpoints du pilote | **déjà exécuté** (CONFORME, 55/55) |
| `colab/08_lora_fp16_graines_43_44.ipynb` | répétabilité LoRA fp16 | GPU T4, ≈ 25 min |
| `colab/09_qlora_nf4_vs_lora.ipynb` | QLoRA NF4 contre LoRA fp16 | GPU T4, 25 à 35 min |
| `colab/10_evaluation_finale_VERROUILLEE.ipynb` | évaluation finale (test, `external_eval_v1`) | **verrouillé** : gel puis autorisation explicite |
| `colab/11_rag_securise_llm_banc_adversarial.ipynb` | RAG avec Qwen3-1.7B et banc d'injections | GPU T4, 30 à 45 min |
| `colab/12_benchmark_efficience_fp16_nf4.ipynb` | latence, mémoire, qualité fp16 / NF4 | GPU T4, 15 à 25 min |
| `colab/ORDRE_EXECUTION.md` | ordre, durées, reprise, verrou | à lire avant de lancer |
| `sentinelrag_module1_model.zip` | checkpoint DistilBERT du module 1 (247 Mo) | facultatif : à déposer sur Drive pour le détecteur DistilBERT des notebooks 11 et 12 |
| `sentinelrag_module1_final_review.zip` | paquet de revue du module 1 | inchangé |
| `_archive_version_d9e9d618b2ac/` | archive et notebooks 05 à 07 de la version précédente (pilote) | conservés pour traçabilité, ne plus déposer |

Les notebooks vérifient que l'archive déposée a la même version de code qu'eux (`EXPECTED_VERSION`). Si elles
diffèrent, la 1re cellule s'arrête avec un message explicite.
