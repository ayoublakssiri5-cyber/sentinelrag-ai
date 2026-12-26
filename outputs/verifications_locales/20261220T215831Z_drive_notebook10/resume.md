# Vérification Drive avant le notebook 10 (lecture seule)

Source : ['C:/Users/ayoub/Downloads/SentinelRAG-AI-20261220T141903Z-1-001.zip']

## Identité du dossier

- version_du_code : 1e6c29a10434
- traces_notebook_11bis : []
- verrou_usage_unique : []
- jeu_fige_politique_present : False
- fichiers : 468

## Artefacts

| modèle | artefact | présent | conforme | octets | associés manquants |
|---|---|---|---|---|---|
| tfidf_logreg | `module1/baseline_tfidf_logreg/model.joblib` | True | True | 576800 | [] |
| distilbert_s44 | `module3/detectors/distilbert_s44` | False | False | None | [] |
| lora_fp16 | `module2/pilot/Qwen3-1.7B_lora_fp16_lr2e-05_seed42/adapter/epoch_3` | True | True | 69782384 | [] |
| lora_fp16 | `module2/experiments/Qwen3-1.7B_lora_fp16_lr2e-05_seed43/adapter/epoch_1` | True | True | 69782384 | [] |
| lora_fp16 | `module2/experiments/Qwen3-1.7B_lora_fp16_lr2e-05_seed44/adapter/epoch_2` | True | True | 69782384 | [] |
| qlora_nf4 | `module2/experiments/Qwen3-1.7B_qlora_nf4_lr2e-05_seed42/adapter/epoch_3` | True | True | 69782384 | [] |
| tfidf_reference | `module1/baseline_tfidf_logreg/val_predictions.csv` | True | True | None | [] |

## Jeux finaux (présence seulement)

- external_eval_v1 : présent True (414267 octets)
- test_historique : présent True (18520 octets)

**dossier NON conforme : ne pas lancer le notebook 10 avec ce compte / dossier**
