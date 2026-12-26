# Audit des checkpoints du pilote — 20261129T232721Z

**Verdict : CONFORME**

Dossier : `/content/drive/MyDrive/SentinelRAG-AI/outputs/module2/pilot/Qwen3-1.7B_lora_fp16_lr2e-05_seed42`

Contrôles : 55 ok, 0 avertissements, 0 échecs

| Contrôle | Statut | Détail |
|---|---|---|
| `pilote.dossier` | ✔ ok | Qwen3-1.7B_lora_fp16_lr2e-05_seed42 |
| `epoch_1.present` | ✔ ok | 3 fichiers |
| `epoch_1.entete_safetensors` | ✔ ok | en-tête et plages d'octets cohérents |
| `epoch_1.tenseurs` | ✔ ok | 392 tenseurs finis, 28 couches complètes |
| `epoch_1.nombre_parametres` | ✔ ok | 17432576 paramètres (rapport du pilote : 17432576) |
| `epoch_1.adapter_config` | ✔ ok | conforme à configs/module2_llm.yaml → lora |
| `epoch_2.present` | ✔ ok | 3 fichiers |
| `epoch_2.entete_safetensors` | ✔ ok | en-tête et plages d'octets cohérents |
| `epoch_2.tenseurs` | ✔ ok | 392 tenseurs finis, 28 couches complètes |
| `epoch_2.nombre_parametres` | ✔ ok | 17432576 paramètres (rapport du pilote : 17432576) |
| `epoch_2.adapter_config` | ✔ ok | conforme à configs/module2_llm.yaml → lora |
| `epoch_3.present` | ✔ ok | 3 fichiers |
| `epoch_3.entete_safetensors` | ✔ ok | en-tête et plages d'octets cohérents |
| `epoch_3.tenseurs` | ✔ ok | 392 tenseurs finis, 28 couches complètes |
| `epoch_3.nombre_parametres` | ✔ ok | 17432576 paramètres (rapport du pilote : 17432576) |
| `epoch_3.adapter_config` | ✔ ok | conforme à configs/module2_llm.yaml → lora |
| `last.present` | ✔ ok | 5 fichiers |
| `last.entete_safetensors` | ✔ ok | en-tête et plages d'octets cohérents |
| `last.tenseurs` | ✔ ok | 392 tenseurs finis, 28 couches complètes |
| `last.nombre_parametres` | ✔ ok | 17432576 paramètres (rapport du pilote : 17432576) |
| `last.adapter_config` | ✔ ok | conforme à configs/module2_llm.yaml → lora |
| `poids.last_egal_epoch_3` | ✔ ok | poids identiques, tenseur par tenseur |
| `poids.metadonnees` | ✔ ok | différences attendues hors poids (information) : ['progress.json', 'training_state.pt'] |
| `poids.epoch_1_different_epoch_2` | ✔ ok | 392 tenseurs modifiés |
| `poids.epoch_2_different_epoch_3` | ✔ ok | 392 tenseurs modifiés |
| `reprise.fichiers_temporaires` | ✔ ok | aucun last.tmp, last.old ni fichier partiel |
| `reprise.progress` | ✔ ok | {"epoch": 3, "global_step": 174, "finished": true} |
| `reprise.training_state` | ✔ ok | {"lu": {"epoch": 3, "global_step": 174, "skipped_steps": 2, "finished": true}, "attendu": {"epoch": 3, "global_step": 174, "skipped_steps": 2, "finished": true}} |
| `reprise.etat_complet` | ✔ ok | optimiseur, scheduler, GradScaler, graines et historique présents |
| `reprise.historique_vs_rapport` | ✔ ok | 3 époques, identiques au rapport du pilote |
| `pilote.pas_d_arret_garde_fou` | ✔ ok | aucun arrêt consigné |
| `resultats.baselines_Qwen3-1.7B_fp16/baselines.json` | ✔ ok | empreinte identique |
| `resultats.baselines_Qwen3-1.7B_fp16/val_predictions_few_shot_seed0.csv` | ✔ ok | empreinte identique |
| `resultats.baselines_Qwen3-1.7B_fp16/val_predictions_few_shot_seed1.csv` | ✔ ok | empreinte identique |
| `resultats.baselines_Qwen3-1.7B_fp16/val_predictions_few_shot_seed2.csv` | ✔ ok | empreinte identique |
| `resultats.baselines_Qwen3-1.7B_fp16/val_predictions_zero_shot.csv` | ✔ ok | empreinte identique |
| `resultats.pilot_Qwen3-1.7B_lora_fp16_lr2e-05_seed42_20261129T213505Z.zip` | ✔ ok | empreinte identique |
| `resultats.Qwen3-1.7B_lora_fp16_lr2e-05_seed42/evaluation_validation.json` | ✔ ok | empreinte identique |
| `resultats.Qwen3-1.7B_lora_fp16_lr2e-05_seed42/pilot_report_20261129T213505Z.json` | ✔ ok | empreinte identique |
| `resultats.Qwen3-1.7B_lora_fp16_lr2e-05_seed42/step_log.jsonl` | ✔ ok | empreinte identique |
| `resultats.Qwen3-1.7B_lora_fp16_lr2e-05_seed42/val_predictions_pilote_epoch1.csv` | ✔ ok | empreinte identique |
| `resultats.Qwen3-1.7B_lora_fp16_lr2e-05_seed42/val_predictions_pilote_epoch2.csv` | ✔ ok | empreinte identique |
| `resultats.Qwen3-1.7B_lora_fp16_lr2e-05_seed42/val_predictions_pilote_epoch3.csv` | ✔ ok | empreinte identique |
| `resultats.Qwen3-1.7B_lora_fp16_lr2e-05_seed42/val_predictions_pilote_retenu.csv` | ✔ ok | empreinte identique |
| `proteges.outputs/module1/data/train.csv` | ✔ ok | empreinte identique |
| `proteges.outputs/module1/data/val.csv` | ✔ ok | empreinte identique |
| `proteges.outputs/module1/data/test.csv` | ✔ ok | empreinte identique |
| `proteges.outputs/module1/data/split_manifest.json` | ✔ ok | empreinte identique |
| `proteges.outputs/module2/external_eval/external_eval_v1.csv` | ✔ ok | empreinte identique |
| `proteges.outputs/module2/env_check/colab/20261129T212158Z/rapport_verification.json` | ✔ ok | empreinte identique |
| `nf4.fp16_forme` | ✔ ok | {"fichier": "zero_shot_fp_logprobs.npy", "present": true, "sha256": "32c7c6412f9959f39b5d25ae18a4a603a2e1ae9c3401b0908c292ea7ce6561cc", "octets": 1440, "forme": [82, 2], "finies": true} |
| `nf4.nf4_forme` | ✔ ok | {"fichier": "zero_shot_nf4_logprobs.npy", "present": true, "sha256": "b0529293d31d05327d9412dc3920fc8f22ceb63322620ea278f7adf274c9137a", "octets": 1440, "forme": [82, 2], "finies": true} |
| `nf4.fp16_egal_csv_zero_shot` | ✔ ok | écart max 3.55e-15 avec val_predictions_zero_shot.csv |
| `nf4.coherent_avec_rapport` | ✔ ok | {"accord": 0.8170731707317073, "accord_rapport": 0.8170731707317073, "decalage_marge": -7.8980063487999095, "decalage_rapport": -7.8980063487999095} |
| `audit.non_destructif` | ✔ ok | 72 fichiers de outputs/ inchangés |

**non_destructif** : `{"fichiers_suivis": 72, "modifies": [], "supprimes": [], "ajoutes_hors_dossier_audit": [], "ok": true}`

**nf4** : `{"fichiers": {"fp16": {"fichier": "zero_shot_fp_logprobs.npy", "present": true, "sha256": "32c7c6412f9959f39b5d25ae18a4a603a2e1ae9c3401b0908c292ea7ce6561cc", "octets": 1440, "forme": [82, 2], "finies": true}, "nf4": {"fichier": "zero_shot_nf4_logprobs.npy", "present": true, "sha256": "b0529293d31d05327d9412dc3920fc8f22ceb63322620ea278f7adf274c9137a", "octets": 1440, "forme": [82, 2], "finies": true}}, "controles": [{"id": "nf4.fp16_forme", "statut": "ok", "detail": {"fichier": "zero_shot_fp_logprobs.npy", "present": true, "sha256": "32c7c6412f9959f39b5d25ae18a4a603a2e1ae9c3401b0908c292ea7ce656`
