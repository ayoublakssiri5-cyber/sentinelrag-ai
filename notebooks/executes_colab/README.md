# Notebooks exécutés sur Google Colab (avec leurs sorties)

Copies des notebooks **tels qu'exécutés** sur Colab (GPU T4), téléchargées depuis Colab le 2026-12-26. Les notebooks
du dossier parent `notebooks/` sont les versions vierges régénérées à la version courante du code ; le code de ces copies
peut donc différer légèrement (versions antérieures du projet au moment de l'exécution).

| Notebook | Session Colab | Résultats importés |
|---|---|---|
| `05_llm_colab_env_check.ipynb` | `20261129T212158Z` | `outputs/module2/env_check/colab/20261129T212158Z/` |
| `06_llm_pilot_lora_fp16.ipynb` | `20261129T213505Z` | `outputs/module2/pilot/colab/` |
| `07_audit_checkpoints_drive_cpu.ipynb` | `20261129T232721Z` | `outputs/module2/pilot/verifications/audit_20261129T232721Z/` |
| `08_lora_fp16_graines_43_44.ipynb` | `20261130T011211Z` | `outputs/imports_colab/lora_fp16_graines_43_44_20261130T011211Z/` |
| `09_qlora_nf4_vs_lora.ipynb` | `20261203T143554Z` | `outputs/imports_colab/qlora_nf4_20261203T143554Z/` |
| `11_rag_securise_llm_banc_adversarial.ipynb` | `20261219T230712Z` | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/` |
| `12_benchmark_efficience_fp16_nf4.ipynb` | `20261219T160234Z` | `outputs/imports_colab/efficience_20261219T160234Z/` |

**Notebooks 10 (évaluation finale) et 11 bis (politique v1 / v2)** : exécutions à usage unique, verrouillées. La copie
conservée dans Colab correspond à une réouverture postérieure où le verrou refuse, comme prévu, une seconde mesure ; elle
ne contient pas les résultats et n'est donc pas publiée ici. Les résultats de l'exécution unique sont dans
`outputs/imports_colab/resultats_ee03fcc19dbb5cf4-20261220T235420Z-1-001/` (notebook 10, gel `ee03fcc19dbb5cf4`) et
`outputs/imports_colab/policy_eval_20261220T124517Z/` (notebook 11 bis), avec les rapports
`docs/RESULTATS_EVALUATION_FINALE.md` et `docs/RECUPERATION_NOTEBOOK11BIS.md`.

Seule modification apportée aux copies : dans la sortie de la cellule 14 du notebook 11, la liste des fichiers personnels
du Google Drive est masquée (seuls les éléments du projet restent affichés).
