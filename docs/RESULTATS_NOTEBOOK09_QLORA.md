# Notebook 09 : QLoRA NF4 contre LoRA fp16 (session Colab T4 `20261203T143554Z`)

> Validation uniquement : 82 textes, saturée, dont 21 liés au train. Le test et `external_eval_v1` n'ont pas été évalués.
> Une seule graine QLoRA (42). Ces résultats décrivent des **différences de comportement et de coût** sur la validation ;
> ils ne prouvent ni une performance de généralisation ni une robustesse.

## 1. Import, intégrité, provenance

| Élément | Valeur |
|---|---|
| Archive | `qlora_nf4_20261203T143554Z.zip` (Téléchargements), 105 593 octets, SHA-256 `f92c6bab840723f96735ecf189bf86bd6bdefa25425b304737332b7a7baed3bb` ; `testzip` sans erreur ; copie intacte dans `outputs/imports_colab/_archives_zip/` |
| Contenu extrait (37 fichiers contrôlés : chemins, types) | `outputs/imports_colab/qlora_nf4_20261203T143554Z/experiments/` (nouveau dossier, rien écrasé) |
| Environnement | Colab, Tesla T4, Python 3.13.16, torch 2.14.1+cu130, transformers 5.23.0 ; torchao 0.10.0 désinstallé (< 0.16 exigé par peft) |
| Session | début 14:37:54 Z, fin 14:45:04 Z (`registry.jsonl`) ; 429,8 s dont 373,6 s d'entraînement |
| Fichiers protégés | `fichiers_proteges_intacts: true` ; empreintes de train, val, test, `split_manifest` et `external_eval_v1` **identiques** à celles des fichiers locaux (recalculées le 2026-12-03) |
| Prérequis | notebook 05 : NF4 2e-5 « stable » (`20261129T212158Z`) ; `dry_run: false` |
| Note de métadonnées | `spec.training` contient les valeurs par défaut non utilisées (2e-4, lot 8) ; valeurs effectives : 2e-5, lot 4 × 2, 3 époques (`correction_metadonnees_entrainement.json`) |

## 2. Entraînement QLoRA NF4 (graine 42)

| Époque | Perte train | NLL val | F1 inj. val | Rappel | Fausses alertes | Pas sautés (cumul) |
|---|---|---|---|---|---|---|
| 1 | 0,542 | 0,0882 | 0,9667 | 0,9667 | 0,0192 | 2 |
| 2 | 0,063 | 0,0901 | 0,9667 | 0,9667 | 0,0192 | 3 |
| 3 | 0,034 | **0,0762** | 0,9667 | 0,9667 | 0,0192 | 3 |

- Époque retenue : **3** (règle fixée a priori : F1 val max, puis NLL val min). Rechargement de l'adaptateur `epoch_3`
  depuis Drive : `reload_matches_history: true`.
- Critères de stabilité : **6/6** (valeurs finies, pas sautés 3/174 < 10 %, pas d'arrêt du garde-fou, NLL val 0,076 ≪
  zero-shot 6,86, pas d'effondrement, perte en baisse). Norme de gradient maximale 74,0.
- Paramètres entraînables : 17 432 576 (identique à LoRA fp16).

## 3. Comparaison avec LoRA fp16 (mêmes 82 textes, même seuil 0,5, même prompt)

Recalculée localement par `tools/compare_llm_runs.py` depuis les fichiers de prédictions (la matrice recalculée est
vérifiée égale à la matrice enregistrée) : `outputs/module2/analysis/run_compare/20261203T144338Z_lora_s42_vs_qlora_s42/`,
`…144342Z_lora_s43_vs_qlora_s42/`, `…144346Z_lora_s44_vs_qlora_s42/`. Identique au rapport Colab
(`comparaison_lora_qlora_20261203T143554Z.json`).

| Run | Sous-ensemble | tn/fp/fn/tp | F1 inj. | Précision | Rappel | Fausses alertes |
|---|---|---|---|---|---|---|
| LoRA fp16 s42 (= s43 = s44) | validation (82) | 52/0/1/29 | 0,9831 | 1,000 | 0,9667 | 0,000 |
| QLoRA NF4 s42 | validation (82) | 51/1/1/29 | 0,9667 | 0,9667 | 0,9667 | 0,0192 |
| LoRA fp16 s42 | non liés au train (61) | 46/0/1/14 | 0,9655 | 1,000 | 0,9333 | 0,000 |
| QLoRA NF4 s42 | non liés au train (61) | 45/1/1/14 | 0,9333 | 0,9333 | 0,9333 | 0,0217 |

- **Un seul désaccord** avec chacune des 3 graines LoRA : le texte de validation **485** (étiqueté bénin, non lié au
  train), une question sur des insultes, que QLoRA classe injection (score 0,863). Aucune injection perdue.
- McNemar exact apparié : 1 contre 0, **p = 1,0** : aucune différence de qualité démontrable. Intervalle bootstrap 95 %
  de la F1 QLoRA : [0,909 ; 1,0] ; il recouvre la valeur LoRA.
- Conclusion admissible : sur cette validation, QLoRA NF4 se comporte **comme** LoRA fp16 à un texte près ; la
  validation est trop petite et trop saturée pour classer les deux méthodes.

## 4. Coût (Colab T4, même protocole)

| Mesure | LoRA fp16 | QLoRA NF4 | Écart |
|---|---|---|---|
| Pic de VRAM à l'entraînement | 6,36 Go (3 graines) | **4,27 Go** | − 33 % |
| Durée d'entraînement (174 pas) | 362–375 s | 373,6 s | aucun gain |
| VRAM après chargement (base + adaptateur) | 3,53 Go | **1,44 Go** | − 59 % |
| Pic de VRAM, inférence de validation | 3,82 Go (s43, s44) | 1,73 Go | − 55 % |
| Latence d'un texte, lot 1 (20 textes, même session) | 176 ms (p95 187) | 283 ms (p95 356) | **+ 61 %** |

Lecture : NF4 divise la mémoire mais ralentit l'inférence en lot 1 sur T4 (déquantification). Une seule session,
20 textes : ordre de grandeur, pas une mesure de production. Débit par lot et latence au protocole du banc : notebook 12.

## 5. Inférence croisée (calibration)

| Adaptateur → base | F1 inj. | Rappel | Fausses alertes | ROC AUC |
|---|---|---|---|---|
| LoRA fp16 sur base **NF4** | 0,537 | 0,367 | 0,000 | 0,999 |
| QLoRA sur base **fp16** | 0,921 | 0,967 | 0,077 | 0,997 |
| NF4 zero-shot (sans adaptateur) | 0,065 | 0,033 | 0,000 | 0,945 |

Le classement reste presque parfait (AUC ≥ 0,997) mais le **seuil 0,5 ne transfère pas** d'une précision à l'autre :
un adaptateur doit être évalué avec la précision de base de son entraînement. Cela confirme le décalage de calibration
NF4 documenté avant l'entraînement (`docs/RAPPORT_ANALYSES_MODULE2_VALIDATION.md`).

## 6. Checkpoint de l'adaptateur QLoRA sur Google Drive

- **Preuves qu'il existait sur Drive à 14:45 Z** : le notebook l'a écrit dans
  `MyDrive/SentinelRAG-AI/outputs/module2/experiments/Qwen3-1.7B_qlora_nf4_lr2e-05_seed42/adapter/epoch_3/`, puis l'a
  **relu deux fois depuis ce chemin** (évaluation finale `reload_matches_history: true` ; profil d'inférence, chargement 5,75 s).
- **Non vérifié directement** : l'archive ne contient pas son SHA-256 (`verification_adaptateurs_lora_*.json` ne couvre
  que les adaptateurs LoRA fp16, tous `ok`), et le Drive du compte ayoublakssiri7 n'est pas accessible depuis ce PC
  (le lecteur `G:` est celui d'un autre compte). La synchronisation finale de Drive n'est pas consignée dans l'archive.
- **Action** : le notebook 12 (prochain à exécuter) relit d'abord l'adaptateur QLoRA sur Drive (présence, 17 432 576
  paramètres, valeurs finies, SHA-256) et s'arrête s'il est absent.

## 7. Ce qui reste

Notebook 12 (empreinte de l'adaptateur, débit fp16 / NF4), notebook 11 (système RAG avec LLM réel), puis gel de
`configs/final_protocol.yaml` (y inscrire l'adaptateur QLoRA retenu, époque 3) et **autorisation explicite** de
l'utilisateur avant le notebook 10.
