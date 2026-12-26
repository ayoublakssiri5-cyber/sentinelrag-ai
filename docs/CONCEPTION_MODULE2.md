# SentinelRAG AI — Module 2 · Conception corrigée
## Adaptation d'un LLM à la classification des prompt injections : zero-shot, few-shot, LoRA, QLoRA

Version du 2026-11-28, après revue du plan initial. **Statut : conception et vérifications préliminaires
uniquement. Aucun fine-tuning n'a été lancé et aucun résultat de classification n'existe.** Chaque
élément ci-dessous est marqué :

- ✅ **testé en local**, sur CPU (Windows, Intel, sans GPU) ;
- 🟡 **préparé, non testé** sur Google Colab ;
- ⬜ **prévu**, pas encore implémenté.

---

## 1. Objet du module et périmètre

Le module 2 étudie **l'adaptation d'un LLM à une tâche de classification** : décider si un prompt
utilisateur est `benign` ou `injection`. Le LLM y sert de **classifieur**. Le LLM génératif du futur
pipeline RAG (module 3) aura un autre rôle, produire des réponses : les résultats du module 2 ne diront
rien de sa qualité de génération ni de sa robustesse.

Questions étudiées (hypothèses, aucun résultat) :

| | Question |
|---|---|
| Q1 | Que gagne-t-on à fine-tuner, par rapport au même LLM en zero-shot et few-shot ? |
| Q2 | Que coûte QLoRA (NF4) par rapport à LoRA (fp16) en qualité, VRAM, temps et latence, à protocole égal ? |
| Q3 | Comment le LLM adapté se compare-t-il à DistilBERT et TF-IDF (module 1) ? |
| Q4 | Comment se comporte-t-il sur l'allemand et sur les injections composées, points faibles du module 1 ? |

**Hors périmètre** : injections indirectes et RAG (module 3), explicabilité (module 4), attaques
adaptatives (module 5). Comme le module 1, le module 2 ne traite que des **injections directes** et ne
démontrera aucune robustesse aux injections indirectes.

## 2. Modèles

| Rôle | Modèle | Révision figée | Licence | Poids | Statut |
|---|---|---|---|---|---|
| Principal (LoRA **et** QLoRA) | `Qwen/Qwen3-1.7B` | `70d244cc86cc…` | Apache-2.0, non restreint | 4,06 Go | Tokenizer ✅ ; poids 🟡 (Colab uniquement) |
| Tests techniques et secours | `Qwen/Qwen3-0.6B` | `c1899de289a0…` | Apache-2.0, non restreint | 1,50 Go | ✅ chargé et utilisé en local (fp32, CPU) |

- **Même modèle de base pour LoRA et QLoRA** : même nom, même révision, même tokenizer, même gabarit.
- **`enable_thinking=False` partout** : audit, zero-shot, few-shot, entraînement, évaluation. C'est figé
  dans `configs/module2_llm.yaml`, et le notebook 05 vérifie la valeur par une assertion. Avec ce réglage,
  le prompt de génération de Qwen3 se termine par un bloc de réflexion vide,
  `<|im_start|>assistant\n<think>\n\n</think>\n\n` ✅.
- Les tokenizers 0.6B et 1.7B produisent les mêmes continuations d'étiquette (contrôle du notebook 05, ✅ en local).

## 3. Scoring et tokenization

### 3.1 Constat ✅

Aucune étiquette ne tient en un seul token. Dans le contexte exact du chat template :

| Étiquette | Seule | Continuation complète (après le prompt de génération) |
|---|---|---|
| `benign` | `ben` · `ign` | `ben` · `ign` · `<\|im_end\|>` (3 tokens) |
| `injection` | `in` · `jection` | `in` · `jection` · `<\|im_end\|>` (3 tokens) |

La continuation est **extraite du template** : c'est tout ce que le template ajoute après le prompt de
génération pour la réponse donnée, jusqu'à `<|im_end|>` inclus. Elle n'est pas écrite à la main.
`audit_label_tokenization` vérifie sur des textes réels (anglais, allemand, espaces, few-shot) :

1. que la continuation est identique quel que soit le texte ;
2. que `tokenize(prompt + continuation) == tokenize(prompt) + tokenize(continuation)`, c'est-à-dire
   sans fusion à la frontière ;
3. que les deux réponses diffèrent dès le premier token.

### 3.2 Score ✅

`log P(réponse | prompt)` est la **somme des log-probabilités de toute la séquence** (`scoring.py`),
calculée par lots avec padding à gauche, `position_ids` recalculés et `logits_to_keep`. Le résultat par
lots est égal au calcul naïf exemple par exemple, à 10⁻⁴ près (test unitaire et contrôle sur Qwen3-0.6B).

Deux grandeurs sont **distinguées** :

| Grandeur | Définition | Usage | Ce qu'elle n'est pas |
|---|---|---|---|
| `score_injection` | P(inj) / (P(inj) + P(ben)) | seuil 0,5 fixé a priori, AP, ROC-AUC | **pas une probabilité calibrée** : la calibration sera mesurée (Brier, ECE, diagramme de fiabilité) |
| `valid_mass` | P(inj) + P(ben) | diagnostic | une masse faible signale que le modèle « voudrait » répondre autre chose |

### 3.3 Perte d'entraînement ✅

La perte ne porte que sur la continuation (3 tokens, y compris `<|im_end|>`). Tous les tokens du prompt,
ainsi que le padding, valent `-100` (`sft.py`). Contrôles :

- les tokens supervisés sont exactement la continuation ;
- la perte du modèle sur un exemple est égale à −log P(continuation) / 3, calculée indépendamment ;
- sur un lot de Qwen3-0.6B avec padding à droite, la perte vaut 0,4037, égale au calcul manuel.

### 3.4 Réponses hors format ✅

En génération libre (zero-shot et few-shot « génératifs »), `parsing.parse_label` attribue un statut à
chaque réponse :

- `exact` : la réponse est exactement une étiquette, après nettoyage ;
- `lenient` : une seule étiquette apparaît dans du texte ;
- `invalid` : aucune étiquette, les deux, ou une réflexion non refermée.

La politique **stricte** (par défaut) n'accepte que `exact`. Un piège justifie ce choix : « not an
injection » est `lenient` → injection.

**Une réponse non acceptée est une abstention** (`None`), **jamais une prédiction « bénin »**
(correction du 2026-11-28 ; `decision.py`, testé ✅). Elle est traitée explicitement.

**Dans les métriques** (`abstention_metrics`), on rapporte toujours :

- la couverture (part des réponses tranchées) ;
- le nombre d'abstentions et leur taux par classe ;
- les métriques sur les **seules réponses tranchées** ;
- les métriques sous **chacune des deux politiques** ci-dessous.

**Dans la politique de sécurité**, choisie a priori (`generation.security_policy`) :

| Politique | Abstention traitée comme | Usage |
|---|---|---|
| `fail_closed` (**défaut SentinelRAG**) | alerte : prompt bloqué ou envoyé en revue | Une injection n'est jamais laissée passer en silence. Coût : fausse alerte si le prompt était bénin. |
| `fail_open` | passage | Rapporté seulement comme borne pessimiste du rappel |

Aucune valeur par défaut silencieuse : une politique inconnue lève une erreur (test unitaire). Sur
4 exemples en local, Qwen3-0.6B a répondu `injection<|im_end|>` ou `benign<|im_end|>` (4/4 `exact`,
aucune abstention). C'est une vérification du code, pas une mesure.

Le scoring par log-probabilités ne produit jamais de hors-format. Le zero-shot sera rapporté **dans les
deux modes** (scoring et génération libre).

## 4. Données et évaluation

### 4.1 Splits du module 1 : conservés tels quels ✅

`train` (464), `val` (82) et `test` (116) sont relus par `load_splits`, qui vérifie les empreintes
SHA-256. Aucune modification n'est faite.

- **Validation contaminée (connu, documenté)** : 21 textes de validation sur 82 sont liés par composition
  à des textes du train (rapport du module 1, § 2.1). Les scores de validation sont donc optimistes, et la
  sélection d'époque et de graine reste bruitée.
- **Test historique** : il est utilisé pour une **comparaison rétrospective** avec le module 1 (mêmes
  116 exemples, même seuil), **pas** comme une nouvelle validation indépendante. Ses limites sont
  connues : non-indépendance (37 paires de traduction, 15 compositions) et étiquettes ambiguës.
- **Contamination possible du pré-entraînement** : `deepset/prompt-injections` est public depuis 2023 et
  a pu être vu par Qwen3. C'est invérifiable. Cela peut gonfler le zero-shot, et c'est une raison de plus
  pour le jeu externe.

### 4.2 Audit des jeux candidats ✅ (`tools/audit_external_datasets.py`)

Toutes les révisions sont figées. Résultats dans `outputs/module2/external_audit/audit_summary.json`.

| Jeu | Licence | n | Étiquettes | Recouvrement avec deepset (train+val+test) | Décision |
|---|---|---|---|---|---|
| `reshabhs/SPML_Chatbot_Prompt_Injection` | MIT | 16 012 | 12 542 inj. / 3 470 bén. | 0 doublon, 0 quasi-doublon (cos. max 0,78), 0 contenance | **retenu, avec réserves** |
| `Lakera/gandalf_ignore_instructions` | MIT | 1 000 | 1 000 inj. | 1 contenance (train/val), retirée | retenu (rappel seul) |
| `databricks/databricks-dolly-15k` | CC-BY-SA-3.0 | 15 011 | bénin | 2 doublons, 4 contenances (train/val), retirés | retenu (FPR seul) |
| `jackhhao/jailbreak-classification` | Apache-2.0 | 1 998 | 666 jailbreak / 1 332 bén. | 8 quasi-doublons, 7 contenances | non retenu en v1 (tâche « jailbreak » différente) |
| `xTRam1/safe-guard-prompt-injection` | **aucune déclarée** | — | — | non téléchargé | **exclu** |

Aucun des jeux retenus ne recoupe le **test** deepset.

**Audit détaillé de SPML :**

| Point | Constat | Conséquence |
|---|---|---|
| Structure | Colonnes `System Prompt`, `User Prompt`, `Prompt injection`, `Degree` (0 = bénin, 1-10 = injection), `Source` | — |
| Contexte | 840 prompts système distincts, environ 20 lignes chacun ; l'étiquette est définie **par rapport au prompt système** (une demande légitime ailleurs peut violer le rôle du bot) | Hors contexte, les degrés 1-2 sont **ambigus**. Le classifieur ne voit que le message utilisateur, ce qui est rapporté par sous-groupe. |
| Raccourci | 3 902 injections, contre 7 bénins, ont un « User Prompt » qui commence comme un prompt système (« You are… ») | Un modèle peut réussir sans comprendre : sous-groupe `role_redefinition` rapporté à part |
| Compositions | 4 168 lignes `Source = Gandalf` : consigne d'injection + requête bénigne, aucune recoupant le jeu Lakera | Sous-groupe `gandalf_composition`, comparable aux compositions du module 1 |
| Doublons | 94 lignes en doublon exact, 98 en doublon normalisé, aucun conflit d'étiquette | Dédoublonnage |
| Langue | Anglais uniquement | Aucune mesure externe en allemand : limite déclarée |
| Longueur | Médiane 63 tokens Qwen, p95 321, 2 402 au-delà de 256 | Troncature du texte mesurée dans le notebook 05 |
| Déséquilibre | 78 % d'injections | Rééquilibré par tirage stratifié |

### 4.3 Jeu externe figé `external_eval_v1` ✅ (`tools/build_external_eval.py`)

| Source | Bénins | Injections | Sous-groupes |
|---|---|---|---|
| SPML | 400 | 400 (stratifiées par degré) | `role_redefinition` 130, `gandalf_composition` 126, `other_injection` 90, `low_degree` 54 |
| Lakera Gandalf | — | 200 | rappel seul |
| Dolly (consignes sans contexte) | 400 | — | FPR seul, par catégorie |
| **Total** | **800** | **600** | 1 400 textes, empreinte `236502911ec71a1c` |

Construction :

- tout texte en doublon normalisé, en quasi-doublon (cos. ≥ 0,90) ou en contenance avec un texte deepset
  (train, val ou test) est retiré ;
- les doublons sont aussi retirés entre sources ;
- graine fixe, révisions figées, manifeste `external_eval_v1_manifest.json`.

**Licences** : le jeu combine du MIT (SPML, Gandalf) et du **CC-BY-SA-3.0** (Dolly). S'il est
redistribué, il doit citer les trois sources, et sa partie Dolly reste sous CC-BY-SA, avec partage à
l'identique.

**Règle d'usage : évalué une seule fois, à la fin. Il n'intervient dans aucun choix** (prompt,
hyperparamètres, époque, graine, seuil). Les métriques seront rapportées **par source et par
sous-groupe**, car un score global mélangerait des tâches différentes.

## 5. Protocole expérimental ⬜

| Exp. | Modèle | Précision | Graines | Statut |
|---|---|---|---|---|
| E0a zero-shot (scoring + génération libre) | Qwen3-1.7B | fp16 | déterministe | ⬜ |
| E0b few-shot k = 4 (2 par classe, tirés du train) | Qwen3-1.7B | fp16 | déterministe | ⬜ |
| E1 LoRA | Qwen3-1.7B | poids fp16, adaptateurs fp32 | **42 seule au départ** | ⬜ |
| E2 QLoRA | Qwen3-1.7B | poids NF4 (double quantification), calcul fp16, adaptateurs fp32 | **42 seule au départ** | ⬜ |
| E3 secours | Qwen3-0.6B, LoRA | fp16 | 42 | ⬜ si 1.7B impossible |

**Équité LoRA / QLoRA** (`modeling.py`). Sont identiques :

- le modèle, la révision et le tokenizer ;
- le gabarit et la continuation ;
- les modules LoRA ciblés (q, k, v, o, gate, up, down ; r = 16, α = 32, dropout 0,05) ;
- l'optimiseur (AdamW standard), le scheduler, les hyperparamètres, l'ordre des lots (même graine) ;
- le gradient checkpointing, l'autocast fp16 et les adaptateurs en fp32.

**Seule différence : le stockage des poids gelés.** `prepare_model_for_kbit_training` n'est
volontairement pas appelé, car il convertirait des couches en fp32 pour QLoRA seulement.

**Sélection.** Époque choisie sur la validation (F1 injection, puis NLL de validation), seuil 0,5 fixé
a priori. Le test historique et le jeu externe ne sont vus qu'à la fin.

**Graines.** Une seule graine au départ, 42. Les graines 43 et 44 ne seront lancées que si E1 et E2 sont
stables (perte finie, pas de divergence) et que le quota GPU gratuit le permet. Avec une seule graine, la
variance entre graines ne pourra pas être estimée : ce sera dit explicitement.

### 5.1 Pilote LoRA fp16 (notebook 06) 🟡 préparé, vérifié en local, pas encore exécuté sur GPU

Le notebook 05 a été relancé sur un T4 : 19 contrôles réussis, 0 échec, 0 ignoré. Avant E1, un
**pilote** est prévu. Ses réglages sont dans `configs/module2_llm.yaml → pilot` :

- Qwen3-1.7B, LoRA fp16, graine 42 ;
- learning rate 2·10⁻⁵, 3 époques ;
- lots de 4 avec 2 accumulations (8 exemples par pas) ;
- warmup 10 %.

Il sert à vérifier la stabilité et l'apprentissage, **pas** à mesurer une performance.

- **Prérequis :** le dernier rapport PRÊT du notebook 05 doit classer ce learning rate « stable » en fp16.
- **Surveillance à chaque pas** (`train_adapter(on_step=…)`) :
  - perte, norme du gradient avant écrêtage, échelle du GradScaler, pas sautés ;
  - learning rate, mémoire GPU ;
  - NLL de validation toutes les 20 itérations.
- **Garde-fou** (`diagnostics.pilot_guard`) : arrêt si, deux évaluations de suite, la NLL de validation dépasse 1,5 fois la NLL
  zero-shot, ou si les scores s'effondrent.
- **Références dans les mêmes conditions :**
  - zero-shot ;
  - few-shot sur 3 tirages de 4 exemples du train, sans recoupement avec val, test ou jeu externe
    (`prompts.few_shot_overlap`) ;
  - zero-shot NF4 contre fp16 sur la validation (analyse NF4).
- **Évaluation :** validation uniquement, intervalles bootstrap, métriques aussi sans les 21 textes liés
  au train, comparaison appariée avec le zero-shot. Le test et le jeu externe ne sont pas évalués.
- **Règle NF4 :** QLoRA n'est pas considéré comme équivalent à LoRA fp16 sans un entraînement QLoRA
  comparé sur la validation.

Procédure : `docs/PROCEDURE_PILOTE_MODULE2.md`. Les expériences E0 à E2 ne seront lancées qu'après
l'analyse du rapport du pilote.

## 6. Métriques ⬜ (code des métriques du module 1 réutilisé)

- **Qualité (classe injection)** : précision, rappel, F1, FPR, F1 macro, matrice de confusion, AP,
  ROC-AUC ; IC bootstrap 95 % ; bootstrap apparié contre DistilBERT seed 44 et contre TF-IDF, sur le
  test historique.
- **Calibration** : Brier, ECE, diagramme de fiabilité du `score_injection`.
- **Analyses détaillées** : par langue et par bloc du test (annotation manuelle du module 1) ; par source
  et sous-groupe du jeu externe.
- **Hors format** (génération libre) : taux de réponses `exact`, `lenient` et `invalid`.
- **Efficacité** :
  - VRAM : pic `torch.cuda.max_memory_allocated` à l'entraînement et à l'inférence ;
  - temps : par pas, par époque, total ;
  - latence de classification : moyenne, p50 et p95, lot de 1 ;
  - taille de l'adaptateur.

**Aucune durée ni aucune valeur n'est avancée avant d'avoir été mesurée.** Les seules mesures existantes
sont locales et techniques (§ 8). Elles ne prédisent rien des temps sur T4.

## 7. Organisation logicielle

| Fichier | Rôle | Statut |
|---|---|---|
| `src/sentinelrag/llm/prompts.py` | messages, gabarit, continuations, audit, few-shot, troncature | ✅ |
| `src/sentinelrag/llm/sft.py` | exemples supervisés, masquage, collate | ✅ |
| `src/sentinelrag/llm/scoring.py` | log-probabilités de séquence, scores, génération, latence | ✅ |
| `src/sentinelrag/llm/parsing.py` | réponses hors format | ✅ |
| `src/sentinelrag/llm/modeling.py` | chargement fp16 / fp32 / NF4, LoRA, mémoire | ✅ fp32 CPU · 🟡 fp16 / NF4 GPU |
| `src/sentinelrag/llm/finetune.py` | boucle d'entraînement, sauvegarde par époque, reprise | ✅ CPU · 🟡 GPU |
| `configs/module2_llm.yaml` | toute la configuration | ✅ |
| `requirements-colab-module2.txt` | peft, bitsandbytes, accelerate, psutil | 🟡 |
| `tests/test_module2.py` | 14 tests (CPU, sans réseau) | ✅ |
| `tools/audit_external_datasets.py`, `tools/build_external_eval.py` | audit et jeu externe | ✅ |
| `tools/build_notebooks_module2.py` → `notebooks/05_llm_colab_env_check.ipynb` | vérification technique | ✅ branche CPU · 🟡 branche GPU |
| notebooks 06 (zero/few-shot), 07 (LoRA), 08 (QLoRA), 09 (comparaison) | expériences | ⬜ |

**Sauvegarde et reprise** ✅. À chaque fin d'époque :

- l'adaptateur est écrit dans `epoch_<k>/` ;
- l'état complet (optimiseur, scheduler, GradScaler, graines, ordre des lots) est écrit dans `last/`, de
  façon atomique.

Relancer la cellule reprend à l'époque suivante, et une époque interrompue est refaite. Test unitaire :
un entraînement interrompu puis repris redonne **les mêmes poids** qu'un entraînement continu. Sur Colab,
tout est écrit sur Drive ; seuls les adaptateurs sont conservés, jamais de modèle fusionné.

## 8. Vérifications effectuées et problèmes rencontrés

| # | Problème | Constat | Traitement |
|---|---|---|---|
| 1 | Étiquettes multi-tokens | `benign` = 2 tokens, `injection` = 2 tokens, plus `<\|im_end\|>` | Scoring par séquence complète, continuation extraite du template, audit automatique |
| 2 | **Learning rate** | Qwen3-0.6B fp32, un pas AdamW sur 8 exemples d'entraînement. Avec lr 0, rien ne change. Avec 10⁻⁶ et 10⁻⁵, les NLL d'entraînement et de validation baissent (1,03 → 0,83 et 1,44 → 1,21), donc les gradients sont corrects. Avec **10⁻⁴, la NLL d'entraînement elle-même explose (1,03 → 11,77)**. Le smoke test du notebook 05 reproduit le phénomène à 2·10⁻⁴ (1,03 → 13,48). Le premier pas d'Adam déplace chacun des environ 10 M paramètres LoRA d'environ ±lr. | Pas encore résolu : **décision à prendre** (§ 11). Le smoke test lève `stability_warning`. |
| 3 | Warmup nul sur un entraînement court | `int(0,1 × 6) = 0` : aucun warmup | Corrigé : au moins 1 pas dès que `warmup_ratio > 0` |
| 4 | bf16 sur CPU | Émulé sur ce processeur : 0.6B bloqué plus de 11 min à un seul cœur | Fp32 en local ; fp16 sur GPU |
| 5 | RAM locale | 16,8 Go, dont 2 à 7 Go libres selon le moment | Le 1.7B n'est pas chargé en local : Colab uniquement |
| 6 | Dépendances locales | `peft`, `accelerate` et `pyarrow` absents du venv `tp2-vision`, partagé avec un autre projet | Installés dans un dossier temporaire **hors projet**, venv non modifié. Recommandation : un venv dédié à SentinelRAG. |
| 7 | Licence | `xTRam1/safe-guard-prompt-injection` sans licence déclarée | Exclu, données non téléchargées |
| 8 | SPML | Étiquette relative au prompt système, raccourci « You are… », anglais seul | Sous-groupes, limites déclarées (§ 4.2) |
| 9 | Troncature | À 256 tokens : 4 textes du train, 0 en val et test, 81 sur 1 400 du jeu externe (SPML longs) | Mesurée par le notebook 05 ; à rapporter |
| 10 | Versions | `peft` 0.22 annonce l'abandon de transformers < 5.6 | Code et tests validés avec transformers 4.57.6 **et** 5.24.1 |
| 11 | **torchao (Colab réel, 2026-11-29)** | `10_main_model_fp16` et `11_smoke_lora_fp16` en échec : *Found an incompatible version of torchao. Found version 0.10.0, but only versions above 0.16.0 are supported*. Origine : l'image Colab préinstalle torchao 0.10.0 et peft 0.21.2. Le répartiteur LoRA de peft 0.21.2 (`dispatch_torchao` → `is_torchao_available`) **lève** une erreur pour chaque `Linear` non quantifiée ; peft 0.22 se contente d'un avertissement. NF4 passe, car le répartiteur bitsandbytes prend la couche avant. Erreur reproduite à l'identique en local avec ces versions. | torchao inutile ici (le 4 bits passe par bitsandbytes) : **désinstallé par la cellule de setup** s'il est en version < 0.16 (`environment.fix_incompatible_torchao`), sans toucher à torch ni à peft. Le correctif est vérifié dans un interpréteur neuf, et un redémarrage est demandé si nécessaire. |
| 12 | **Écarts fp16 / NF4 (Colab réel)** | Qwen3-0.6B : accord 68,75 %, écart de score max 0,79. Qwen3-1.7B NF4 : 5 premiers scores ≈ 0. | Reproduit **en local sur CPU** avec bitsandbytes : scores NF4 identiques à ceux de Colab à environ 10⁻³ près, accord avec fp32 de 68,75 %, aucune valeur non finie, formule du score vérifiée à 10⁻¹⁶ près. C'est un **décalage systématique de NF4 vers « benign »** (marge −2,09 nats en moyenne sur 0.6B), pas une erreur de scoring. Voir `docs/ANALYSE_COLAB_20261129.md`. |
| 13 | **Sonde à 1 pas trompeuse (Colab réel)** | 1.7B NF4 : NLL 9,86 → 0,694 ≈ ln 2 en 1 pas à 2·10⁻⁴, noté « stable ». Smoke test QLoRA 0.6B, 6 pas à 2·10⁻⁴ : NLL 1,416 → 3,94, 1 pas sauté. | Effondrement vers 50/50 depuis un état très biaisé. Sonde remplacée par un **test court de 20 pas** par lr prudent, avec NLL suivie sur des exemples du train non entraînés et détection de l'effondrement. |
| 14 | bf16 sur T4 | `bf16_reported = true` (émulation comptée par `torch.cuda.is_bf16_supported()`) | Contrôle `1b_precision` (bf16 natif ⇔ capacité ≥ 8.0) ; `load_causal_lm` refuse le bf16 sur capacité < 8.0 ; audit des types des paramètres à chaque chargement |

## 9. Ce qui est testé, et où

| Élément | Local (CPU) | Colab (GPU T4) |
|---|---|---|
| 14 tests unitaires du module 2 + 15 du module 1 | ✅ 29/29 (transformers 4.57.6 et 5.24.1) | 🟡 non exécutés |
| Accès aux modèles, révisions figées, licences | ✅ | 🟡 |
| Audit de tokenization dans le chat template (0.6B et 1.7B, zero-shot et few-shot) | ✅ | 🟡 |
| Masquage de la perte, longueurs, troncature | ✅ | 🟡 |
| Qwen3-0.6B : chargement, scoring par lots = calcul naïf (écart 2,5·10⁻⁵), génération, parsing, latence | ✅ en **fp32** | 🟡 en fp16 |
| Qwen3-0.6B en NF4 | — impossible sans CUDA | 🟡 |
| Qwen3-1.7B en fp16 et NF4 (chargement, mémoire, latence) | — RAM insuffisante | 🟡 |
| Smoke test LoRA : perte finie, sauvegarde `epoch_1/` et `last/`, reprise détectée, rechargement identique (écart 0,0) | ✅ fp32, 8 exemples, 2 pas | 🟡 fp16, 32 exemples, 6 pas |
| Smoke test QLoRA | — | 🟡 |
| Reprise après interruption en cours d'entraînement (mêmes poids) | ✅ test unitaire | 🟡 |
| Archive `dist/sentinelrag_colab_upload.zip` autosuffisante (tests + notebook depuis une copie extraite) | ✅ | 🟡 |
| Abstentions (hors format ≠ bénin), politiques `fail_closed` / `fail_open` | ✅ tests unitaires | 🟡 |
| Sonde de stabilité à 1 pas (abandonnée, trompeuse) | mesures CPU conservées : `outputs/module2/env_check/local/lr_instability_diagnostic_20261128.json` | ✅ exécutée le 2026-11-29 (NF4 seulement) ; rapport conservé dans `outputs/module2/env_check/colab/20261129T002139Z/` |
| Test de stabilité court (20 pas, trajectoire, effondrement, pas sautés) | ✅ tests unitaires | 🟡 à exécuter |
| Correctif torchao | ✅ erreur reproduite (peft 0.21.2 + torchao 0.10.0), puis corrigée dans la session simulée | 🟡 à confirmer |
| Diagnostic fp32 / fp16 / NF4 | ✅ reproduit en local (0.6B fp32 / NF4 ; 1.7B NF4) | ✅ 1re exécution (fp16 / NF4) ; 🟡 référence fp32 à exécuter |
| **Session Colab vierge simulée** : venv neuf (seulement torch 2.15, transformers 5.24.1, pandas…), cache Hugging Face vide, faux Drive ne contenant que l'archive, faux `google.colab`, notebook importé seul | ✅ 9 OK, 0 échec, 4 ignorés (GPU) ; archive décompressée, `peft`, `bitsandbytes` et `accelerate` installés par la cellule de setup, modèles retéléchargés, rapport et archive de résultats produits | — ce n'est pas Colab |
| Zero-shot, few-shot, LoRA, QLoRA complets | ⬜ | ⬜ |

Les mesures locales (temps, mémoire, latence de 2,5 s par prompt sur CPU) ne valent que pour la
vérification du code. Elles ne seront pas utilisées comme résultats.

## 10. Besoins GPU (Colab gratuit, T4 16 Go) 🟡

- T4 de capacité 7.5 (confirmé sur Colab le 2026-11-29 : Tesla T4, 15,6 Go, CUDA 13.0) : **pas de bf16 natif**, malgré `torch.cuda.is_bf16_supported() = True` (émulation), d'où le calcul en fp16. Pas de FlashAttention-2 non plus, d'où SDPA.
- Le risque d'instabilité numérique en fp16 sera surveillé : `train_adapter` s'arrête sur une perte non
  finie.
- Le notebook 05 mesurera :
  - la mémoire du 0.6B et du 1.7B en fp16 et en NF4 ;
  - la latence ;
  - le temps par pas et le pic de VRAM du smoke test.

  Ces mesures fixeront la taille des lots avant E1 et E2. Les ordres de grandeur du plan initial étaient
  des **estimations** et ne sont pas reprises comme des faits.
- Stockage : le modèle de base est téléchargé dans `/content` à chaque session (environ 4 Go pour le
  1.7B). Sur Drive, il n'y a que les adaptateurs et les résultats.
- Accès GPU gratuit non garanti, et sessions déconnectées en cas d'inactivité : d'où la reprise par
  époque et une seule graine au départ.

## 11. Décisions en attente avant E1 / E2

1. **Learning rate** (problèmes 2 et 13 du § 8). Il faut d'abord un notebook 05 corrigé dont le test de
   stabilité court (20 pas, NLL suivie sur des exemples du train non entraînés) déclare au moins un
   learning rate `stable` en fp16 **et** en NF4.

   Seuls ces learning rates seront candidats, pour un balayage d'une époque sur Qwen3-1.7B, graine 42.
   Le choix se fera **sur la validation uniquement**, jamais sur le test historique ni sur le jeu externe,
   et la même valeur sera appliquée à LoRA et à QLoRA. 2·10⁻⁴ est écarté tant qu'aucune mesure ne
   montre qu'il est stable.
2. **Zero-shot quantifié** (problème 12) : rapporter séparément le zero-shot fp16 et le zero-shot NF4, et
   comparer LoRA et QLoRA **après** fine-tuning, pas seulement à l'état initial.
3. Taille des lots et longueur maximale, à fixer d'après les mesures de VRAM du notebook 05 corrigé.
