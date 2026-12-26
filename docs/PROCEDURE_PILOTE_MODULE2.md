# Pilote LoRA fp16 de Qwen3-1.7B sur Google Colab gratuit (notebook 06)

Le notebook 06 fait **un seul** entraînement LoRA fp16 de Qwen3-1.7B :

- graine 42 ;
- learning rate 2·10⁻⁵ ;
- 3 époques sur les 464 textes du train ;
- lots de 4 avec 2 accumulations, soit 8 exemples par pas et 58 pas par époque.

Il est évalué sur la **validation uniquement**. Ce n'est pas une expérience finale : ses chiffres ne
prouvent ni la performance ni la robustesse. Les expériences complètes ne seront lancées qu'après
l'analyse de son rapport.

**Prérequis :** un rapport **PRÊT** du notebook 05 dans `Mon Drive/SentinelRAG-AI/outputs/module2/env_check/colab/`, sur le
même compte Google. Le notebook 06 le relit et refuse de démarrer si le test de stabilité de ce rapport
n'a pas classé 2·10⁻⁵ « stable » en fp16.

## Ce que fait le notebook

| § | Étape | Calculé une seule fois ? |
|---|---|---|
| 1 | GPU, précision (fp16 sur T4), verdict de stabilité du notebook 05 | — |
| 2 | Splits du module 1 en lecture seule ; contrôle des exemples few-shot (aucun ne vient de val, test ou jeu externe) ; repérage des 21 textes de validation liés au train | — |
| 4 | **Analyse NF4** : zero-shot NF4 et fp16 sur les 82 textes de validation (accord, décalage de marge, injections perdues) | oui |
| 5 | Références **zero-shot** et **few-shot** (3 tirages de 4 exemples du train), dans les mêmes conditions | oui |
| 6 | Entraînement, journal pas à pas, garde-fou, sauvegarde par époque | reprise par époque |
| 7 | Époque retenue sur la validation, puis évaluation et comparaison appariée avec le zero-shot | oui |
| 8 | Critères de stabilité, rapport, archive sans les poids | un rapport par session |

**Ne sont jamais évalués :** le test historique et le jeu externe. Leurs empreintes SHA-256 sont
comparées au début et à la fin, comme celles des splits.

## Pas à pas

1. **Drive.** Gardez le dossier `SentinelRAG-AI`, qui contient le rapport du notebook 05. Mettez
   l'ancienne `sentinelrag_colab_upload.zip` à la corbeille, déposez la nouvelle à la racine de
   « Mon Drive » et attendez la fin du transfert. Le notebook met le code à jour sans toucher à
   `outputs/`.
2. **Colab.** Faites *Fichier → Importer un notebook*, puis choisissez `06_llm_pilot_lora_fp16.ipynb`.
3. Faites *Exécution → Modifier le type d'exécution → GPU T4 → Enregistrer*.
4. Faites *Exécution → Tout exécuter*, puis autorisez Google Drive avec le même compte. Les étapes
   `1/5` à `5/5` s'affichent, comme dans le notebook 05.
5. **Laissez l'onglet ouvert.** Pendant l'entraînement, une ligne s'affiche tous les 10 pas, et la NLL
   de validation tous les 20 pas. Chaque ligne comprend une **estimation du temps restant**, calculée sur
   les pas déjà faits. La durée sur T4 n'a pas encore été mesurée : elle sera dans le rapport.
6. **À la fin**, l'archive `pilot_<nom>_<session>.zip` se télécharge. Elle contient le rapport, le
   journal pas à pas et les prédictions de validation, sans les poids. Envoyez-moi
   `pilot_report_<session>.json`, ou l'archive.
7. Libérez le GPU : *Exécution → Déconnecter et supprimer l'environnement d'exécution*.

## Déconnexion, quota et reprise

- **Déconnexion pendant l'entraînement.** Relancez *Tout exécuter* (étapes 2 à 4). Rien n'est
  recalculé :
  - l'analyse NF4 et les références sont relues depuis Drive ;
  - l'entraînement reprend après la dernière **époque terminée** ;
  - une époque interrompue est refaite.
- **Arrêt par le garde-fou.** Il se déclenche si, deux évaluations de suite, la NLL de validation
  dépasse 1,5 fois la NLL zero-shot ou les scores s'effondrent, et tout de suite en cas de valeur non
  finie. Le notebook l'enregistre dans `arret_garde_fou.json` et passe au
  rapport. Une nouvelle session ne relance pas un pilote arrêté. Pour changer de réglage, il faut
  modifier la config : un autre learning rate crée un autre dossier.
- **Espace sur Drive.** Comptez environ 0,5 Go pour les adaptateurs (environ 70 Mo par époque) et l'état
  de reprise (`adapter/last`). Ils restent sur Drive.
- **Quota GPU gratuit.** Il est limité et variable. Si T4 n'est plus proposé, réessayez plus tard :
  l'entraînement reprend où il s'était arrêté.

## Ce que je regarderai dans le rapport

- `criteres_stabilite` et `verdict_stabilite` :
  - valeurs finies ;
  - moins de 10 % de pas sautés ;
  - pas d'arrêt par le garde-fou ;
  - NLL de validation sous le zero-shot ;
  - pas d'effondrement ;
  - perte en baisse.

  Ce verdict concerne la **stabilité**, pas la performance.
- `entrainement.trajectoire_nll_validation`, `pas_sautes`, `norme_gradient_max` et `pic_vram_gb`.
- `references_validation` et `evaluation_validation_pilote` :
  - F1 injection, rappel, taux de fausses alertes ;
  - intervalles bootstrap ;
  - métriques sur la validation **sans** les 21 textes liés au train ;
  - abstentions en génération libre.
- `analyse_nf4` : avant de considérer QLoRA comme équivalent, il faudra un entraînement QLoRA comparé
  sur la validation.

**À ne pas faire :**
- Ne lancez pas les notebooks 01 à 04.
- Ne modifiez pas `FORCER_LR_NON_VALIDE` sans raison. Ce paramètre est consigné dans le rapport.
