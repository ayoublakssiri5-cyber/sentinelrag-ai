# Notebook 09k (QLoRA) sur Kaggle gratuit : procédure courte

Fichiers dans `dist/kaggle/`, version de code **`95a75eba58c8`**. Le notebook refuse un paquet d'une autre
version. Utilisez toujours le notebook et le paquet **du même dossier** ; la paire précédente (`be7b83db3f03`, seul le module 3
diffère) est archivée dans `dist/kaggle/_archive_be7b83db3f03/` et reste valable si vous l'avez déjà déposée.

- `sentinelrag_kaggle_bundle.zip` (0,23 Mo, sans poids, **sans test ni `external_eval_v1`**) ;
- `09k_qlora_nf4_kaggle.ipynb`.

Rien n'est supposé disponible sur Kaggle. Le notebook vérifie le GPU, Internet, le paquet et la persistance au
démarrage, et s'arrête avec la marche à suivre si un élément manque. Il n'a été exécuté **qu'en local**, en
vérification du code sur un modèle minuscule (voir § 4).

## 1. Préparation (une fois)

1. Sur kaggle.com, faites *Settings → Phone verification*, sans laquelle le GPU et Internet ne sont pas
   accessibles. Notez votre quota GPU (indiqué ≈ 30 h par semaine, à vérifier).
2. *Datasets → New Dataset* : déposez `sentinelrag_kaggle_bundle.zip`, titre `sentinelrag-bundle`, visibilité
   **Private**, puis *Create*.
3. *Code → New Notebook → File → Import Notebook* : choisissez `09k_qlora_nf4_kaggle.ipynb`.
4. Dans le panneau de droite :
   - **Accelerator** : `GPU T4 x2` ;
   - **Internet** : `On` ;
   - **Persistence** : `Files only` (si l'option existe) ;
   - **Add Input → Your Datasets** : `sentinelrag-bundle`.

## 2. Une seule exécution, en arrière-plan (recommandé)

**Choisissez un seul mode d'exécution.**

- *Save & Run All* relance **tout** le notebook dans un nouvel environnement.
- Si vous avez déjà tout exécuté en session interactive, un *Save & Run All* refait l'entraînement : environ
  30 min de quota consommées une deuxième fois, pour un 2e résultat distinct.

Mode recommandé, sans session interactive :

1. Faites *Save Version → Save & Run All (Commit) → Save*. Vous pouvez fermer l'onglet.
2. Attendez la fin, soit environ 30 à 45 min. Suivez l'avancement dans *Your Work → la version → Logs*.
3. Si la version échoue dès le début, ouvrez ses *Logs*. Le message du notebook dit quoi corriger : GPU,
   Internet, paquet ou quota.

Si vous préférez une session interactive :

- faites *Run All* et suivez les messages ;
- à la fin, faites **Save Version → Quick Save** : cela enregistre les sorties **sans relancer**. Le notebook le
  rappelle au démarrage.

## 3. Récupérer les résultats (fiable)

1. Ouvrez la version enregistrée, onglet **Output**.
2. Téléchargez `SentinelRAG-AI/outputs/module2/experiments/qlora_nf4_<session>.zip`. Il contient les rapports, les
   journaux, les prédictions de validation et la note de métadonnées, **sans** poids.
3. En local : `python tools/import_colab_archive.py qlora_nf4_<session>.zip`. L'archive est contrôlée, puis extraite
   dans un nouveau dossier, sans rien écraser.
4. Les adaptateurs QLoRA (≈ 0,5 Go) restent dans la sortie **privée** de la version Kaggle. Ne les téléchargez
   que si vous le décidez.

## 4. Coupure ou échec en cours de route

| Situation | Action | Résultat |
|---|---|---|
| Session coupée, persistance active | rouvrir, puis *Run All* | code mis à jour sans écraser `outputs/` ; QLoRA reprend à l'époque suivante |
| Version coupée (12 h, quota) après au moins une époque sauvegardée dans une version | nouvelle version avec **Add Input → Notebook Output** de la version précédente, puis *Save & Run All* | fichiers d'expérience restaurés (sans écrasement) ; reprise sans réentraîner les époques faites |
| Paquet d'une autre version | redéposer le bon paquet | arrêt immédiat, rien n'est installé |
| Garde-fou déclenché | ne rien relancer ; m'envoyer le rapport | arrêt consigné, aucune relance automatique |

Vérifié en local, sur des répertoires `/kaggle/input` et `/kaggle/working` simulés, avec un modèle minuscule :

- jeu de données décompressé ou laissé en zip ;
- 2e exécution sur le même dossier : aucun réentraînement, aucun fichier modifié ;
- restauration depuis la sortie d'une version précédente ;
- refus d'un paquet d'une autre version ;
- absence du test et du jeu externe.

## 5. Ce qui ne change pas

- L'époque est choisie sur la **validation seulement** ; le test et `external_eval_v1` ne sont pas sur Kaggle.
- Le garde-fou de stabilité, la spécification figée (`spec.json`) et les écritures exclusives restent en place.
- Un seul T4 est utilisé, comme sur Colab : c'est la condition du test de stabilité du notebook 05. Un autre GPU
  est refusé, sauf dérogation explicite.
- Les adaptateurs LoRA (poids) ne sont pas transférés : la comparaison utilise leurs prédictions de validation.
  L'inférence croisée LoRA → NF4 est donc signalée « non mesurée ».
- Notebook 10 et évaluation finale : **non concernés, toujours verrouillés**. Tout reste privé.
