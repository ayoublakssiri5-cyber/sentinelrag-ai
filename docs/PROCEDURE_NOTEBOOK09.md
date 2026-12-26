# Procédure : notebook 09 (QLoRA NF4 contre LoRA fp16) sur Colab T4

**Fichier à importer :** `dist/colab/09_qlora_nf4_vs_lora.ipynb`. Il est régénéré le 2026-11-30 avec l'étape 0
(vérification des adaptateurs et note de métadonnées) et reste à la version de code **`ad0f56814795`**.

## Compatibilité avec l'archive déjà sur Drive

- Le notebook 08 a tourné avec la version `ad0f56814795`. La preuve : les empreintes `spec.json` des graines 43
  et 44 sur Drive (`617229538438164f`, `aa6d60b50930e3f8`) sont identiques à celles que le code local recalcule.
- Le nouveau notebook 09 attend la même version. **Aucune archive n'est à redéposer**, et le code sur Drive ne
  sera pas modifié. Les changements de ce jour (étape 0, notes, documents) sont dans les cellules du notebook ou
  hors du code versionné.
- ⚠ Dans vos Téléchargements, le fichier `sentinelrag_colab_upload.zip` (428 629 octets, téléchargé à 01:09) est
  l'**ancienne** version `d9e9d618b2ac`. Ne le redéposez pas. Si Drive devait être réinitialisé, prenez
  `dist/colab/sentinelrag_colab_upload.zip`.

## Étapes

1. Ouvrez Colab, faites *Fichier → Importer un notebook* et choisissez `dist/colab/09_qlora_nf4_vs_lora.ipynb`.
   Remplacez l'ancien notebook 09 s'il est dans votre Colab.
2. Faites *Exécution → Modifier le type d'exécution* → **GPU T4** → Enregistrer.
3. Faites *Exécution → Tout exécuter*, puis autorisez Google Drive avec **le même compte** que pour les notebooks
   06 et 08.
4. Contrôlez ces étapes au fil de l'exécution :
   - **configuration** : « Code déjà à jour sur Drive … version ad0f56814795 », puis GPU T4 détecté ;
   - **étape 0** : le tableau des graines 42, 43 et 44 indique les époques retenues 3, 1 et 2, 392 tenseurs,
     17 432 576 paramètres, `finis` et `last_termine` vrais, `ok` vrai. Deux notes de métadonnées sont écrites
     (43 et 44). **Si un adaptateur manque, le notebook s'arrête avant tout calcul GPU** ;
   - **étape 1** : références zero-shot NF4, calculées une fois. Le contrôle de reproductibilité contre les
     `.npy` du pilote doit donner un écart faible ;
   - **étape 2** : entraînement QLoRA graine 42 à lr 2e-5. Il affiche « pas … | NLL val … » tous les 20 pas
     (174 pas au total, durée estimée 15 à 25 min), puis « entraînement effectif : learning_rate 2e-05,
     batch_size 4, grad_accumulation 2 » ;
   - **étapes 3 et 4** : inférence croisée, coût, tableau LoRA (graines 42, 43, 44) contre QLoRA, McNemar,
     archive téléchargée `qlora_nf4_<session>.zip`, puis Drive synchronisé et démonté.
5. Envoyez-moi l'archive `qlora_nf4_<session>.zip`.
6. Faites *Exécution → Déconnecter et supprimer l'environnement d'exécution*.

## Coupure pendant l'exécution

Relancez *Tout exécuter* :

- l'étape 0 écrit un nouveau fichier de vérification et ne réécrit pas les notes ;
- les références NF4 sont relues ;
- QLoRA reprend à l'époque suivante (`spec.json` figé ; une autre spécification serait refusée) ;
- une expérience terminée n'est ni réentraînée ni réévaluée.

## Ce qui est garanti

| Exigence | Mécanisme |
|---|---|
| Sélection par la validation uniquement | époque retenue = max F1 de validation, puis min NLL de validation ; test et jeu externe jamais lus (seules leurs empreintes sont comparées) |
| Garde-fous | NLL de validation > 1,5 × NLL zero-shot NF4, ou σ des scores < 0,02, deux fois de suite → arrêt consigné, **pas de relance automatique**, pas de repli automatique à 1e-5 |
| Non-écrasement | adaptateurs par époque ; évaluation, rapports, notes et vérifications en création exclusive ; `registry.jsonl` en ajout seul |
| Graines 43 et 44 de QLoRA | non lancées (`LANCER_GRAINES_SUPPLEMENTAIRES = False`) |
| Notebook 10 | **ne pas lancer** : verrouillé (protocole au statut brouillon) |

Vérifié localement : le notebook 09 a été exécuté de bout en bout en mode vérification du code (modèle
minuscule, aucun chiffre significatif), après le 08, avec une reprise du 08 sans réentraînement ni écrasement.
