# Ordre d'exécution Colab : phase 2 (modules 2 à 6)

Tous les fichiers sont dans `dist/colab/`. Rien n'a été exécuté sur GPU en local : chaque notebook ci-dessous
a seulement été **vérifié localement** en mode « vérification du code ». Dans ce mode, un Qwen3 minuscule
aléatoire tourne sur CPU (voir `tools/run_experiment_notebooks_simulation.py`).

## 0. Préparation (une fois, environ 5 minutes)

1. Dans **Mon Drive** (compte **ayoublakssiri7**), supprimez l'ancienne `sentinelrag_colab_upload.zip`.
   La nouvelle est la version **`1e6c29a10434`** (2026-12-03, 1,07 Mo ; empreinte affichée par `tools/build_colab_upload.py`).
   Déposez ensuite la nouvelle, `dist/colab/sentinelrag_colab_upload.zip`, et attendez la fin du transfert.
   - Le dossier `MyDrive/SentinelRAG-AI/outputs/` n'est jamais modifié par la mise à jour du code : la
     1re cellule met à jour le code et n'écrase aucun résultat existant.
2. **Facultatif, pour le détecteur DistilBERT dans les notebooks 11 et 12** : déposez
   `dist/sentinelrag_module1_model.zip` (247 Mo) à la racine de Mon Drive.
   - Le notebook l'extrait dans `outputs/module3/detectors/distilbert_s44/` et vérifie les SHA-256.
   - Sans cette archive, la configuration DistilBERT est sautée, et le rapport le signale.
3. Pour chaque notebook : *Fichier → Importer un notebook*, puis *Exécution → Modifier le type d'exécution →
   GPU T4*, puis *Exécution → Tout exécuter*. Autorisez Drive avec le compte du pilote.

## 1. Ordre recommandé

| # | Notebook | Ressource | Durée estimée | Produit | Prérequis |
|---|---|---|---|---|---|
| ✔ | `08_lora_fp16_graines_43_44.ipynb` | T4 | ≈ 25 min | **fait** (2026-11-30, session `20261130T011211Z`) | — |
| ✔ | `09_qlora_nf4_vs_lora.ipynb` | T4 | 25 à 35 min | **fait** (2026-12-03, session `20261203T143554Z`) ; ne pas relancer | — |
| **1** | `12_benchmark_efficience_fp16_nf4.ipynb` | T4 | 15 à 25 min | **vérifie d'abord les adaptateurs LoRA et QLoRA sur Drive (SHA-256)**, puis latence, débit, mémoire et qualité (validation) : fp16, NF4, LoRA, QLoRA, DistilBERT, TF-IDF | archive `1e6c29a10434` sur Drive |
| **2** | `11_rag_securise_llm_banc_adversarial.ipynb` | T4 | 40 à 60 min | système de bout en bout (façade, écran v3, politique de réponse) avec Qwen3-1.7B : utilité sur 14 questions, banc de 108 scénarios avec statuts, 5 à 7 profils | archive `1e6c29a10434` ; adaptateur du pilote sur Drive |
| — | `10_evaluation_finale_VERROUILLEE.ipynb` | T4 | 20 à 40 min | **ne pas lancer** : verrouillé tant que le protocole n'est pas gelé et que vous n'avez pas écrit l'autorisation | gel + autorisation |

**Correctif du 2026-12-03 (version `1e6c29a10434`)** : le modèle TF-IDF du module 1 est exécuté dans un environnement
scikit-learn 1.9.1 isolé (installé automatiquement dans `/content`, ≈ 1 min ; l'environnement du notebook n'est pas
modifié), vérifié par SHA-256 et contre ses prédictions de validation enregistrées. Une exécution du 12 avec une version
antérieure s'arrête à `tfidf_logreg` sans écrire son rapport : **relancer le 12 en entier** avec cette archive.
Détails : `docs/CORRECTIF_SKLEARN_TFIDF.md`.

Reste environ 1 h à 1 h 30 de T4 (12 puis 11). Si le quota gratuit est atteint après le 12, lancez le 11 un autre jour.
Le notebook 12 passe en premier : il est court et confirme sur Drive l'adaptateur QLoRA, dont l'archive du 09 ne
contient pas l'empreinte.

## 2. Coupures et reprise

- **08 et 09** : *Tout exécuter* reprend chaque expérience à l'époque suivante.
  - Une expérience terminée n'est ni réentraînée ni réévaluée.
  - Un dossier ne peut pas être repris avec un protocole différent (`spec.json`).
- **11 et 12** : chaque exécution écrit un nouveau dossier horodaté. Une exécution coupée se relance
  entièrement. Ces notebooks n'entraînent rien.
- Toute session ajoute un rapport, et `registry.jsonl` garde la trace de chaque début, reprise, arrêt et fin.

## 3. Après chaque notebook

Chaque notebook télécharge une archive `.zip` (rapports, journaux et prédictions, **sans** poids), puis
synchronise et démonte Drive. Pour l'analyser en local :

```
python tools/import_colab_archive.py <archive.zip>
```

L'archive est contrôlée (chemins, types de fichiers), puis extraite dans un nouveau dossier
`outputs/imports_colab/<archive>/`. Le résumé des expériences est ensuite affiché.

## 4. Évaluation finale (notebook 10) : verrouillée

1. Après les notebooks 08 et 09 et votre revue, complétez `configs/final_protocol.yaml` :
   - indiquez les époques retenues des graines 43 et 44 et l'adaptateur QLoRA ;
   - passez `status` à `pret_a_geler`, régénérez l'archive et redéposez-la.
2. Notebook 10 avec `GELER_PROTOCOLE = True` : il écrit `final_eval/gel_<id>.json` et **n'évalue rien**.
3. Quand **vous** le décidez, écrivez dans le notebook : `AUTORISATION = "J'AUTORISE L'EVALUATION FINALE <id>"`.
4. Le notebook vérifie ensuite que le protocole et les artefacts n'ont pas changé, puis évalue **une seule fois**.

**Mise à jour du 2026-12-20** : notebook 12 **fait** (2026-12-19, session `20261219T160234Z`) ; notebook 11 **fait**
(2026-12-19, session `20261219T230712Z`, `docs/RESULTATS_NOTEBOOK11_RAG_LLM.md`) ; ne pas les relancer. Reste :
DistilBERT seul au 12 (facultatif) ; notebook 10 verrouillé.

**Mise à jour du 2026-12-20 (mission d'intégration)** : notebook **11 bis** (mesure unique v1 / v2 du système complet)
généré, **verrouillé**, non exécuté ; paquet **distinct** `dist/colab_11bis/af52324e33c0/` (archive
`sentinelrag_colab_upload_11bis.zip`, jeux protégés exclus) ; procédure : `docs/PROCEDURE_NOTEBOOK11BIS.md`. Le paquet
historique `dist/colab/` (`1e6c29a10434`) est conservé tel quel.
