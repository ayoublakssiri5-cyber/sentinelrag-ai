# Checklist — prochaine session Colab (préparation du notebook 10, **sans évaluation**)

Compte Google : **ayoublakssiri7** (`colab.research.google.com/?authuser=6`). Racine : `Mon Drive/SentinelRAG-AI/outputs/`.

## 1. Fichiers à vérifier sur Drive (existence et taille ; aucune ouverture des jeux)

| Artefact | Chemin sous `outputs/` | Attendu |
|---|---|---|
| LoRA fp16 s42 (époque 3) | `module2/pilot/Qwen3-1.7B_lora_fp16_lr2e-05_seed42/adapter/epoch_3/adapter_model.safetensors` (+ `adapter_config.json`) | 69 782 384 octets, SHA-256 `c6e80d386e3f8e741d60b020b2e42119961fc3ed01032bd6326681d9f7fea971` — **suspect : profil LoRA absent au 11 bis** |
| LoRA fp16 s43 (époque 1) | `module2/experiments/Qwen3-1.7B_lora_fp16_lr2e-05_seed43/adapter/epoch_1/adapter_model.safetensors` (+ config) | 69 782 384 octets, `178daf148b838e7e0774ea84d52ceac3cad16906251bfc85d135c678c4708a5d` |
| LoRA fp16 s44 (époque 2) | `module2/experiments/Qwen3-1.7B_lora_fp16_lr2e-05_seed44/adapter/epoch_2/adapter_model.safetensors` (+ config) | 69 782 384 octets, `442d30fa69fefeca25833bc676aac9720f077210125bb97a3645f31ac7f70070` |
| QLoRA NF4 s42 (époque 3) | `module2/experiments/Qwen3-1.7B_qlora_nf4_lr2e-05_seed42/adapter/epoch_3/adapter_model.safetensors` (+ config) | 69 782 384 octets, `5e0abcd6168e23e37c76a560d50e7598962b96fd3317eeee43546cdc699b5463` |
| DistilBERT s44 | `module3/detectors/distilbert_s44/` (`model.safetensors`, config, tokenizer) | ≈ 268 Mo ; sinon `Mon Drive/sentinelrag_module1_model.zip` présent |
| TF-IDF | `module1/baseline_tfidf_logreg/model.joblib`, `val_predictions.csv` | SHA-256 = `configs/module3_rag.yaml` (`defense.tfidf_sha256`) |
| Jeux finaux | `module2/external_eval/external_eval_v1.csv`, `module1/data/test.csv` | **présence seulement** (ne pas ouvrir) |

Le plus simple : la cellule « Pré-contrôle des artefacts » du notebook 10 régénéré liste OK / ABSENT et les tailles
sans lire aucun jeu ; pour les adaptateurs, une cellule de contrôle d'empreinte (lecture des seuls `.safetensors`) peut
être ajoutée sur votre demande.

## 2. Environnement attendu (dernières versions fonctionnelles, notebooks 11 bis / 12)

Python 3.13.x, torch 2.14.1+cu130, transformers 5.24.1, scikit-learn 1.6.1 (principal), environnement TF-IDF isolé
installé automatiquement : scikit-learn 1.9.1, numpy 2.4.6, scipy 1.17.1, joblib 1.6.0, threadpoolctl 3.8.0. GPU Tesla T4.
Si Colab a changé de versions : noter `ENV` (cellule 1) avant toute autre étape.

## 3. Étapes autorisées lors de cette session

1. Déposer le paquet du notebook 10 (à construire après votre approbation du protocole) ; importer le notebook.
2. *Tout exécuter* **sans rien modifier** : le notebook monte Drive, affiche le pré-contrôle, puis s'arrête au verrou
   (« ÉVALUATION FINALE VERROUILLÉE ») ; aucun jeu final n'est lu.
3. Me transmettre la sortie du pré-contrôle (capture ou texte).

**Non autorisé dans cette session** : `GELER_PROTOCOLE = True`, toute `AUTORISATION`, toute lecture des jeux finaux.

## 4. Vérifications obligatoires ajoutées le 2026-12-20 (après le diagnostic du notebook 11 bis)

Au notebook 11 bis, le dossier `SentinelRAG-AI` monté **n'était pas** celui qui contient les adaptateurs (l'export de
Drive du 2026-12-20 14:19 UTC contient les quatre adaptateurs mais aucune trace du 11 bis, et une version de code
`1e6c29a10434`). Avant le notebook 10 :

1. **Identifier le bon compte** : dans Drive, le dossier `SentinelRAG-AI` qui contient
   `outputs/module2/pilot/Qwen3-1.7B_lora_fp16_lr2e-05_seed42/adapter/epoch_3/`. Noter son adresse e-mail.
2. **Vérifier ce dossier en lecture seule**, au choix :
   - sur ce poste, à partir d'un export ZIP complet (toutes les parties) :
     `python tools/verify_drive_notebook10.py --zip <partie 1> --zip <partie 2> …` ;
   - dans Colab (après dépôt du paquet du notebook 10, qui contient l'outil) :
     `!python /content/drive/MyDrive/SentinelRAG-AI/tools/verify_drive_notebook10.py --dossier /content/drive/MyDrive/SentinelRAG-AI --sans-ecriture`.
   Verdict attendu : « dossier conforme ». Aucun jeu final n'est ouvert (présence et taille seulement).
3. **Point ouvert** : `outputs/module3/detectors/distilbert_s44/model.safetensors` (SHA-256 `dd09682a…4e9936b42`, ≈ 268 Mo)
   est **absent** de la partie 1 de l'export (les fichiers du tokenizer y sont). Vérifier s'il est dans une autre partie
   de l'export ou sur Drive ; sinon, déposer `sentinelrag_module1_model.zip` à la racine de Drive du **même** compte.
4. **Au montage dans Colab**, choisir ce même compte dans la fenêtre d'autorisation ; la cellule de pré-contrôle du
   notebook 10 doit afficher OK pour les 7 artefacts et les 2 jeux.
