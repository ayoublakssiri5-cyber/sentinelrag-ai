# Importer le paquet du notebook 10 dans Google Drive — sans écraser ni supprimer

> Paquet construit **sans les adaptateurs LoRA / QLoRA** (option 2, 2026-12-20) : ils doivent déjà être sur le Drive
> monté. Le notebook 10 vérifie leurs quatre empreintes SHA-256 (et DistilBERT, TF-IDF, présence des jeux finaux) et
> reste **verrouillé** si un fichier manque ou diffère. DistilBERT (`model.safetensors`) est inclus et ajouté s'il manque.

1. **Compte** : celui dont `Mon Drive/SentinelRAG-AI/outputs/module2/pilot/Qwen3-1.7B_lora_fp16_lr2e-05_seed42/adapter/epoch_3/`
   existe (vérifié dans l'export du 2026-12-20). Au notebook 11 bis, un autre dossier avait été monté.
2. **Déposer** `sentinelrag_colab_upload_nb10_<version>.zip` (nom exact : `PACKAGE_MANIFEST.json` → `archive`) **à la racine de « Mon Drive »**, tel quel : ne pas le décompresser,
   ne pas le renommer, ne rien supprimer. Son nom est distinct : `sentinelrag_colab_upload.zip` (historique) et
   `sentinelrag_colab_upload_11bis.zip`, `sentinelrag_colab_upload_nb10.zip` (paquet précédent) restent en place.
3. **Attendre la fin du transfert** (taille identique à `PACKAGE_MANIFEST.json` → `archive_octets`).
4. **Colab** : importer `10_evaluation_finale_VERROUILLEE.ipynb`, GPU T4, *Tout exécuter* **sans rien modifier**. La
   cellule 1 monte Drive (choisir **le même compte**), puis met à jour le code de `SentinelRAG-AI` depuis l'archive :
   - fichiers sous `outputs/` **déjà présents** : **jamais écrasés** (adaptateurs, résultats, verrous, journaux) ;
     fichiers absents (ex. `module3/detectors/distilbert_s44/model.safetensors`) : ajoutés ;
   - code (`src/`, `configs/`, `notebooks/`, `tools/`, `docs/`, `data/`) : remplacé par la version du paquet ;
     `configs/final_protocol.yaml` y devient la **v2 approuvée** (`pret_a_geler`, non gelée) ;
   - **rien n'est supprimé**.
5. Le notebook affiche le **pré-contrôle des artefacts** (existence, taille ; aucun jeu final ouvert) puis s'arrête au
   verrou. Me transmettre cette sortie. Ni gel ni autorisation dans cette session.
