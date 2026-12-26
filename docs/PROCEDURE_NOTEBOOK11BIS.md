# Procédure Colab T4 — notebook 11 bis (mesure unique de la politique v1 / v2)

> **Ne lancer qu'après votre décision explicite.** Le notebook est verrouillé par défaut : exécuté tel quel, il
> s'arrête à la cellule de verrou sans lire aucun cas ni charger de modèle. La mesure est **unique** : un verrou
> `mesure_unique_<id>.json` est créé sur Drive juste avant la lecture des cas ; une seconde mesure est refusée.

## 0. Ce qu'il faut

- Le compte Google du projet (**ayoublakssiri7**, index `authuser=6` dans Colab au 2026-12-02 ; `authuser=<e-mail>` ne
  fonctionne pas).
- Sur « Mon Drive » : le dossier `SentinelRAG-AI` existant (résultats des notebooks précédents, adaptateurs LoRA et
  QLoRA) ; pour le profil DistilBERT, `sentinelrag_module1_model.zip` à la racine (déjà utilisé au notebook 11).
- Le paquet : `dist/colab_11bis/<version>/` (archive `sentinelrag_colab_upload_11bis.zip`, notebook
  `11bis_evaluation_systeme_politique_v1_v2.ipynb`, `PACKAGE_MANIFEST.json`, `SHA256SUMS.txt`).

## 1. Préparer Drive (5 min)

1. Déposer `sentinelrag_colab_upload_11bis.zip` **à la racine** de « Mon Drive », sans le décompresser. L'ancienne
   archive `sentinelrag_colab_upload.zip` peut rester : son nom est différent.
2. Attendre la fin du transfert (taille identique à `PACKAGE_MANIFEST.json`).

## 2. Ouvrir le notebook

1. `colab.research.google.com/?authuser=6` → *Fichier → Importer un notebook* → `11bis_evaluation_systeme_politique_v1_v2.ipynb`.
2. *Exécution → Modifier le type d'exécution → GPU T4 → Enregistrer*.

## 3. Première exécution : contrôle sans mesure (recommandée)

*Exécution → Tout exécuter*, sans rien modifier. Attendu :
- cellule 1 : GPU détecté ; **fenêtre d'autorisation de Drive → choisir le même compte (ayoublakssiri7) → Autoriser**
  (cause de l'échec « credential propagation was unsuccessful » du 2026-12-02 : mauvais compte choisi) ; code installé ou
  mis à jour en version `<version>` ; dépendances installées ;
- cellule 2 : code importé depuis le projet, version conforme, **Drive accessible en écriture**, jeu figé présent ;
- cellule 3 : affiche la **phrase d'autorisation attendue**, puis s'arrête sur « 🔒 MESURE VERROUILLÉE ». C'est normal.

En cas d'erreur à ce stade : rien n'a été mesuré ; corriger (compte, archive, GPU) et recommencer.

## 4. Mesure unique (30 à 50 min)

1. Dans la cellule de verrou : `MESURE_JEU_FIGE = True` et `AUTORISATION = "<phrase affichée>"` (copier-coller exact).
2. *Exécution → Tout exécuter*. Ne pas modifier d'autre cellule (une faute de frappe est la cause du `SyntaxError` du
   notebook 11).
3. Le notebook vérifie les empreintes, charge Qwen3-1.7B, le TF-IDF isolé (scikit-learn 1.9.1), DistilBERT et LoRA si
   disponibles, vérifie l'empreinte de l'environnement RAG, crée le verrou, mesure 60 cas × profils × v1/v2, calcule
   C1–C6, écrit `rapport.json`, `resume.md`, `journal.jsonl` (masqués), puis télécharge `policy_eval_<session>.zip`.
4. Si la session se coupe **après** la création du verrou : ne pas relancer ; me transmettre l'état (le verrou et le
   journal partiel sont sur Drive) pour décider ensemble.

## 5. Après

Déposer l'archive téléchargée dans « Téléchargements » et me demander l'import (`tools/import_colab_archive.py`) et
l'analyse. La décision v1 / v2 est celle des critères préenregistrés ; aucun réglage sur ce jeu.
