# Vérifier l'environnement du module 2 sur Google Colab gratuit, pas à pas

Cette procédure exécute **uniquement le notebook 05 de vérification**. Elle n'entraîne aucun modèle
(hormis quelques pas isolés de contrôle) et ne modifie pas les résultats du module 1.

**Ce qu'il vous faut :**

- un compte Google ;
- environ 100 Mo libres sur Google Drive : chaque exécution y laisse environ 80 Mo d'adaptateurs de test ;
- deux fichiers, dans le dossier `dist\` du projet sur votre PC :

| Fichier | Rôle |
|---|---|
| `sentinelrag_colab_upload.zip` | le projet (code, configs, données) à déposer sur Drive |
| `05_llm_colab_env_check.ipynb` | le notebook à ouvrir dans Colab |

---

## Étape 1 — Déposer l'archive sur Google Drive

1. Ouvrez <https://drive.google.com> et connectez-vous.
2. Cliquez sur **Mon Drive** dans la colonne de gauche.
3. Faites glisser `sentinelrag_colab_upload.zip` dans la fenêtre, ou cliquez sur **+ Nouveau →
   Importer un fichier**.
4. Attendez la fin du transfert. Le fichier doit apparaître **directement dans « Mon Drive »**, pas dans
   un sous-dossier, et **ne le décompressez pas** : le notebook s'en charge.

> **Déjà fait un essai ?** Gardez le dossier `SentinelRAG-AI` : il contient vos résultats précédents.
> Supprimez seulement l'**ancienne** archive `sentinelrag_colab_upload.zip` (clic droit → *Placer dans la
> corbeille*), puis déposez la nouvelle. Ne gardez jamais deux archives du même nom : Google Drive
> l'accepte, mais le notebook ne saurait pas laquelle lire. Le notebook détecte que le code du dossier
> est ancien et le met à jour depuis la nouvelle archive, **sans modifier aucun fichier de `outputs/`**.

## Étape 2 — Ouvrir Google Colab et importer le notebook

1. Ouvrez <https://colab.research.google.com>, avec le même compte Google.
2. Dans la fenêtre qui s'ouvre, choisissez l'onglet **Importer** (ou, depuis un notebook ouvert :
   **Fichier → Importer un notebook**).
3. Sélectionnez `05_llm_colab_env_check.ipynb` sur votre PC.

## Étape 3 — Choisir le GPU

1. Menu **Exécution → Modifier le type d'exécution**.
2. **Accélérateur matériel : GPU T4**. C'est le GPU proposé gratuitement ; s'il n'apparaît pas, le quota
   gratuit est momentanément épuisé et il faut réessayer plus tard.
3. Cliquez sur **Enregistrer**.

## Étape 4 — Lancer la vérification

1. Menu **Exécution → Tout exécuter**.
2. Colab peut afficher « Ce notebook n'a pas été créé par Google » : cliquez sur **Exécuter quand même**.
3. La 1re cellule demande l'accès à Google Drive. Cliquez sur **Se connecter à Google Drive**, choisissez
   votre compte et **autorisez** l'accès.
4. Laissez tourner sans fermer l'onglet. La 1re cellule :
   - installe le code dans `Mon Drive/SentinelRAG-AI`, ou le met à jour s'il est ancien (message
     « Code installé » ou « Code mis à jour »), sans toucher aux résultats ;
   - désinstalle `torchao` s'il est trop ancien (Colab préinstalle torchao 0.10.0, incompatible avec le
     peft de Colab). Ce paquet n'est pas utilisé ; le message `torchao : 0.10.0 -> désinstaller` est
     normal ;
   - installe les dépendances du module 2 (`peft`, `bitsandbytes`, `accelerate`, `psutil`), sans imposer
     de version.
5. Le notebook télécharge ensuite environ 5,5 Go de poids (Qwen3-0.6B et Qwen3-1.7B) depuis Hugging Face.
   Aucun compte ni token Hugging Face n'est nécessaire.
6. Les lignes `[ok]`, `[échec]` et `[ignoré]` indiquent l'état de chaque contrôle. Un `[échec]` n'arrête
   pas le notebook : il est enregistré dans le rapport.
7. Un message « ⚠ la NLL des exemples d'entraînement a plus que doublé » est **attendu** avec le learning
   rate actuel du smoke test (2·10⁻⁴). Il est rapporté, ce n'est pas un échec.
8. Le § 10 charge Qwen3-1.7B trois fois (fp32 de référence, fp16, NF4), puis exécute le test de
   stabilité (8 séries de 20 pas). C'est la partie la plus longue ; sa durée sur T4 n'a pas encore été
   mesurée.

## Étape 5 — Récupérer les résultats

À la fin, la dernière cellule télécharge automatiquement `env_check_<date>.zip` dans votre navigateur. Si
le navigateur bloque le téléchargement, autorisez-le, ou récupérez le fichier sur Drive :

```
Mon Drive/SentinelRAG-AI/outputs/module2/env_check/colab/env_check_<date>.zip
Mon Drive/SentinelRAG-AI/outputs/module2/env_check/colab/<date>/rapport_verification.json
Mon Drive/SentinelRAG-AI/outputs/module2/env_check/colab/<date>/quant_diag_qwen3_0.6B.csv
Mon Drive/SentinelRAG-AI/outputs/module2/env_check/colab/<date>/quant_diag_qwen3_1.7B.csv
```

**Envoyez `rapport_verification.json`**, ou l'archive `.zip`. Le rapport contient :

- le verdict ;
- les contrôles réussis, en échec et ignorés ;
- les avertissements ;
- les versions des bibliothèques ;
- le GPU, la VRAM, la RAM et le disque ;
- les pics de VRAM ;
- la sonde de stabilité du learning rate.

## Le notebook tourne sans rien afficher

Chaque étape lente de la 1re cellule affiche désormais une ligne horodatée (`[   12 s] 2/5 …`), et chaque
contrôle affiche `[en cours] <nom>` à son démarrage. Regardez **où** le notebook s'est arrêté :

| Ce que vous voyez | Cause | Que faire |
|---|---|---|
| Rien dans aucune cellule, et en haut à droite « Connexion… » ou « Allocation… » | Colab n'a pas encore attribué de machine GPU | Patientez une minute. Si un message « Impossible de se connecter à un GPU » apparaît, le quota gratuit est épuisé : réessayez plus tard. |
| Rien dans aucune cellule, et une boîte « Ce notebook n'a pas été créé par Google » | Colab attend votre accord avant d'exécuter quoi que ce soit | Cliquez sur **Exécuter quand même**. La boîte peut être cachée sous une autre fenêtre. |
| La dernière ligne est `2/5 Montage de Google Drive …` | La cellule attend votre autorisation d'accès à Drive : sans réponse, elle attend indéfiniment | Cherchez la boîte « Autoriser ce notebook à accéder à vos fichiers Google Drive ? » ou une fenêtre pop-up de Google, peut-être bloquée par le navigateur (icône dans la barre d'adresse). Choisissez **le compte qui contient l'archive**, puis **Autoriser**. |
| `Montage de Google Drive impossible …` | Le plus souvent, un autre compte Google a été choisi dans la fenêtre d'autorisation | *Exécution → Déconnecter et supprimer l'environnement d'exécution*, puis *Tout exécuter* et choisissez le même compte. |
| La dernière ligne est `4/5 Installation des dépendances …` | pip télécharge (bitsandbytes ≈ 60 Mo) ; ses lignes s'affichent au fil de l'eau | Patientez quelques minutes. En cas d'échec, les 15 dernières lignes de pip s'affichent. |
| `[en cours] 8_…`, `9_…` ou `10_…` | Téléchargement (barres de progression) ou chargement d'un modèle | Normal : c'est la partie longue. |


| Symptôme | Que faire |
|---|---|
| `AssertionError: Projet introuvable` | L'archive n'est pas à la racine de « Mon Drive », ou son nom a changé (par exemple `sentinelrag_colab_upload (1).zip`). Renommez-la exactement `sentinelrag_colab_upload.zip`, puis *Exécution → Tout exécuter*. |
| Le rapport indique `cuda_available: false` | Le GPU n'était pas sélectionné : refaites l'étape 3, puis *Exécution → Redémarrer la session et tout exécuter*. |
| Déconnexion en cours de route | Relancez *Tout exécuter* : une nouvelle exécution crée un nouveau dossier daté, sans rien écraser. |
| `L'archive … est la version …, ce notebook attend la version …` | L'archive sur Drive est ancienne : supprimez-la, déposez celle de `dist\`, puis relancez. |
| `torchao vient d'être désinstallé mais reste chargé` | Menu *Exécution → Redémarrer la session*, puis *Exécution → Tout exécuter*. Ce message n'apparaît que si la session avait déjà chargé torchao. |
| `CUDA out of memory` dans un contrôle | Il est noté `[échec]` dans le rapport. Envoyez le rapport tel quel, c'est une information utile. |

**À ne pas faire :** ne lancez pas les notebooks 01 à 04 dans Colab, car ils réécriraient les splits et
réentraîneraient les modèles du module 1.

---

## Variante sans import de notebook (commandes manuelles)

À utiliser **uniquement s'il n'existe pas encore de dossier `SentinelRAG-AI`** sur votre Drive. Sinon,
le notebook ouvert depuis ce dossier serait l'ancien : importez plutôt `dist_llm_colab_env_check.ipynb`
(étape 2), qui met lui-même le code à jour.

Si vous préférez ouvrir le notebook depuis Drive, faites d'abord l'étape 1. Ouvrez ensuite un notebook
Colab vierge et exécutez cette cellule en entier :

```python
from google.colab import drive
drive.mount("/content/drive")
import zipfile, pathlib
racine = pathlib.Path("/content/drive/MyDrive")
projet = racine / "SentinelRAG-AI"
if projet.exists():
    print("Dossier déjà présent, rien n'est modifié :", projet)
else:
    with zipfile.ZipFile(racine / "sentinelrag_colab_upload.zip") as z:
        z.extractall(racine)
    print("Projet décompressé dans", projet)
```

Ouvrez ensuite `Mon Drive/SentinelRAG-AI/notebooks/05_llm_colab_env_check.ipynb` (clic droit → *Ouvrir
avec → Google Colaboratory*) et reprenez à l'étape 3.
