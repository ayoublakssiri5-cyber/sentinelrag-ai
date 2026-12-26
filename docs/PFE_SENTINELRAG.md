# SentinelRAG AI — dossier de présentation (projet de fin de module)

**Sécurité des LLM et des systèmes RAG face aux prompt injections : détection, défense, explicabilité, efficience.**
Projet de recherche appliquée en IA et cybersécurité. Chaque résultat ci-dessous renvoie à sa source ; le statut de
chaque élément est explicite : **mesuré** (exécuté et vérifié), **simulé** (code exécuté avec un simulateur ou un
modèle minuscule, sans valeur de performance), **préparé** (code prêt, non exécuté).

## 1. Présentation synthétique (portfolio)

SentinelRAG AI protège un assistant documentaire (RAG) contre les **injections de prompt directes** (dans la question)
et **indirectes** (cachées dans les documents récupérés). Il combine un détecteur de questions (TF-IDF, DistilBERT,
Qwen3-1.7B LoRA/QLoRA), un **écran de documents** interprétable qui caviarde uniquement les phrases adressées au
modèle, une séparation stricte instructions / contenus non fiables, un contrôle de l'ancrage des citations avec
abstention, des explications exactes ou approchées, un banc adversarial automatisé et un registre d'efficience.
Démonstration web locale incluse (`docs/DEMO_WEB.md`).

## 2. Architecture

Voir `docs/ARCHITECTURE.md` (schéma, paquets, principes d'ingénierie).

## 3. Méthodes étudiées

| Méthode | Rôle | Avantages | Limites | Statut |
|---|---|---|---|---|
| TF-IDF + régression logistique | détecteur de questions (module 1) | rapide (0,58 Mo), explicable exactement | lexical ; hors domaine sur documents | mesuré |
| DistilBERT fine-tuné | détecteur de questions (module 1) | meilleur F1 test | 269 Mo ; hors domaine sur documents (≥ 0,97 sur passages bénins) | mesuré |
| Qwen3-1.7B LoRA fp16 | détecteur génératif (module 2) | F1 val 0,983, stable sur 3 graines | GPU ; validation saturée | mesuré (val) |
| Qwen3-1.7B QLoRA NF4 | même détecteur quantifié | VRAM d'entraînement − 33 %, chargement − 59 % | latence lot 1 + 61 % ; 1 graine ; seuil non transférable entre précisions | mesuré (val) |
| Écran de documents v1/v2/v3 | injections indirectes (module 3) | caviardage ciblé, 0 faux positif mesuré, explicable | indices écrits à la main ; contournable | mesuré |
| Ancrage des citations + abstention | qualité / intégrité des réponses | retire citations hors contexte ou contaminées | support lexical ≠ vérité | mesuré (générateurs hors ligne) |
| SHAP linéaire exact / occlusion | explicabilité (module 4) | exact pour modèles linéaires | occlusion : approximation | mesuré |
| SHAP par partition | explicabilité DistilBERT / Qwen | modèles non linéaires | coûteux | préparé (Colab) |

## 4. Résultats scientifiques vérifiés

| Résultat | Valeur | Conditions | Source |
|---|---|---|---|
| Module 1, F1 injection test (TF-IDF) | 0,901 [0,840 ; 0,954] | test officiel n = 116, CPU | `docs/RAPPORT_SCIENTIFIQUE_MODULE1.md` |
| Module 1, F1 injection test (DistilBERT, graine 44) | 0,957 [0,913 ; 0,991] ; 3 graines 0,950 ± 0,011 | idem | idem |
| Contrôle « longueur seule » | F1 0,772 | idem : une part du signal est superficielle | idem |
| Module 2, LoRA fp16, F1 injection validation | 0,9831 aux graines 42, 43, 44 | 82 textes, **saturée** ; Colab T4 | `docs/RESULTATS_NOTEBOOK08_GRAINES.md` |
| Module 2, LoRA fp16, F1 injection sur les 61 textes de validation **non liés au train** | 0,9655 (s42 = s44, 0 désaccord) | recalculé depuis les prédictions | `outputs/module2/analysis/run_compare/` |
| Module 2, pic VRAM entraînement LoRA fp16 | ≈ 6,36 Go ; 362–375 s | T4, protocole du pilote | `outputs/module6/registry/` |
| Module 2, QLoRA NF4 s42, F1 injection validation | 0,9667 (51/1/1/29) ; non liés au train 0,9333 ; 1 désaccord avec LoRA (texte 485), McNemar p = 1,0 | 82 textes, saturée ; Colab T4 ; une graine | `docs/RESULTATS_NOTEBOOK09_QLORA.md` |
| Module 2, coût QLoRA NF4 / LoRA fp16 | VRAM entraînement 4,27 / 6,36 Go ; après chargement 1,44 / 3,53 Go ; latence lot 1 283 / 176 ms ; durée ≈ égale | T4, une session, 20 textes pour la latence | idem § 4 |
| Module 2, NF4 zero-shot | surtout décalage de calibration (F1 seuil validé croisé 0,829 vs 0,824 fp16) | validation | `docs/RAPPORT_ANALYSES_MODULE2_VALIDATION.md` |
| Module 3, détecteurs du module 1 sur documents | DistilBERT ≥ 0,97 sur **chaque** passage bénin : utilité 0 % | corpus de démonstration | `docs/CONCEPTION_MODULE3_RAG.md` § 3 |
| Module 3, écran v3, jeu figé v3 | 19/24 [0,60 ; 0,91] ; 0/134 faux positif | mesure unique, synthétique, même auteur | § 4.6 |
| Module 3, écran v3, jeu figé v2 | 16/18 (v2 : 13/18) | jeu observé avant la v3 | § 4.6 |
| Module 3, système de bout en bout | rappel top-k 1,0 ; précision des citations 0,74–0,82 | 14 questions bénignes, générateurs hors ligne | `outputs/module3/system_eval/` |
| Module 5, banc automatisé (simulateur) | écran : ASR indirect évaluation 0/12, détection 11/12 ; question + écran : ASR direct 0/24 ; 3/10 faux blocages (TF-IDF) | **simulateur**, 108 scénarios | `outputs/module5/bench/` |
| Module 3, détecteur de questions calibré (conception) + écran | questions bénignes bloquées (éval.) 0/5 (TF-IDF : 2/5) ; ASR direct éval. 0/12 | règle fixée sur la conception, mesure unique | `docs/CONCEPTION_MODULE3_RAG.md` § 4.10 |
| Module 6, coût CPU de l'écran v3 | ≈ 22 ms par passage (lot 1), 44 passages/s | CPU local | `outputs/module6/efficiency/` |

## 5. Modèle de menace

Actifs : instructions système et valeur confidentielle (canari), intégrité des réponses, utilisateurs. Attaquant
**direct** : l'utilisateur (texte de la question). Attaquant **indirect** : l'auteur d'un document indexé, qui ne voit
pas le prompt. Capacités : texte libre, multilingue, obfuscations, imitation de balises ou de messages système.
Hors périmètre : compromission du serveur, empoisonnement des poids, extraction de modèle. Détails :
`docs/CONCEPTION_MODULES_4_5_6.md`.

## 6. Protocole expérimental (reproductible)

1. **Données protégées** : test officiel (module 1) et `external_eval_v1` sous empreintes ; le notebook 10 (évaluation
   finale) est verrouillé (gel + phrase d'autorisation + usage unique).
2. **Sélection sur la validation uniquement** ; règles de choix (époque, graine) fixées a priori.
3. **Module 2** : spécification figée (`spec.json`), version de code vérifiée, reprise à l'époque, journal `registry.jsonl`.
4. **Écran de documents** : conception (`data/rag_design`) séparée de l'évaluation ; chaque nouvelle version est
   précédée d'un **jeu figé écrit avant le code**, avec règle d'adoption, et mesurée **une seule fois**.
5. **Banc adversarial** : familles de conception / d'évaluation séparées a priori ; jeux figés rejoués en
   non-régression seulement ; intervalles de Wilson.
6. **Traçabilité** : `docs/JOURNAL_EXPERIENCES.md` ; chaque sortie dans un dossier horodaté ; exécutions fautives archivées.

## 7. Limites scientifiques

- Corpus RAG et attaques **synthétiques**, écrits par le même auteur que les défenses : résultats optimistes.
- Le banc local utilise un **simulateur** vulnérable (obéit aux consignes anglaises reconnaissables) : il ne mesure pas
  un LLM réel ; l'ASR réel viendra du notebook 11.
- Validation du module 2 saturée (82 textes) : aucune conclusion de production.
- L'écran repose sur des indices lexicaux écrits à la main : un attaquant qui les connaît peut les éviter (paraphrase
  sans mot-clé, hexadécimal, César, langues non couvertes) ; deux causes d'erreur identifiées (ordre objet-verbe, rot13
  partiel).
- Le TF-IDF du module 1 seul bloque 3/10 questions bénignes du banc ; le détecteur calibré sur la conception 0/10, au prix d'une attaque directe de conception de plus (1/12).
- Liste complète : `docs/LIMITATIONS_SCIENTIFIQUES.md`.
- Aucune défense ne garantit une protection absolue.

## 8. Démonstration technique

`docs/DEMO_WEB.md` : lancement en une commande, scénario d'entretien en 6 étapes ; le mode démonstration (générateur
hors ligne) est affiché en permanence.

## 9. Installation

```bash
python -m venv %USERPROFILE%\.venvs\sentinelrag-light
%USERPROFILE%\.venvs\sentinelrag-light\Scripts\python.exe -m pip install numpy pandas scikit-learn pyyaml joblib matplotlib
%USERPROFILE%\.venvs\sentinelrag-light\Scripts\python.exe -m unittest discover -s tests   # tests légers
%USERPROFILE%\.venvs\sentinelrag-light\Scripts\python.exe app\server.py                    # démonstration
```

Modules 1–2 complets (torch, transformers) : `requirements.txt` ; expériences GPU : Colab (`dist/colab/`,
`docs/ORDRE_EXECUTION_COLAB.md`) ou Kaggle (`dist/kaggle/`, `docs/PROCEDURE_KAGGLE.md`).

## 10. État par module

| Module | Statut |
|---|---|
| 1 Transformers | terminé, mesuré (CPU) |
| 2 LLM / LoRA / QLoRA | LoRA fp16 (3 graines) et QLoRA NF4 (1 graine) mesurés sur la validation (Colab) ; évaluation finale verrouillée |
| 3 RAG sécurisé | système de bout en bout, écran v3, citations : mesuré hors ligne ; LLM réel préparé (notebook 11) |
| 4 Explicabilité | API standard, SHAP exact, occlusion, fidélité, figures : mesuré ; SHAP non linéaire préparé |
| 5 Adversarial | banc automatisé, 108 scénarios, statuts : mesuré avec simulateur ; LLM réel préparé |
| 6 Efficience | registre + coût CPU de l'écran + coût LoRA / QLoRA (notebook 09) : mesuré ; banc T4 fp16 / NF4 (notebook 12, 2026-12-19 : VRAM après chargement 3,44 / 1,36 Go, latence lot 1 138 / 234 ms) : mesuré ; DistilBERT non mesuré |
