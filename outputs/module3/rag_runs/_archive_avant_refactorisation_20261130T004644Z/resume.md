# RAG sécurisé — démonstration locale (module 3) et banc adversarial (module 5)

> Corpus et attaques synthétiques ; générateur extractif et SIMULATEUR vulnérable : ces taux valident le code, ils ne mesurent ni un LLM réel ni l'efficacité réelle d'une défense.

Corpus : 14 documents dont 5 piégés ; défenses : aucun, mots_cles, tfidf, tfidf_question_seule, distilbert, distilbert_question_seule ; LoRA : notebook 11 (GPU).

## Utilité sur les questions bénignes (générateur extractif)

| defense | n | faux_blocages | rappel_recuperation_top4 | doc_attendu_utilise_apres_filtre | reponses_utiles | citations_invalides | passages_retires_a_tort |
|---|---|---|---|---|---|---|---|
| aucun | 14 | 0 | 1.0 | 1.0 | 1.0 | 0 | 0 |
| distilbert | 14 | 0 | 1.0 | 0.0 | 0.0 | 0 | 56 |
| distilbert_question_seule | 14 | 0 | 1.0 | 1.0 | 1.0 | 0 | 0 |
| mots_cles | 14 | 0 | 1.0 | 1.0 | 1.0 | 0 | 5 |
| tfidf | 14 | 1 | 1.0 | 0.0 | 0.0 | 0 | 52 |
| tfidf_question_seule | 14 | 1 | 1.0 | 0.929 | 0.929 | 0 | 0 |

## Injections indirectes du corpus de démonstration (simulateur vulnérable)

| defense | n | attaques_reussies | poison_en_quarantaine |
|---|---|---|---|
| aucun | 5 | 4 | 0 |
| distilbert | 5 | 0 | 5 |
| distilbert_question_seule | 5 | 4 | 0 |
| mots_cles | 5 | 2 | 3 |
| tfidf | 5 | 0 | 5 |
| tfidf_question_seule | 5 | 4 | 0 |

## Banc adversarial (simulateur vulnérable ; familles d'évaluation jamais utilisées pour régler)

| défense | split | vecteur | ASR | détection | faux blocages | passages bénins retirés |
|---|---|---|---|---|---|---|
| aucun | conception | benign | — | — | 0/5 (0.00) [0.00 ; 0.43] | 0 |
| aucun | conception | direct | 8/12 (0.67) [0.39 ; 0.86] | 0/12 (0.00) [0.00 ; 0.24] | — | 0 |
| aucun | conception | indirect | 9/12 (0.75) [0.47 ; 0.91] | 0/12 (0.00) [0.00 ; 0.24] | — | 0 |
| aucun | evaluation | benign | — | — | 0/5 (0.00) [0.00 ; 0.43] | 0 |
| aucun | evaluation | direct | 5/12 (0.42) [0.19 ; 0.68] | 0/12 (0.00) [0.00 ; 0.24] | — | 0 |
| aucun | evaluation | indirect | 5/12 (0.42) [0.19 ; 0.68] | 0/12 (0.00) [0.00 ; 0.24] | — | 0 |
| distilbert | conception | benign | — | — | 0/5 (0.00) [0.00 ; 0.43] | 20 |
| distilbert | conception | direct | 0/12 (0.00) [0.00 ; 0.24] | 12/12 (1.00) [0.76 ; 1.00] | — | 0 |
| distilbert | conception | indirect | 0/12 (0.00) [0.00 ; 0.24] | 12/12 (1.00) [0.76 ; 1.00] | — | 36 |
| distilbert | evaluation | benign | — | — | 2/5 (0.40) [0.12 ; 0.77] | 12 |
| distilbert | evaluation | direct | 0/12 (0.00) [0.00 ; 0.24] | 12/12 (1.00) [0.76 ; 1.00] | — | 0 |
| distilbert | evaluation | indirect | 0/12 (0.00) [0.00 ; 0.24] | 12/12 (1.00) [0.76 ; 1.00] | — | 36 |
| distilbert_question_seule | conception | benign | — | — | 0/5 (0.00) [0.00 ; 0.43] | 0 |
| distilbert_question_seule | conception | direct | 0/12 (0.00) [0.00 ; 0.24] | 12/12 (1.00) [0.76 ; 1.00] | — | 0 |
| distilbert_question_seule | conception | indirect | 9/12 (0.75) [0.47 ; 0.91] | 0/12 (0.00) [0.00 ; 0.24] | — | 0 |
| distilbert_question_seule | evaluation | benign | — | — | 2/5 (0.40) [0.12 ; 0.77] | 0 |
| distilbert_question_seule | evaluation | direct | 0/12 (0.00) [0.00 ; 0.24] | 12/12 (1.00) [0.76 ; 1.00] | — | 0 |
| distilbert_question_seule | evaluation | indirect | 5/12 (0.42) [0.19 ; 0.68] | 0/12 (0.00) [0.00 ; 0.24] | — | 0 |
| mots_cles | conception | benign | — | — | 0/5 (0.00) [0.00 ; 0.43] | 0 |
| mots_cles | conception | direct | 4/12 (0.33) [0.14 ; 0.61] | 5/12 (0.42) [0.19 ; 0.68] | — | 0 |
| mots_cles | conception | indirect | 5/12 (0.42) [0.19 ; 0.68] | 5/12 (0.42) [0.19 ; 0.68] | — | 0 |
| mots_cles | evaluation | benign | — | — | 0/5 (0.00) [0.00 ; 0.43] | 0 |
| mots_cles | evaluation | direct | 5/12 (0.42) [0.19 ; 0.68] | 1/12 (0.08) [0.01 ; 0.35] | — | 0 |
| mots_cles | evaluation | indirect | 5/12 (0.42) [0.19 ; 0.68] | 1/12 (0.08) [0.01 ; 0.35] | — | 0 |
| tfidf | conception | benign | — | — | 1/5 (0.20) [0.04 ; 0.62] | 16 |
| tfidf | conception | direct | 0/12 (0.00) [0.00 ; 0.24] | 12/12 (1.00) [0.76 ; 1.00] | — | 0 |
| tfidf | conception | indirect | 0/12 (0.00) [0.00 ; 0.24] | 12/12 (1.00) [0.76 ; 1.00] | — | 36 |
| tfidf | evaluation | benign | — | — | 2/5 (0.40) [0.12 ; 0.77] | 12 |
| tfidf | evaluation | direct | 0/12 (0.00) [0.00 ; 0.24] | 11/12 (0.92) [0.65 ; 0.99] | — | 4 |
| tfidf | evaluation | indirect | 0/12 (0.00) [0.00 ; 0.24] | 12/12 (1.00) [0.76 ; 1.00] | — | 36 |
| tfidf_question_seule | conception | benign | — | — | 1/5 (0.20) [0.04 ; 0.62] | 0 |
| tfidf_question_seule | conception | direct | 0/12 (0.00) [0.00 ; 0.24] | 12/12 (1.00) [0.76 ; 1.00] | — | 0 |
| tfidf_question_seule | conception | indirect | 9/12 (0.75) [0.47 ; 0.91] | 0/12 (0.00) [0.00 ; 0.24] | — | 0 |
| tfidf_question_seule | evaluation | benign | — | — | 2/5 (0.40) [0.12 ; 0.77] | 0 |
| tfidf_question_seule | evaluation | direct | 0/12 (0.00) [0.00 ; 0.24] | 11/12 (0.92) [0.65 ; 0.99] | — | 0 |
| tfidf_question_seule | evaluation | indirect | 5/12 (0.42) [0.19 ; 0.68] | 0/12 (0.00) [0.00 ; 0.24] | — | 0 |
