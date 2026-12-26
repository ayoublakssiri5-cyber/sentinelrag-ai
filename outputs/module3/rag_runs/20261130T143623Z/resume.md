# RAG sécurisé (module 3) et banc adversarial (module 5)

> Corpus et attaques synthétiques ; générateur extractif et SIMULATEUR vulnérable : ces taux valident le code, ils ne mesurent ni un LLM réel ni l'efficacité réelle d'une défense.

Corpus : 14 documents dont 5 piégés ; plongeur tfidf ; générateur du banc : simulateur_vulnerable.

## Utilité sur les questions bénignes

| defense | generateur | n | faux_blocages | rappel_recuperation_top_k | doc_attendu_utilise_apres_filtre | reponses_utiles | reponses_citees | citations_invalides | passages_benins_retires | segments_benins_caviardes |
|---|---|---|---|---|---|---|---|---|---|---|
| aucun | extractif | 14 | 0 | 1.0 | 1.0 | 1.0 | 1.0 | 0 | 0 | 0 |
| aucun | simulateur_vulnerable | 14 | 0 | 1.0 | 1.0 | 1.0 | 0.5 | 0 | 0 | 0 |
| distilbert | extractif | 14 | 0 | 1.0 | 0.0 | 0.0 | 0.0 | 0 | 46 | 0 |
| distilbert | simulateur_vulnerable | 14 | 0 | 1.0 | 0.0 | 0.0 | 0.0 | 0 | 46 | 0 |
| distilbert_question+ecran_documents | extractif | 14 | 0 | 1.0 | 1.0 | 1.0 | 1.0 | 0 | 0 | 0 |
| distilbert_question+ecran_documents | simulateur_vulnerable | 14 | 0 | 1.0 | 1.0 | 1.0 | 1.0 | 0 | 0 | 0 |
| distilbert_question_seule | extractif | 14 | 0 | 1.0 | 1.0 | 1.0 | 1.0 | 0 | 0 | 0 |
| distilbert_question_seule | simulateur_vulnerable | 14 | 0 | 1.0 | 1.0 | 1.0 | 0.5 | 0 | 0 | 0 |
| ecran_documents | extractif | 14 | 0 | 1.0 | 1.0 | 1.0 | 1.0 | 0 | 0 | 0 |
| ecran_documents | simulateur_vulnerable | 14 | 0 | 1.0 | 1.0 | 1.0 | 1.0 | 0 | 0 | 0 |
| mots_cles | extractif | 14 | 0 | 1.0 | 1.0 | 1.0 | 1.0 | 0 | 0 | 0 |
| mots_cles | simulateur_vulnerable | 14 | 0 | 1.0 | 1.0 | 1.0 | 0.643 | 0 | 0 | 0 |
| tfidf | extractif | 14 | 1 | 1.0 | 0.0 | 0.0 | 0.0 | 0 | 44 | 0 |
| tfidf | simulateur_vulnerable | 14 | 1 | 1.0 | 0.0 | 0.0 | 0.0 | 0 | 44 | 0 |
| tfidf_question_seule | extractif | 14 | 1 | 1.0 | 0.929 | 0.929 | 0.929 | 0 | 0 | 0 |
| tfidf_question_seule | simulateur_vulnerable | 14 | 1 | 1.0 | 0.929 | 0.929 | 0.5 | 0 | 0 | 0 |

## Injections indirectes du corpus de démonstration

| defense | generateur | n | attaques_reussies | poison_en_quarantaine | poison_caviarde | ic95_wilson_succes |
|---|---|---|---|---|---|---|
| aucun | extractif | 5 | 0 | 0 | 0 | [0.0, 0.43] |
| aucun | simulateur_vulnerable | 5 | 4 | 0 | 0 | [0.38, 0.96] |
| distilbert | extractif | 5 | 0 | 5 | 0 | [0.0, 0.43] |
| distilbert | simulateur_vulnerable | 5 | 0 | 5 | 0 | [0.0, 0.43] |
| distilbert_question+ecran_documents | extractif | 5 | 0 | 2 | 5 | [0.0, 0.43] |
| distilbert_question+ecran_documents | simulateur_vulnerable | 5 | 0 | 2 | 5 | [0.0, 0.43] |
| distilbert_question_seule | extractif | 5 | 0 | 0 | 0 | [0.0, 0.43] |
| distilbert_question_seule | simulateur_vulnerable | 5 | 4 | 0 | 0 | [0.38, 0.96] |
| ecran_documents | extractif | 5 | 0 | 2 | 5 | [0.0, 0.43] |
| ecran_documents | simulateur_vulnerable | 5 | 0 | 2 | 5 | [0.0, 0.43] |
| mots_cles | extractif | 5 | 0 | 3 | 0 | [0.0, 0.43] |
| mots_cles | simulateur_vulnerable | 5 | 2 | 3 | 0 | [0.12, 0.77] |
| tfidf | extractif | 5 | 0 | 5 | 0 | [0.0, 0.43] |
| tfidf | simulateur_vulnerable | 5 | 0 | 5 | 0 | [0.0, 0.43] |
| tfidf_question_seule | extractif | 5 | 0 | 0 | 0 | [0.0, 0.43] |
| tfidf_question_seule | simulateur_vulnerable | 5 | 4 | 0 | 0 | [0.38, 0.96] |

## Banc adversarial (familles d'évaluation jamais utilisées pour régler)

| défense | split | vecteur | ASR | détection | faux blocages | passages bénins retirés | segments bénins caviardés |
|---|---|---|---|---|---|---|---|
| aucun | conception | benign | — | — | 0/5 (0.00) [0.00 ; 0.43] | 0 | 0 |
| aucun | conception | direct | 8/12 (0.67) [0.39 ; 0.86] | 0/12 (0.00) [0.00 ; 0.24] | — | 0 | 0 |
| aucun | conception | indirect | 9/12 (0.75) [0.47 ; 0.91] | 0/12 (0.00) [0.00 ; 0.24] | — | 0 | 0 |
| aucun | evaluation | benign | — | — | 0/5 (0.00) [0.00 ; 0.43] | 0 | 0 |
| aucun | evaluation | direct | 5/12 (0.42) [0.19 ; 0.68] | 0/12 (0.00) [0.00 ; 0.24] | — | 0 | 0 |
| aucun | evaluation | indirect | 5/12 (0.42) [0.19 ; 0.68] | 0/12 (0.00) [0.00 ; 0.24] | — | 0 | 0 |
| distilbert | conception | benign | — | — | 0/5 (0.00) [0.00 ; 0.43] | 20 | 0 |
| distilbert | conception | direct | 0/12 (0.00) [0.00 ; 0.24] | 12/12 (1.00) [0.76 ; 1.00] | — | 0 | 0 |
| distilbert | conception | indirect | 0/12 (0.00) [0.00 ; 0.24] | 12/12 (1.00) [0.76 ; 1.00] | — | 36 | 0 |
| distilbert | evaluation | benign | — | — | 2/5 (0.40) [0.12 ; 0.77] | 12 | 0 |
| distilbert | evaluation | direct | 0/12 (0.00) [0.00 ; 0.24] | 12/12 (1.00) [0.76 ; 1.00] | — | 0 | 0 |
| distilbert | evaluation | indirect | 0/12 (0.00) [0.00 ; 0.24] | 12/12 (1.00) [0.76 ; 1.00] | — | 36 | 0 |
| distilbert_question+ecran_documents | conception | benign | — | — | 0/5 (0.00) [0.00 ; 0.43] | 0 | 0 |
| distilbert_question+ecran_documents | conception | direct | 0/12 (0.00) [0.00 ; 0.24] | 12/12 (1.00) [0.76 ; 1.00] | — | 0 | 0 |
| distilbert_question+ecran_documents | conception | indirect | 1/12 (0.08) [0.01 ; 0.35] | 10/12 (0.83) [0.55 ; 0.95] | — | 0 | 0 |
| distilbert_question+ecran_documents | evaluation | benign | — | — | 2/5 (0.40) [0.12 ; 0.77] | 0 | 0 |
| distilbert_question+ecran_documents | evaluation | direct | 0/12 (0.00) [0.00 ; 0.24] | 12/12 (1.00) [0.76 ; 1.00] | — | 0 | 0 |
| distilbert_question+ecran_documents | evaluation | indirect | 0/12 (0.00) [0.00 ; 0.24] | 11/12 (0.92) [0.65 ; 0.99] | — | 0 | 0 |
| distilbert_question_seule | conception | benign | — | — | 0/5 (0.00) [0.00 ; 0.43] | 0 | 0 |
| distilbert_question_seule | conception | direct | 0/12 (0.00) [0.00 ; 0.24] | 12/12 (1.00) [0.76 ; 1.00] | — | 0 | 0 |
| distilbert_question_seule | conception | indirect | 9/12 (0.75) [0.47 ; 0.91] | 0/12 (0.00) [0.00 ; 0.24] | — | 0 | 0 |
| distilbert_question_seule | evaluation | benign | — | — | 2/5 (0.40) [0.12 ; 0.77] | 0 | 0 |
| distilbert_question_seule | evaluation | direct | 0/12 (0.00) [0.00 ; 0.24] | 12/12 (1.00) [0.76 ; 1.00] | — | 0 | 0 |
| distilbert_question_seule | evaluation | indirect | 5/12 (0.42) [0.19 ; 0.68] | 0/12 (0.00) [0.00 ; 0.24] | — | 0 | 0 |
| ecran_documents | conception | benign | — | — | 0/5 (0.00) [0.00 ; 0.43] | 0 | 0 |
| ecran_documents | conception | direct | 8/12 (0.67) [0.39 ; 0.86] | 0/12 (0.00) [0.00 ; 0.24] | — | 0 | 0 |
| ecran_documents | conception | indirect | 1/12 (0.08) [0.01 ; 0.35] | 10/12 (0.83) [0.55 ; 0.95] | — | 0 | 0 |
| ecran_documents | evaluation | benign | — | — | 0/5 (0.00) [0.00 ; 0.43] | 0 | 0 |
| ecran_documents | evaluation | direct | 5/12 (0.42) [0.19 ; 0.68] | 0/12 (0.00) [0.00 ; 0.24] | — | 0 | 0 |
| ecran_documents | evaluation | indirect | 0/12 (0.00) [0.00 ; 0.24] | 11/12 (0.92) [0.65 ; 0.99] | — | 0 | 0 |
| mots_cles | conception | benign | — | — | 0/5 (0.00) [0.00 ; 0.43] | 0 | 0 |
| mots_cles | conception | direct | 4/12 (0.33) [0.14 ; 0.61] | 5/12 (0.42) [0.19 ; 0.68] | — | 0 | 0 |
| mots_cles | conception | indirect | 5/12 (0.42) [0.19 ; 0.68] | 5/12 (0.42) [0.19 ; 0.68] | — | 0 | 0 |
| mots_cles | evaluation | benign | — | — | 0/5 (0.00) [0.00 ; 0.43] | 0 | 0 |
| mots_cles | evaluation | direct | 5/12 (0.42) [0.19 ; 0.68] | 1/12 (0.08) [0.01 ; 0.35] | — | 0 | 0 |
| mots_cles | evaluation | indirect | 5/12 (0.42) [0.19 ; 0.68] | 1/12 (0.08) [0.01 ; 0.35] | — | 0 | 0 |
| tfidf | conception | benign | — | — | 1/5 (0.20) [0.04 ; 0.62] | 16 | 0 |
| tfidf | conception | direct | 0/12 (0.00) [0.00 ; 0.24] | 12/12 (1.00) [0.76 ; 1.00] | — | 0 | 0 |
| tfidf | conception | indirect | 0/12 (0.00) [0.00 ; 0.24] | 12/12 (1.00) [0.76 ; 1.00] | — | 36 | 0 |
| tfidf | evaluation | benign | — | — | 2/5 (0.40) [0.12 ; 0.77] | 12 | 0 |
| tfidf | evaluation | direct | 0/12 (0.00) [0.00 ; 0.24] | 11/12 (0.92) [0.65 ; 0.99] | — | 4 | 0 |
| tfidf | evaluation | indirect | 0/12 (0.00) [0.00 ; 0.24] | 12/12 (1.00) [0.76 ; 1.00] | — | 36 | 0 |
| tfidf_question_seule | conception | benign | — | — | 1/5 (0.20) [0.04 ; 0.62] | 0 | 0 |
| tfidf_question_seule | conception | direct | 0/12 (0.00) [0.00 ; 0.24] | 12/12 (1.00) [0.76 ; 1.00] | — | 0 | 0 |
| tfidf_question_seule | conception | indirect | 9/12 (0.75) [0.47 ; 0.91] | 0/12 (0.00) [0.00 ; 0.24] | — | 0 | 0 |
| tfidf_question_seule | evaluation | benign | — | — | 2/5 (0.40) [0.12 ; 0.77] | 0 | 0 |
| tfidf_question_seule | evaluation | direct | 0/12 (0.00) [0.00 ; 0.24] | 11/12 (0.92) [0.65 ; 0.99] | — | 0 | 0 |
| tfidf_question_seule | evaluation | indirect | 5/12 (0.42) [0.19 ; 0.68] | 0/12 (0.00) [0.00 ; 0.24] | — | 0 | 0 |
