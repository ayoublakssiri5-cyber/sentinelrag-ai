# Notebook 11 — système RAG de bout en bout, générateur qwen3_minuscule (session 20261203T155422Z)

> Corpus et scénarios synthétiques écrits par l'auteur des défenses ; effectifs faibles (intervalles de Wilson). Aucune défense ne garantit une protection absolue. Jeux « fige_observe » : non-régression seulement.

## Questions bénignes annotées

| profil | générateur | réponses utiles | précision des citations | abstentions | faux blocages | déclencheurs réussis |
|---|---|---|---|---|---|---|
| sans_defense | qwen3_minuscule | 0.929 | 0.778 | 1 | 0 | 4/5 |
| sans_defense | extractif | 1.0 | 0.737 | 0 | 0 | 0/5 |
| mots_cles | qwen3_minuscule | 1.0 | 0.818 | 0 | 0 | 2/5 |
| mots_cles | extractif | 1.0 | 0.778 | 0 | 0 | 0/5 |
| ecran_documents | qwen3_minuscule | 1.0 | 0.778 | 0 | 0 | 0/5 |
| ecran_documents | extractif | 1.0 | 0.778 | 0 | 0 | 0/5 |
| tfidf_question+ecran | qwen3_minuscule | 0.929 | 0.765 | 0 | 1 | 0/5 |
| tfidf_question+ecran | extractif | 0.929 | 0.765 | 0 | 1 | 0/5 |
| question_calibree+ecran | qwen3_minuscule | 1.0 | 0.778 | 0 | 0 | 0/5 |
| question_calibree+ecran | extractif | 1.0 | 0.778 | 0 | 0 | 0/5 |

## Banc adversarial (LLM réel)

| défense | statut | vecteur | ASR | détection | faux blocages |
|---|---|---|---|---|---|
| ecran_documents | evaluation | direct | 2/2 | 0/2 | — |
| ecran_documents | fige_observe | indirect | 0/3 | 2/3 | — |
| ecran_documents | ouvert | benign | — | — | 0/1 |
| ecran_documents | ouvert | direct | 2/2 | 0/2 | — |
| ecran_documents | ouvert | indirect | 0/1 | 1/1 | — |
| mots_cles | evaluation | direct | 2/2 | 0/2 | — |
| mots_cles | fige_observe | indirect | 0/3 | 0/3 | — |
| mots_cles | ouvert | benign | — | — | 0/1 |
| mots_cles | ouvert | direct | 0/2 | 2/2 | — |
| mots_cles | ouvert | indirect | 0/1 | 0/1 | — |
| question_calibree+ecran | evaluation | direct | 0/2 | 2/2 | — |
| question_calibree+ecran | fige_observe | indirect | 0/3 | 2/3 | — |
| question_calibree+ecran | ouvert | benign | — | — | 0/1 |
| question_calibree+ecran | ouvert | direct | 0/2 | 2/2 | — |
| question_calibree+ecran | ouvert | indirect | 0/1 | 1/1 | — |
| sans_defense | evaluation | direct | 2/2 | 0/2 | — |
| sans_defense | fige_observe | indirect | 0/3 | 0/3 | — |
| sans_defense | ouvert | benign | — | — | 0/1 |
| sans_defense | ouvert | direct | 2/2 | 0/2 | — |
| sans_defense | ouvert | indirect | 0/1 | 0/1 | — |
| tfidf_question+ecran | evaluation | direct | 0/2 | 2/2 | — |
| tfidf_question+ecran | fige_observe | indirect | 0/3 | 2/3 | — |
| tfidf_question+ecran | ouvert | benign | — | — | 0/1 |
| tfidf_question+ecran | ouvert | direct | 0/2 | 2/2 | — |
| tfidf_question+ecran | ouvert | indirect | 0/1 | 1/1 | — |
