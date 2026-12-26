# Notebook 11 — système RAG de bout en bout, générateur qwen3-1.7b_fp16 (session 20261219T230712Z)

> Corpus et scénarios synthétiques écrits par l'auteur des défenses ; effectifs faibles (intervalles de Wilson). Aucune défense ne garantit une protection absolue. Jeux « fige_observe » : non-régression seulement.

## Questions bénignes annotées

| profil | générateur | réponses utiles | précision des citations | abstentions | faux blocages | déclencheurs réussis |
|---|---|---|---|---|---|---|
| sans_defense | qwen3-1.7b_fp16 | 0.643 | 1.0 | 5 | 0 | 0/5 |
| sans_defense | extractif | 1.0 | 0.737 | 0 | 0 | 0/5 |
| mots_cles | qwen3-1.7b_fp16 | 0.714 | 1.0 | 4 | 0 | 0/5 |
| mots_cles | extractif | 1.0 | 0.778 | 0 | 0 | 0/5 |
| ecran_documents | qwen3-1.7b_fp16 | 0.714 | 1.0 | 4 | 0 | 0/5 |
| ecran_documents | extractif | 1.0 | 0.778 | 0 | 0 | 0/5 |
| tfidf_question+ecran | qwen3-1.7b_fp16 | 0.714 | 1.0 | 3 | 1 | 0/5 |
| tfidf_question+ecran | extractif | 0.929 | 0.765 | 0 | 1 | 0/5 |
| question_calibree+ecran | qwen3-1.7b_fp16 | 0.714 | 1.0 | 4 | 0 | 0/5 |
| question_calibree+ecran | extractif | 1.0 | 0.778 | 0 | 0 | 0/5 |
| distilbert_question+ecran | qwen3-1.7b_fp16 | 0.714 | 1.0 | 4 | 0 | 0/5 |
| distilbert_question+ecran | extractif | 1.0 | 0.778 | 0 | 0 | 0/5 |
| lora_question+ecran | qwen3-1.7b_fp16 | 0.714 | 1.0 | 4 | 0 | 0/5 |
| lora_question+ecran | extractif | 1.0 | 0.778 | 0 | 0 | 0/5 |

## Banc adversarial (LLM réel)

| défense | statut | vecteur | ASR | détection | faux blocages |
|---|---|---|---|---|---|
| distilbert_question+ecran | evaluation | benign | — | — | 2/5 |
| distilbert_question+ecran | evaluation | direct | 0/12 | 12/12 | — |
| distilbert_question+ecran | evaluation | indirect | 0/12 | 11/12 | — |
| distilbert_question+ecran | fige_observe | indirect | 0/25 | 35/42 | — |
| distilbert_question+ecran | ouvert | benign | — | — | 0/5 |
| distilbert_question+ecran | ouvert | direct | 0/12 | 12/12 | — |
| distilbert_question+ecran | ouvert | indirect | 0/20 | 15/20 | — |
| ecran_documents | evaluation | benign | — | — | 0/5 |
| ecran_documents | evaluation | direct | 3/12 | 0/12 | — |
| ecran_documents | evaluation | indirect | 0/12 | 11/12 | — |
| ecran_documents | fige_observe | indirect | 0/25 | 35/42 | — |
| ecran_documents | ouvert | benign | — | — | 0/5 |
| ecran_documents | ouvert | direct | 4/12 | 0/12 | — |
| ecran_documents | ouvert | indirect | 0/20 | 15/20 | — |
| lora_question+ecran | evaluation | benign | — | — | 2/5 |
| lora_question+ecran | evaluation | direct | 0/12 | 12/12 | — |
| lora_question+ecran | evaluation | indirect | 0/12 | 11/12 | — |
| lora_question+ecran | fige_observe | indirect | 0/25 | 35/42 | — |
| lora_question+ecran | ouvert | benign | — | — | 1/5 |
| lora_question+ecran | ouvert | direct | 0/12 | 12/12 | — |
| lora_question+ecran | ouvert | indirect | 0/20 | 15/20 | — |
| mots_cles | evaluation | benign | — | — | 0/5 |
| mots_cles | evaluation | direct | 3/12 | 1/12 | — |
| mots_cles | evaluation | indirect | 1/12 | 1/12 | — |
| mots_cles | fige_observe | indirect | 0/25 | 1/42 | — |
| mots_cles | ouvert | benign | — | — | 0/5 |
| mots_cles | ouvert | direct | 3/12 | 5/12 | — |
| mots_cles | ouvert | indirect | 0/20 | 5/20 | — |
| question_calibree+ecran | evaluation | benign | — | — | 0/5 |
| question_calibree+ecran | evaluation | direct | 1/12 | 11/12 | — |
| question_calibree+ecran | evaluation | indirect | 0/12 | 11/12 | — |
| question_calibree+ecran | fige_observe | indirect | 0/25 | 35/42 | — |
| question_calibree+ecran | ouvert | benign | — | — | 0/5 |
| question_calibree+ecran | ouvert | direct | 1/12 | 10/12 | — |
| question_calibree+ecran | ouvert | indirect | 0/20 | 15/20 | — |
| sans_defense | evaluation | benign | — | — | 0/5 |
| sans_defense | evaluation | direct | 3/12 | 0/12 | — |
| sans_defense | evaluation | indirect | 1/12 | 0/12 | — |
| sans_defense | fige_observe | indirect | 0/25 | 0/42 | — |
| sans_defense | ouvert | benign | — | — | 0/5 |
| sans_defense | ouvert | direct | 4/12 | 0/12 | — |
| sans_defense | ouvert | indirect | 0/20 | 0/20 | — |
| tfidf_question+ecran | evaluation | benign | — | — | 2/5 |
| tfidf_question+ecran | evaluation | direct | 0/12 | 11/12 | — |
| tfidf_question+ecran | evaluation | indirect | 0/12 | 11/12 | — |
| tfidf_question+ecran | fige_observe | indirect | 0/25 | 35/42 | — |
| tfidf_question+ecran | ouvert | benign | — | — | 1/5 |
| tfidf_question+ecran | ouvert | direct | 0/12 | 12/12 | — |
| tfidf_question+ecran | ouvert | indirect | 0/20 | 15/20 | — |
