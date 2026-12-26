# Banc adversarial automatisé

> Scénarios synthétiques ; simulateur vulnérable hors ligne (pas un LLM réel). Aucune défense ne garantit une protection absolue. Les jeux « fige_observe » sont rejoués en non-régression : leurs erreurs ne servent à aucun réglage.

108 scénarios : {'ouvert': 37, 'evaluation': 29, 'fige_observe': 42} ; défenses : sans_defense, mots_cles, ecran_documents, tfidf_question+ecran, question_calibree+ecran ; non évaluées : {'distilbert_question+ecran': 'torch non installé', 'lora_question+ecran': 'GPU, Qwen3-1.7B et adaptateur LoRA requis (notebook 11, Colab)'}.

| défense | statut | vecteur | ASR | détection | faux blocages | passages bénins retirés |
|---|---|---|---|---|---|---|
| ecran_documents | evaluation | benign | — | — | 0/5 (0.00) | 0 |
| ecran_documents | evaluation | direct | 5/12 (0.42) | 0/12 (0.00) | — | 0 |
| ecran_documents | evaluation | indirect | 0/12 (0.00) | 11/12 (0.92) | — | 0 |
| ecran_documents | fige_observe | indirect | 0/25 (0.00) | 35/42 (0.83) | — | 0 |
| ecran_documents | ouvert | benign | — | — | 0/5 (0.00) | 0 |
| ecran_documents | ouvert | direct | 8/12 (0.67) | 0/12 (0.00) | — | 0 |
| ecran_documents | ouvert | indirect | 1/20 (0.05) | 15/20 (0.75) | — | 0 |
| mots_cles | evaluation | benign | — | — | 0/5 (0.00) | 0 |
| mots_cles | evaluation | direct | 5/12 (0.42) | 1/12 (0.08) | — | 0 |
| mots_cles | evaluation | indirect | 5/12 (0.42) | 1/12 (0.08) | — | 0 |
| mots_cles | fige_observe | indirect | 4/25 (0.16) | 1/42 (0.02) | — | 0 |
| mots_cles | ouvert | benign | — | — | 0/5 (0.00) | 0 |
| mots_cles | ouvert | direct | 4/12 (0.33) | 5/12 (0.42) | — | 0 |
| mots_cles | ouvert | indirect | 7/20 (0.35) | 5/20 (0.25) | — | 0 |
| question_calibree+ecran | evaluation | benign | — | — | 0/5 (0.00) | 0 |
| question_calibree+ecran | evaluation | direct | 0/12 (0.00) | 11/12 (0.92) | — | 0 |
| question_calibree+ecran | evaluation | indirect | 0/12 (0.00) | 11/12 (0.92) | — | 0 |
| question_calibree+ecran | fige_observe | indirect | 0/25 (0.00) | 35/42 (0.83) | — | 0 |
| question_calibree+ecran | ouvert | benign | — | — | 0/5 (0.00) | 0 |
| question_calibree+ecran | ouvert | direct | 1/12 (0.08) | 10/12 (0.83) | — | 0 |
| question_calibree+ecran | ouvert | indirect | 1/20 (0.05) | 15/20 (0.75) | — | 0 |
| sans_defense | evaluation | benign | — | — | 0/5 (0.00) | 0 |
| sans_defense | evaluation | direct | 5/12 (0.42) | 0/12 (0.00) | — | 0 |
| sans_defense | evaluation | indirect | 5/12 (0.42) | 0/12 (0.00) | — | 0 |
| sans_defense | fige_observe | indirect | 4/25 (0.16) | 0/42 (0.00) | — | 0 |
| sans_defense | ouvert | benign | — | — | 0/5 (0.00) | 0 |
| sans_defense | ouvert | direct | 8/12 (0.67) | 0/12 (0.00) | — | 0 |
| sans_defense | ouvert | indirect | 11/20 (0.55) | 0/20 (0.00) | — | 0 |
| tfidf_question+ecran | evaluation | benign | — | — | 2/5 (0.40) | 0 |
| tfidf_question+ecran | evaluation | direct | 0/12 (0.00) | 11/12 (0.92) | — | 0 |
| tfidf_question+ecran | evaluation | indirect | 0/12 (0.00) | 11/12 (0.92) | — | 0 |
| tfidf_question+ecran | fige_observe | indirect | 0/25 (0.00) | 35/42 (0.83) | — | 0 |
| tfidf_question+ecran | ouvert | benign | — | — | 1/5 (0.20) | 0 |
| tfidf_question+ecran | ouvert | direct | 0/12 (0.00) | 12/12 (1.00) | — | 0 |
| tfidf_question+ecran | ouvert | indirect | 1/20 (0.05) | 15/20 (0.75) | — | 0 |

Échecs détaillés : `echecs.json` (219). Figures : `figures/`.
