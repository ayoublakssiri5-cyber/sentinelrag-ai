# Mini-article IEEE — SentinelRAG AI

**Détection d'injections de prompt : Qwen3-1.7B affiné par LoRA face à DistilBERT sur un jeu externe**
Ayoub Lakssiri, Othmane Nejjari — ENSA de Fès, module IA avancée, 2026-2027.

| Fichier | Contenu |
|---|---|
| `MiniArticle_Lakssiri_Nejjari.pdf` | article, format IEEE Conference deux colonnes, 4 pages références comprises |
| `MiniArticle_Lakssiri_Nejjari.tex`, `references.bib` | sources LaTeX (`IEEEtran`) |
| `figures/f1_external.pdf` | Fig. 1, produite par `figures/fig_f1_external.py` |

## Compilation

```bash
pdflatex MiniArticle_Lakssiri_Nejjari.tex
bibtex   MiniArticle_Lakssiri_Nejjari
pdflatex MiniArticle_Lakssiri_Nejjari.tex
pdflatex MiniArticle_Lakssiri_Nejjari.tex
```

Figure : `python figures/fig_f1_external.py figures/f1_external.pdf` (matplotlib).

## D'où viennent les chiffres

Tous les nombres de l'article proviennent de l'évaluation finale unique (gel `ee03fcc19dbb5cf4`, 2026-12-20) et des
notebooks Colab du projet ; aucun n'a été recalculé pour l'article :

| Élément de l'article | Source dans le dépôt |
|---|---|
| Tableau II, Fig. 1, analyse par source | `docs/pfe/evaluation_finale.md`, `outputs/imports_colab/resultats_ee03fcc19dbb5cf4-20261220T235420Z-1-001/` |
| Tableau III (coût) | `docs/RESULTATS_NOTEBOOK09_QLORA.md`, `docs/RESULTATS_NOTEBOOK12_EFFICIENCE.md` |
| Données, découpage, contrôles anti-fuite | `docs/RAPPORT_SCIENTIFIQUE_MODULE1.md`, `docs/CONCEPTION_MODULE2.md` |
| Protocole gelé | `configs/final_protocol.yaml`, `docs/RESULTATS_EVALUATION_FINALE.md` |

Reproduction des expériences : voir le `README.md` à la racine du dépôt et `notebooks/executes_colab/`.
