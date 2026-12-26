# Mémoire PFE — SentinelRAG AI : état et informations manquantes (2026-12-24)

Projet LaTeX : `docs/pfe/memoire/` · compilation `latexmk main.tex` (pdflatex + biber) → `build/main.pdf`.
Style repris du rapport du projet intégrateur CG Commerce (en-tête ENSA Fès, bandeau vert, encadrés, captures encadrées).

## Structure

| Partie | Fichier | État |
|---|---|---|
| Page de garde | `pages/garde.tex` | rédigée ; champs rouges à compléter |
| Remerciements, résumé, abstract, abréviations | `pages/*.tex` | rédigés (noms à compléter) |
| Introduction générale | `chapitres/01_introduction.tex` | rédigée |
| Ch. 1 État de l'art | `chapitres/02_etat_de_l_art.tex` | rédigé (sans chiffre tiré d'articles) |
| Ch. 2 Analyse, menace, conception | `chapitres/03_analyse_conception.tex` | rédigé, 3 schémas TikZ |
| Ch. 3 Méthodologie | `chapitres/04_methodologie.tex` | rédigé |
| Ch. 4 Réalisation | `chapitres/05_realisation.tex` | rédigé, 4 captures de la démo |
| Ch. 5 Résultats | `chapitres/06_resultats.tex` | rédigé, tableaux générés insérés tels quels |
| Ch. 6 Discussion et limites | `chapitres/07_discussion_limites.tex` | rédigé |
| Conclusion et perspectives | `chapitres/08_conclusion.tex` | rédigée (apports personnels à reformuler) |
| Annexes A–E | `annexes/*.tex` | rédigées |

Tableaux : extraits verbatim de `../tableaux.tex` et `../evaluation_finale.tex` par `outils/extraire_tableaux.py`
(`--verifier` contrôle la conformité). Figures : `../figures/`, `captures/` et `../../../outputs/` (lues sur place).

## Informations manquantes (à fournir par l'auteur)

1. Nom de l'encadrant(e) ENSA ; organisme d'accueil (ou « projet académique ») et encadrant(e) de l'organisme.
2. Date de soutenance et composition du jury.
3. Intitulé officiel exact de la filière (actuellement « Ingénierie Informatique, Intelligence Artificielle et Confiance Numérique »).
4. Intitulé officiel du sujet, si différent du titre de la page de garde.
5. Paragraphe « Apports personnels » à reformuler avec vos mots ; remerciements à personnaliser.
6. Bibliographie : vérifier chaque référence sur sa source (champ « à vérifier ») ; ajouter les références exigées par l'encadrant.
7. Règles de l'école sur la déclaration de l'usage d'outils d'IA dans le projet et la rédaction : à vérifier et, le cas échéant, à déclarer.
8. Facultatif : planning du projet (diagramme de Gantt), si l'école l'exige.

## Points de vigilance déjà respectés

- Politique de réponse **v1 par défaut** ; v2 **non adoptée** (décision indéterminée, C2 non vérifiable).
- LoRA vs DistilBERT : ΔF1 +0,010, IC95 [−0,004 ; +0,024] → **aucune différence démontrée** (ni équivalence).
- La démonstration utilise un **générateur extractif / simulateur**, pas un LLM.
- Les tableaux générés gardent le point décimal anglo-saxon (fichiers non modifiés) ; le texte utilise la virgule.
