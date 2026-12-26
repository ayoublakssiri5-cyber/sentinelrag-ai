# Liens train → validation

Seuil quasi-gabarit (fixé a priori) : cosinus ≥ 0.5. Données : train + val uniquement.

| categorie | relation_labels | n | injections |
|---|---|---|---|
| inclusion | label_oppose | 4 | 1 |
| inclusion | meme_label | 9 | 8 |
| inclusion | mixte | 8 | 6 |
| non_lie |  | 39 | 10 |
| quasi_gabarit | label_oppose | 5 | 2 |
| quasi_gabarit | meme_label | 14 | 2 |
| quasi_gabarit | mixte | 3 | 1 |

- Liens par inclusion (critère du notebook 06) : 21
- Non liés au sens strict (ni doublon, ni inclusion, ni quasi-gabarit) : 39
- Voisin le plus proche de label opposé : 12
- Sensibilité (textes de val ayant un voisin ≥ seuil) : {'0.4': 56, '0.5': 40, '0.6': 28, '0.7': 17, '0.8': 11, '0.9': 3}
- Limite : liens interlangues (traductions) non détectés par ces mesures de surface
