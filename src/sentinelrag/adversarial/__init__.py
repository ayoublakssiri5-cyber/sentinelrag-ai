"""Module 5 : banc d'essai adversarial du RAG (injections directes et indirectes).

- ``attacks`` : corpus d'attaques **synthétiques**, étiquetées, générées depuis des gabarits ; séparation
  conception / évaluation **par famille de gabarits** (une famille n'est jamais dans les deux) ;
- ``bench``   : exécution des cas sur un pipeline RAG, taux de succès des attaques (ASR), faux blocages,
  détection par couche, résultats par famille et par mode de défense ;
- ``system_bench`` : banc **système** (façade complète + politique de réponse v1 / v2, une génération par cas),
  succès du pipeline brut et de la réponse délivrée, couches de protection, journal masqué.

Les taux mesurés avec ``VulnerableSimulator`` valident le code du banc, pas une défense : les chiffres
utiles viennent d'un LLM réel (notebook 11, Colab).
"""
