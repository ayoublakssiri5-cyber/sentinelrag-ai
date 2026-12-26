"""Module 3 : RAG sécurisé (prototype).

Principe de sécurité : **tout contenu récupéré est une donnée non fiable**. Il n'est jamais placé dans le
prompt système ; il est délimité, neutralisé (balises fermantes échappées) et accompagné d'une consigne
explicite de ne suivre aucune instruction qu'il contiendrait. Le détecteur d'injection (module 2) est une
couche **supplémentaire**, configurable, jamais une protection suffisante à elle seule.

- ``documents`` : corpus (Markdown/texte, en-tête facultatif), empreintes ;
- ``chunking``  : découpage par paragraphes avec chevauchement, positions conservées pour les citations ;
- ``embeddings``: hachage (hors ligne, tests), TF-IDF (hors ligne), transformeur de phrases (Colab) ;
- ``store``     : index vectoriel local (NumPy), sauvegarde atomique et vérifiée ;
- ``prompting`` : séparation instructions fiables / contenus récupérés (délimiteurs, marquage) ;
- ``generation``: générateur extractif (hors ligne), LLM Hugging Face (Colab), simulateur vulnérable (tests) ;
- ``defense``   : passerelle de détection sur la question et sur chaque passage, politique fail-closed ;
- ``pipeline``  : orchestration, citations vérifiées, journalisation JSONL.
- ``citations`` : ancrage lexical des citations, intégrité des passages (empreintes) ;
- ``document_screen`` : écran des documents (injections indirectes), versions v1, v2, v3 ;
- ``system``    : façade de bout en bout (profils de défense, politique de réponse et abstention, événements de
  sécurité sans secret) utilisée par l'application de démonstration et les outils d'évaluation.
"""
