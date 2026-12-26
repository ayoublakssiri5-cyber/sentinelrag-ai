"""Module 4 : explicabilité des détecteurs d'injection (fondations).

- ``attributions`` : SHAP **exact** pour le modèle linéaire TF-IDF + régression logistique (espace log-odds),
  occlusion de mots ou de segments pour tout prédicteur (DistilBERT, Qwen LoRA…), interface SHAP générique
  (bibliothèque ``shap``, Colab) ;
- ``faithfulness`` : contrôle de fidélité (suppression des éléments les plus attribués contre suppression
  aléatoire ; suffisance) ;
- ``visualize`` : surlignage HTML autonome.

Une attribution n'est pas une explication causale du modèle : elle dépend de la référence choisie (fond
moyen, suppression), suppose souvent l'indépendance des variables, et doit être vérifiée par un test de
fidélité avant d'être interprétée.
"""
