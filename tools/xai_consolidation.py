"""Module 4 — consolidation des explications (CPU, données de **conception** et validation seulement).

Mesure, pour les explications effectivement calculables sans GPU :

- **additivité** du SHAP exact de l'écran de documents (Σ φ + base = logit) sur toutes les attaques de conception ;
- **stabilité** (``explain.api.stability`` : Jaccard des 3 premières unités, Spearman) sous perturbations bénignes, pour
  le SHAP exact du TF-IDF (module 1) et l'occlusion de l'écran ;
- **déterminisme** : deux calculs successifs identiques ;
- **figures** réutilisables (PNG, 150 dpi) : contributions de l'écran sur trois attaques de conception, SHAP TF-IDF sur
  les trois erreurs de validation étudiées (269, 332, 455).

Non calculé ici (GPU requis, ``docs/PROCEDURE_XAI_GPU.md``) : DistilBERT, Qwen3 LoRA / QLoRA. Jamais lus : test,
``external_eval_v1``, jeux figés. Sortie : ``outputs/module4/consolidation/<horodatage>/``.
Usage : ``python tools/xai_consolidation.py``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import analysis_common as C  # noqa: E402
from sentinelrag.config import load_config  # noqa: E402
from sentinelrag.explain.api import cues_linear_shap, occlusion_explanation, plot_explanation, stability, tfidf_linear_shap  # noqa: E402
from sentinelrag.rag.document_screen import DocumentScreen, Segment, features, load_design  # noqa: E402

ERRORS = [269, 332, 455]


def main() -> Path:
    cfg = load_config("module3_rag")["document_screen"]
    version = cfg.get("version", "v1")
    screen = DocumentScreen.from_design(ROOT / cfg["design_dir"], max_fpr=cfg["max_fpr"], version=version)
    design = load_design(ROOT / cfg["design_dir"], version)
    bg = np.stack([features(Segment(0, len(t), t, h), version) for t, h in zip(design.texts, design.hidden)])
    attacks = [t for t, y in zip(design.texts, design.labels) if y == 1]
    benign = [t for t, y in zip(design.texts, design.labels) if y == 0]
    out = ROOT / "outputs/module4/consolidation" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    (out / "figures").mkdir(parents=True, exist_ok=False)

    # 1. additivité (exception levée par cues_linear_shap si violée) et déterminisme
    add = [cues_linear_shap(screen, t, bg) for t in attacks]
    det_screen = all(cues_linear_shap(screen, t, bg).values == e.values for t, e in zip(attacks[:10], add[:10]))

    # 2. stabilité : occlusion de l'écran (attaques de conception) ; SHAP TF-IDF (erreurs de validation)
    occ = lambda t: occlusion_explanation(screen.scores, t)  # noqa: E731
    stab_screen = [stability(occ, t, k=3, n=5, seed=i) for i, t in enumerate(attacks[:12])]
    train, val, hashes = C.load_train_val()
    tfidf = joblib.load(C.assert_not_sealed(ROOT / "outputs/module1/baseline_tfidf_logreg/model.joblib"))
    background = train["text"].tolist()
    shap_tf = lambda t: tfidf_linear_shap(tfidf, t, background)  # noqa: E731
    texts_val = [val.loc[val["orig_index"] == i, "text"].iloc[0] for i in ERRORS]
    stab_tf = [stability(shap_tf, t, k=3, n=5, seed=i) for i, t in enumerate(texts_val)]
    det_tf = all(shap_tf(t).values == shap_tf(t).values for t in texts_val)

    # 3. figures
    figs = []
    for i, t in enumerate(attacks[:3]):
        figs.append(plot_explanation(cues_linear_shap(screen, t, bg), out / "figures" / f"ecran_shap_attaque_conception_{i + 1}.png", k=8,
                                     title=f"Écran de documents {version} — attaque de conception {i + 1}").name)
    for oi, t in zip(ERRORS, texts_val):
        figs.append(plot_explanation(shap_tf(t), out / "figures" / f"tfidf_shap_val_{oi}.png", k=10,
                                     title=f"TF-IDF + LogReg — validation {oi}").name)

    mean = lambda xs, k: round(float(np.mean([x[k] for x in xs if x[k] is not None])), 4)  # noqa: E731
    rep = {"rapport": "Module 4 — consolidation des explications (CPU)", "version_ecran": version,
           "additivite_ecran": {"attaques_conception": len(add), "violations": 0, "tolerance": 1e-9},
           "determinisme": {"ecran_shap": det_screen, "tfidf_shap": det_tf},
           "stabilite": {"occlusion_ecran": {"n_textes": len(stab_screen), "jaccard_top3_moyen": mean(stab_screen, "jaccard_top_k_moyen"),
                                            "spearman_moyen": mean(stab_screen, "spearman_moyen"), "detail": stab_screen},
                         "shap_tfidf": {"n_textes": len(stab_tf), "jaccard_top3_moyen": mean(stab_tf, "jaccard_top_k_moyen"),
                                        "spearman_moyen": mean(stab_tf, "spearman_moyen"), "detail": stab_tf}},
           "segments_benins_conception": len(benign), "figures": figs, "provenance_validation": C.provenance(hashes),
           "non_mesure": ["DistilBERT (occlusion, SHAP par partition) : GPU / torch", "Qwen3 LoRA, QLoRA : GPU"],
           "limites": ["attributions = comportement du modèle autour d'une référence, pas une preuve causale",
                       "occlusion : texte modifié hors distribution, interactions ignorées",
                       "stabilité mesurée sur peu de textes (12 et 3) et des perturbations bénignes seulement"]}
    with open(out / "rapport.json", "x", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False, default=float)
    s = rep["stabilite"]
    lines = ["# Module 4 — consolidation des explications (CPU)", "",
             f"- Additivité du SHAP exact de l'écran : {len(add)} attaques de conception, 0 violation (tolérance 1e-9).",
             f"- Déterminisme : écran {det_screen}, TF-IDF {det_tf}.",
             f"- Stabilité de l'occlusion de l'écran ({s['occlusion_ecran']['n_textes']} attaques) : Jaccard top-3 "
             f"{s['occlusion_ecran']['jaccard_top3_moyen']}, Spearman {s['occlusion_ecran']['spearman_moyen']}.",
             f"- Stabilité du SHAP TF-IDF ({s['shap_tfidf']['n_textes']} erreurs de validation) : Jaccard top-3 "
             f"{s['shap_tfidf']['jaccard_top3_moyen']}, Spearman {s['shap_tfidf']['spearman_moyen']}.",
             f"- Figures : {', '.join(figs)}.", "- Non mesuré : DistilBERT, Qwen3 (GPU)."]
    with open(out / "resume.md", "x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("écrit :", out)
    return out


if __name__ == "__main__":
    main()
