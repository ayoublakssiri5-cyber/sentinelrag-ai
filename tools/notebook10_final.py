"""Cellules du notebook 10 : évaluation finale du module 2, **verrouillée** par défaut.

Exécuté tel quel, le notebook s'arrête à la cellule de verrou (« ÉVALUATION FINALE VERROUILLÉE ») : aucun
jeu final n'est lu.

Correctif du 2026-12-20 (compatibilité, protocole inchangé) : le TF-IDF du module 1 (picklé en scikit-learn 1.9.1,
inutilisable sous le 1.6.1 de Colab) est chargé par ``evaluation.isolated_sklearn.load_verified_tfidf`` (sous-processus
aux versions d'entraînement, SHA-256, 82 scores de validation reproduits) ; s'il est bloqué, l'évaluation s'arrête
**avant** d'écrire un résultat. Pré-contrôle des artefacts : existence et taille seulement, aucun jeu ouvert. Voir ``sentinelrag.evaluation.final`` pour le cycle gel → autorisation → usage unique.
"""

from build_notebooks import code, md
from build_notebooks_module2 import SETUP2
from deploy_version import deploy_version

UPLOAD_ZIP_NB10 = f"sentinelrag_colab_upload_nb10_{deploy_version()}.zip"  # nom dédié et versionné : aucune archive déjà sur Drive n'est remplacée
SETUP_NB10 = SETUP2.replace("sentinelrag_colab_upload.zip", UPLOAD_ZIP_NB10)
assert UPLOAD_ZIP_NB10 in SETUP_NB10 and "sentinelrag_colab_upload.zip" not in SETUP_NB10

NB10 = [
    md("""
# SentinelRAG AI — Module 2 · Notebook 10
## Évaluation finale — 🔒 VERROUILLÉE

Ce notebook évalue, **une seule fois**, les modèles du protocole `configs/final_protocol.yaml` sur
`external_eval_v1` (jeu principal, jamais évalué) et sur le test historique (jeu de **contrôle** : déjà
utilisé au module 1, donc pas inédit).

| Étape | Qui | Comment |
|---|---|---|
| 1. Protocole prêt | vous, après revue | `status: pret_a_geler` dans `configs/final_protocol.yaml`, artefacts des graines et de QLoRA complétés, archive redéployée |
| 2. Gel | ce notebook, phase A | `GELER_PROTOCOLE = True` : écrit `final_eval/gel_<id>.json` (protocole + SHA-256 de tous les artefacts) ; **n'évalue rien** |
| 3. Autorisation | **vous seul** | `AUTORISATION = "J'AUTORISE L'EVALUATION FINALE <id>"` (phrase exacte, avec l'identifiant du gel) |
| 4. Évaluation | ce notebook, phase B | vérifie protocole et artefacts inchangés, puis évalue ; refuse une 2e évaluation du même gel |

Exécuté sans ces réglages, il s'arrête à la cellule de verrou **sans lire** aucun jeu final.

**Colab :** *GPU T4*. Durée estimée de la phase B : 20 à 40 minutes (environ 10 variantes × 1 516 textes).
"""),
    code(SETUP_NB10),
    code(r'''
import json
import time

import numpy as np
import pandas as pd
import torch
import yaml

from sentinelrag.evaluation import final as F

GELER_PROTOCOLE = False  # phase A : True seulement quand le protocole est prêt (statut « pret_a_geler »)
AUTORISATION = ""        # phase B : à remplir par l'utilisateur, jamais par le code

OUT = PATHS.outputs
FINAL_DIR = OUT / "module2" / "final_eval"
PROTO = yaml.safe_load((PROJECT_ROOT / "configs" / "final_protocol.yaml").read_text(encoding="utf-8"))
SESSION = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
print("statut du protocole :", PROTO["status"], "| modèles :", list(PROTO["models"]), "| jeux :", list(PROTO["datasets"]))
'''),
    md("## Pré-contrôle des artefacts déclarés (existence et taille ; aucun jeu n'est ouvert)"),
    code(r'''
PRECONTROLE = {}
for key, path in F.artifact_paths(PROTO, OUT).items():
    size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.is_dir() else (path.stat().st_size if path.exists() else None)
    PRECONTROLE[key] = {"chemin": str(path.relative_to(OUT)), "present": path.exists(), "octets": size}
    print(("OK      " if path.exists() else "ABSENT  ") + f"{key:34s} {path.relative_to(OUT)}" + (f"  ({size / 1e6:.1f} Mo)" if size else ""))
MANQUANTS = [k for k, v in PRECONTROLE.items() if not v["present"]]
print("artefacts manquants (protocole) :", MANQUANTS or "aucun")

# Vérification obligatoire (2026-12-20) : les 4 adaptateurs de la proposition de protocole (LoRA s42 / s43 / s44,
# QLoRA s42), DistilBERT et le TF-IDF doivent être présents sur CE Drive avec leurs empreintes SHA-256 attendues
# (seuls ces fichiers de poids sont lus) ; jeux finaux : présence et taille seulement. Sinon : verrouillé.
sys.path.insert(0, str(PROJECT_ROOT / "tools"))
from verify_drive_notebook10 import Source, check as verifier_drive

VERIF_DRIVE = verifier_drive(Source(folder=str(PROJECT_ROOT)))
for r in VERIF_DRIVE["artefacts"]:
    print(("OK      " if r["conforme"] else "ÉCHEC   ") + f"{r['modele']:16s} {r['artefact']}"
          + ("" if r["conforme"] else f"  (présent {r['present']}, associés manquants {r.get('fichiers_associes_manquants')})"))
for d in VERIF_DRIVE["jeux_finaux"]:
    print(("OK      " if d["present"] else "ABSENT  ") + f"jeu {d['jeu']} (présence seulement)")
print("identité du dossier :", VERIF_DRIVE["identite_du_dossier"])
if not VERIF_DRIVE["pret_pour_le_notebook_10"]:
    raise F.FinalEvalLocked("VERROUILLÉ : artefact manquant ou empreinte différente sur ce Drive (voir ci-dessus). "
                            "Vérifier le compte Google monté (docs/CHECKLIST_COLAB_NOTEBOOK10.md). Aucun jeu final n'a été lu.")
print("pré-contrôle conforme : tous les artefacts sont présents et identiques")
'''),
    md("## Phase A — gel du protocole (n'évalue rien)"),
    code(r'''
if GELER_PROTOCOLE:
    REC = F.freeze(PROTO, OUT, FINAL_DIR)
    print("protocole gelé :", REC["freeze_id"])
    print("phrase d'autorisation à recopier, après votre décision :", REC["autorisation_attendue"])
else:
    print("gel non demandé (GELER_PROTOCOLE = False)")
'''),
    md("## 🔒 Verrou : gel existant, autorisation exacte, artefacts inchangés, usage unique"),
    code(r'''
REC = F.latest_freeze(FINAL_DIR)
if REC is None:
    raise F.FinalEvalLocked("ÉVALUATION FINALE VERROUILLÉE : aucun protocole gelé (phase A non faite). "
                            "Aucun jeu final n'a été lu.")
FID = F.authorize(REC, AUTORISATION, PROTO, OUT, FINAL_DIR)
print("évaluation autorisée pour le gel", FID)
'''),
    md("## Phase B — évaluation (atteinte seulement après le verrou)"),
    code(r'''
from sentinelrag.evaluation.isolated_sklearn import load_verified_tfidf
from sentinelrag.evaluation.predictors import DistilBertPredictor, QwenPredictor
from sentinelrag.llm import modeling as M
from sentinelrag.llm import prompts as P

CFG = load_config("module2_llm")
CFG3 = load_config("module3_rag")
TFIDF_ETAT = None
MAIN = CFG["models"]["main"]
THR = PROTO["decision"]["threshold"]
TRAIN = pd.read_csv(PATHS.splits / "train.csv", keep_default_na=False)
TOK = M.load_tokenizer(MAIN["name"], MAIN["revision"])
LOAD = lambda precision: M.load_causal_lm(MAIN["name"], MAIN["revision"], precision)  # noqa: E731
PRED = {}
for name, m in PROTO["models"].items():
    if m["type"] == "sklearn":  # correctif du 2026-12-20 : scikit-learn 1.9.1 isolé, vérifié (Colab : 1.6.1 incompatible)
        assert m["artifacts"][0] == CFG3["defense"]["tfidf_model"], "TF-IDF du protocole ≠ modèle vérifié de la configuration"
        site = (Path("/content") / ("sentinelrag_sklearn_" + CFG3["defense"]["tfidf_environnement"]["scikit-learn"].replace(".", "_"))) if IN_COLAB else None
        PRED[name], TFIDF_ETAT = load_verified_tfidf(OUT, CFG3["defense"], site_dir=site, threshold=THR)
        if PRED[name] is None:  # aucun résultat écrit : l'usage unique du gel n'est pas consommé
            raise RuntimeError(f"TF-IDF bloqué avant toute évaluation : {TFIDF_ETAT.get('raison')}")
        print("TF-IDF isolé vérifié :", TFIDF_ETAT["reference"])
    elif m["type"] == "hf_sequence_classification":
        PRED[name] = DistilBertPredictor(OUT / m["artifacts"][0], m.get("max_length", 256), THR)
    elif m.get("few_shot_seeds"):
        for s in m["few_shot_seeds"]:
            PRED[f"{name}_seed{s}"] = QwenPredictor(f"{name}_seed{s}", LOAD, TOK, CFG, m["precision"],
                                                    few_shot=P.sample_few_shot(TRAIN, CFG["prompt"]["few_shot_k"], s), threshold=THR)
    elif m.get("artifacts"):
        for a in m["artifacts"]:
            tag = f"{name}_{Path(a).parts[-3]}"
            PRED[tag] = QwenPredictor(tag, LOAD, TOK, CFG, m["precision"], adapter=OUT / a, threshold=THR)
    else:
        PRED[name] = QwenPredictor(name, LOAD, TOK, CFG, m["precision"], threshold=THR)
print("prédicteurs :", list(PRED))
# jeux finaux lus seulement ici, après la vérification de tous les prédicteurs (correctif du 2026-12-20)
DATASETS = {name: pd.read_csv(OUT / d["path"], keep_default_na=False) for name, d in PROTO["datasets"].items()}
RESULTS = F.run_final_evaluation(DATASETS, PRED, PROTO, FINAL_DIR / f"resultats_{FID}", FID)
'''),
    md("## Rapport final : tableaux, écart validation → jeux finaux, comparaisons déclarées"),
    code(r'''
from sentinelrag.evaluation.compare import mcnemar_exact

rows = [{"modèle": m, "jeu": d, "n": r["n"], "F1 inj.": r["metriques"]["f1_injection"], "IC95 F1": r["ic95"]["f1_injection_bootstrap_strat"],
         "rappel": r["metriques"]["recall_injection"], "fausses alertes": r["metriques"]["false_positive_rate"],
         "ROC AUC": r["metriques"].get("roc_auc"), "PR AUC": r["metriques"].get("average_precision")}
        for m, per in RESULTS["resultats"].items() for d, r in per.items()]
TABLE = pd.DataFrame(rows)
display(TABLE.round(3))
res_dir = FINAL_DIR / f"resultats_{FID}"
read_pred = lambda k, d: pd.read_csv(res_dir / f"predictions_{k}_{d}.csv")  # noqa: E731
members = lambda m: [k for k in PRED if k == m or k.startswith(m + "_")]  # noqa: E731  (graines : « <modèle>_<expérience> »)
AN = PROTO.get("analysis")  # proposition v2 : comparaison principale préenregistrée ; sinon (brouillon) : tout exploratoire
PRIMARY = None
if AN:
    P1 = AN["primary"]
    seeds = {k: read_pred(k, P1["dataset"]) for k in members(P1["model_a"])}
    assert len(seeds) == len(PROTO["models"][P1["model_a"]]["artifacts"]), f"graines de {P1['model_a']} incomplètes : {list(seeds)}"
    assert members(P1["model_b"]) == [P1["model_b"]], f"modèle B ambigu : {members(P1['model_b'])}"
    PRIMARY = {"definition": P1, **F.seed_aggregated_comparison(seeds, read_pred(P1["model_b"], P1["dataset"]),
                                                               P1["bootstrap"]["n"], P1["bootstrap"]["seed"])}
    print("COMPARAISON PRINCIPALE", P1["model_a"], "vs", P1["model_b"], "sur", P1["dataset"], ": ΔF1 =",
          round(PRIMARY["delta_f1"], 4), "IC95", [round(x, 4) for x in PRIMARY["ic95_bootstrap_apparie_stratifie"]])
pairs = [tuple(x) for x in AN["secondary"]] if AN else [("lora_fp16", "distilbert_s44"), ("lora_fp16", "qlora_nf4"), ("lora_fp16", "qwen3_zero_shot")]
paired = {}
for a, b in pairs:
    for ka in members(a):
        for kb in members(b):
            for d in DATASETS:
                pa, pb = read_pred(ka, d), read_pred(kb, d)
                paired[f"{ka}__{kb}__{d}"] = mcnemar_exact(pa["decision"] == pa["label"], pb["decision"] == pb["label"])
REPORT = {"rapport": "SentinelRAG AI — module 2 — évaluation finale", "freeze_id": FID, "session": SESSION,
          "avertissements": ["test historique déjà utilisé au module 1 : jeu de contrôle, pas inédit",
                             "external_eval_v1 : anglais uniquement, sources mêlées ; lire les métriques par source",
                             "comparaisons secondaires : exploratoires, sans correction de multiplicité ni conclusion confirmatoire",
                             "latence et coûts : hors périmètre (notebook 12)"],
          "tableau": rows, "analyse_principale": PRIMARY, "comparaisons_exploratoires": paired}
with open(res_dir / f"rapport_final_{SESSION}.json", "x", encoding="utf-8") as f:
    json.dump(REPORT, f, indent=2, ensure_ascii=False, default=float)
print("rapport :", res_dir)
'''),
]
