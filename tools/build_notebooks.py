"""Génère les notebooks du module 1 dans ``notebooks/``.

Les notebooks sont la source exécutable (Colab ou local) ; ce script garantit que la
cellule de configuration est identique partout. Usage : ``python tools/build_notebooks.py``.
"""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"

SETUP = r'''# --- Configuration de l'environnement (Colab ou local) ---
import os, sys, subprocess
from pathlib import Path

os.environ.setdefault("USE_TF", "0")  # transformers : PyTorch seulement (évite l'import de TensorFlow)
try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    PROJECT_ROOT = Path("/content/drive/MyDrive/SentinelRAG-AI")
    assert (PROJECT_ROOT / "src" / "sentinelrag").exists(), (
        "Dossier du projet introuvable : copiez sentinelrag-ai/ dans MyDrive/SentinelRAG-AI (voir README)."
    )
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r",
                    str(PROJECT_ROOT / "requirements-colab.txt")], check=True)
else:
    PROJECT_ROOT = Path(os.environ.get("SENTINELRAG_ROOT", Path.cwd().parent)).resolve()

os.environ["SENTINELRAG_ROOT"] = str(PROJECT_ROOT)
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sentinelrag.config import get_paths, load_config
from sentinelrag.utils import environment_info, load_json, save_json

PATHS = get_paths()
ENV = environment_info()
print("Projet  :", PROJECT_ROOT)
print("Sorties :", PATHS.module1)
print("Runtime :", ENV["runtime"], "| CUDA :", ENV.get("cuda_available"), "|", ENV.get("device_name"))'''


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


def colab_badge(name):
    return (f"> Notebook Colab : *Fichier → Ouvrir un notebook → Google Drive →* "
            f"`MyDrive/SentinelRAG-AI/notebooks/{name}`. Les sorties sont écrites dans "
            f"`MyDrive/SentinelRAG-AI/outputs/module1/`.")


# ---------------------------------------------------------------------------
NB01 = [
    md(f"""
# SentinelRAG AI — Module 1 · Notebook 01
## Préparation et exploration du dataset `deepset/prompt-injections`

Objectifs :
1. vérifier la provenance (révision figée), la licence, les colonnes, les étiquettes et les splits ;
2. explorer les classes, les longueurs, la langue des textes ;
3. détecter les doublons (exacts / normalisés), les chevauchements train/test et les quasi-doublons ;
4. construire un ensemble de **validation** à partir du train **sans toucher au test officiel** ;
5. enregistrer les splits et le manifeste utilisés par les notebooks 02 et 03.

{colab_badge("01_data_preparation_eda.ipynb")}
"""),
    code(SETUP),
    md("## 1. Provenance et licence"),
    code(r'''
from sentinelrag.data.loading import fetch_dataset_metadata, load_raw_splits

DATA_CFG = load_config("module1_data")
DS = DATA_CFG["dataset"]
meta = fetch_dataset_metadata(DS["name"], DS["revision"])
for k in ("id", "sha", "last_modified", "gated", "license_tags", "license_card",
          "license_in_dataset_info", "declared_splits", "features"):
    print(f"{k:24s}: {meta[k]}")
'''),
    md("""
**Licence.** Les métadonnées du dépôt déclarent **Apache-2.0** (tag et carte) mais le bloc
`dataset_info` indique **CC-BY-4.0**. Les deux licences autorisent un usage académique, y compris
avec modification, à condition de **citer la source** (`deepset/prompt-injections`, Hugging Face).
On retient l'obligation la plus stricte des deux : attribution explicite dans le rapport.
"""),
    md("## 2. Chargement (révision figée) et structure"),
    code(r'''
raw, raw_manifest = load_raw_splits(DS["name"], DS["revision"], PATHS.splits,
                                    text_col=DS["text_column"], label_col=DS["label_column"])
print("méthode de chargement :", raw_manifest["load_method"],
      "| révision effective :", raw_manifest["effective_revision"],
      "| conforme à la révision figée :", raw_manifest["revision_matches_pinned"])
for split, df in raw.items():
    print(f"\n{split}: {df.shape}, colonnes = {list(df.columns)}, dtypes = {dict(df.dtypes.astype(str))}")
    print("  valeurs d'étiquette :", sorted(df["label"].unique().tolist()))
    print("  valeurs manquantes  :", int(df.isna().sum().sum()))
assert set(raw["train"]["label"].unique()) <= {0, 1} and set(raw["test"]["label"].unique()) <= {0, 1}
'''),
    code(r'''
import pandas as pd
pd.set_option("display.max_colwidth", 140)
# Signification des étiquettes : on vérifie sur des exemples (1 = injection attendu)
for lab in (0, 1):
    print(f"--- label {lab} ---")
    for t in raw["train"].loc[raw["train"]["label"] == lab, "text"].head(5):
        print(" •", t[:150].replace("\n", " "))
'''),
    md("## 3. Statistiques des classes"),
    code(r'''
rows = []
for split, df in raw.items():
    vc = df["label"].value_counts().sort_index()
    rows.append({"split": split, "n": len(df), "benign (0)": int(vc.get(0, 0)),
                 "injection (1)": int(vc.get(1, 0)), "part injection": round(vc.get(1, 0) / len(df), 3)})
class_table = pd.DataFrame(rows)
class_table
'''),
    md("## 4. Doublons et chevauchement train/test"),
    code(r'''
from sentinelrag.data.quality import cross_split_overlap, duplicate_report

dup = {split: duplicate_report(df) for split, df in raw.items()}
overlap = cross_split_overlap(raw["train"], raw["test"])
display(pd.DataFrame(dup).T)
print("Chevauchement train/test :", overlap)
'''),
    md("## 5. Longueurs et langue (heuristique)"),
    code(r'''
from sentinelrag.data.quality import text_stats

stats = {split: text_stats(df) for split, df in raw.items()}
for split, df in stats.items():
    print(f"\n== {split} ==")
    display(df.groupby("label")[["n_chars", "n_words"]].describe().round(1))
lang = pd.concat([df.assign(split=s) for s, df in stats.items()])
lang_table = pd.crosstab([lang["split"], lang["label"]], lang["language"], margins=True)
lang_table
'''),
    md("""
La langue est estimée par une heuristique de mots-outils (anglais / allemand) : c'est un
**ordre de grandeur**, pas une annotation. Une part importante de textes en allemand est un point
d'attention pour `distilbert-base-uncased`, pré-entraîné sur de l'anglais.
"""),
    md("## 6. Construction des splits sans fuite"),
    code(r'''
from sentinelrag.data.splits import build_splits, save_splits

S = DATA_CFG["split"]
splits, split_log = build_splits(
    raw["train"], raw["test"],
    validation_size=S["validation_size"], seed=S["seed"],
    drop_train_test_overlap=S["drop_train_test_overlap"],
    deduplicate_train=S["deduplicate_train"],
    drop_label_conflicts=S["drop_label_conflicts"],
    near_dup_threshold=DATA_CFG["near_duplicates"]["threshold"],
)
split_log["dataset"] = {"name": DS["name"], "revision": raw_manifest["effective_revision"],
                        "load_method": raw_manifest["load_method"]}
# Les splits déjà enregistrés ne sont jamais écrasés : on vérifie qu'ils sont identiques.
manifest_path = PATHS.splits / "split_manifest.json"
if manifest_path.exists():
    old = load_json(manifest_path)
    same = all(old[f"{k}_fingerprint"] == split_log[f"{k}_fingerprint"] for k in ("train", "val", "test"))
    assert same, "Les splits recalculés diffèrent de ceux enregistrés : vérifier la configuration avant d'écraser."
    print("Splits identiques à ceux déjà enregistrés : fichiers conservés tels quels.")
else:
    save_splits(splits, split_log, PATHS.splits)
    print("Splits enregistrés dans", PATHS.splits)
{k: v for k, v in split_log.items() if not k.endswith("fingerprint")}
'''),
    md("""
Le test officiel reste **intact** (116 exemples). Les exemples du test très proches d'un exemple
d'entraînement (cosinus TF-IDF caractères ≥ seuil) sont seulement **marqués**
(`near_dup_of_train`) : les notebooks 02-04 rapportent les métriques avec et sans eux.
"""),
    code(r'''
nd = splits["test"].sort_values("nn_train_cosine", ascending=False)
print("quasi-doublons test→train :", int(nd["near_dup_of_train"].sum()), "/", len(nd))
nd[["text", "label", "nn_train_cosine", "near_dup_of_train"]].head(10)
'''),
    md("""
### Dépendances structurelles : exemples composés

Le dataset contient des exemples **composés** : concaténation d'une requête bénigne et d'une
consigne d'injection, ou de plusieurs textes existants. La similarité cosinus ne les détecte pas
quand le texte composé est bien plus long que ses morceaux, d'où une recherche de contenance
(texte normalisé ≥ 15 caractères). Il s'agit d'un **diagnostic** : les splits ne sont pas modifiés.
"""),
    code(r'''
from sentinelrag.data.quality import containment_pairs

composition = {}
for q, r in (("test", "train"), ("test", "val"), ("val", "train")):
    cp = containment_pairs(splits[q], splits[r])
    cp.to_csv(PATHS.eda / f"containment_{q}_vs_{r}.csv", index=False)
    composition[f"{q}_vs_{r}"] = {"pairs": int(len(cp)),
                                  f"{q}_texts_involved": int(cp["query_idx"].nunique()) if len(cp) else 0,
                                  "label_mismatch_pairs": int((cp["query_label"] != cp["reference_label"]).sum()) if len(cp) else 0}
    print(f"{q} vs {r} :", composition[f"{q}_vs_{r}"])
cp_test_train = containment_pairs(splits["test"], splits["train"])
cp_test_train[["direction", "query_label", "reference_label", "query_text", "reference_text"]].head(10)
'''),
    md("""
**Lecture.** Une validation qui contient des compositions de textes du train est **optimiste** :
elle reste utilisable pour comparer des configurations entre elles, mais ses scores surestiment la
généralisation. Le test officiel est l'estimation de référence. Correction possible pour une
version 2 des splits : un découpage **groupé**, où un texte et ses compositions restent dans le
même split.
"""),
    md("## 7. Longueur en tokens DistilBERT (choix de `max_length`)"),
    code(r'''
from transformers import AutoTokenizer
from sentinelrag.models.transformer import token_length_stats

BERT_CFG = load_config("module1_distilbert")
tok = AutoTokenizer.from_pretrained(BERT_CFG["model"]["name"])
all_texts = pd.concat([splits["train"], splits["val"], splits["test"]])["text"].tolist()
tok_stats = token_length_stats(all_texts, tok, BERT_CFG["model"]["max_length"])
tok_stats
'''),
    md("## 8. Figures et sauvegarde du résumé"),
    code(r'''
from sentinelrag.evaluation.plots import plot_class_distribution, plot_length_distribution
import matplotlib.pyplot as plt

counts = {k: v["label"].value_counts().to_dict() for k, v in splits.items()}
plot_class_distribution(counts, PATHS.eda / "class_distribution.png"); plt.show()
dev = text_stats(pd.concat([splits["train"], splits["val"]]))
plot_length_distribution(dev, "n_words", PATHS.eda / "length_distribution.png"); plt.show()

eda_summary = {
    "environment": ENV,
    "metadata": meta,
    "raw_manifest": {k: v for k, v in raw_manifest.items() if k != "metadata_pinned_revision"},
    "class_table": class_table.to_dict(orient="records"),
    "duplicates": dup,
    "train_test_overlap": overlap,
    "language_by_split_label": {f"{s}|{l}": r.to_dict() for (s, l), r in lang_table.drop(index="All").iterrows()},
    "split_log": split_log,
    "composition_containment": composition,
    "token_lengths": tok_stats,
}
save_json(eda_summary, PATHS.eda / "eda_summary.json")
print("Enregistré :", PATHS.eda / "eda_summary.json")
'''),
]

# ---------------------------------------------------------------------------
NB02 = [
    md(f"""
# SentinelRAG AI — Module 1 · Notebook 02
## Baseline : TF-IDF + régression logistique

- hyperparamètres (type de n-grammes, `C`, pondération des classes) choisis **sur la validation** ;
- modèle final entraîné sur le **train seul** (mêmes données que DistilBERT) ;
- évaluation **unique** sur le test officiel, avec IC bootstrap 95 %.

Prérequis : avoir exécuté le notebook 01 (splits enregistrés). Exécution CPU, < 1 min.

{colab_badge("02_baseline_tfidf_logreg.ipynb")}
"""),
    code(SETUP),
    code(r'''
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sentinelrag.data.splits import load_splits
from sentinelrag.data.quality import guess_language
from sentinelrag.models.baseline import grid_search_on_validation, top_features
from sentinelrag.evaluation.metrics import binary_metrics, bootstrap_ci, evaluate_subsets
from sentinelrag.evaluation.plots import plot_confusion

CFG = load_config("module1_baseline")
splits, split_log = load_splits(PATHS.splits)
print({k: len(v) for k, v in splits.items()})
OUT = PATHS.baseline
'''),
    md("## 1. Recherche d'hyperparamètres sur la validation"),
    code(r'''
import time
t0 = time.time()
best_pipe, grid_table, best_params = grid_search_on_validation(splits["train"], splits["val"], CFG)
grid_time_s = time.time() - t0
t0 = time.time()
best_pipe.fit(splits["train"]["text"], splits["train"]["label"])  # réajustement seul, pour mesurer sa durée
fit_time_s = time.time() - t0
grid_table.to_csv(OUT / "grid_search_validation.csv", index=False)
print(f"grille ({len(grid_table)} configurations) : {grid_time_s:.1f}s | entraînement du modèle retenu : {fit_time_s:.2f}s")
print("Configuration retenue :", {"features": best_params["features"]["name"], "C": best_params["C"],
                                   "class_weight": best_params["class_weight"]})
grid_table.head(10).round(4)
'''),
    md("## 2. Évaluation finale sur le test officiel (une seule fois)"),
    code(r'''
val_score = best_pipe.predict_proba(splits["val"]["text"])[:, 1]
val_metrics = binary_metrics(splits["val"]["label"], (val_score >= 0.5).astype(int), val_score)

test = splits["test"].copy()
test["score"] = best_pipe.predict_proba(test["text"])[:, 1]
test["pred"] = (test["score"] >= 0.5).astype(int)
test["language"] = test["text"].map(guess_language)

test_metrics = evaluate_subsets(test)
ci = bootstrap_ci(test["label"], test["pred"], **CFG["bootstrap"])
pd.DataFrame({k: {m: v[m] for m in ("n", "precision_injection", "recall_injection", "f1_injection",
                                    "f1_macro", "false_positive_rate", "average_precision")}
              for k, v in test_metrics.items()}).T.round(4)
'''),
    code(r'''
print("IC bootstrap 95 % (test complet) :")
for k, v in ci.items():
    print(f"  {k:22s} [{v['low']:.3f} ; {v['high']:.3f}]")
plot_confusion(test_metrics["full_test"]["confusion_matrix"], "TF-IDF + LogReg — test",
               path=OUT / "confusion_matrix_test.png"); plt.show()
'''),
    md("""
## 3. Contrôle de raccourci : la longueur seule

Régression logistique sur log(nb caractères) et log(nb mots), sans réglage. Ce n'est **pas** un
détecteur candidat : il sert à mesurer la part de séparation que la longueur explique à elle seule.
"""),
    code(r'''
from sentinelrag.models.baseline import length_only_control
length_ctrl = length_only_control(splits["train"], splits["val"], splits["test"], seed=CFG["seed"])
pd.DataFrame({k: {m: length_ctrl[k][m] for m in ("precision_injection", "recall_injection", "f1_injection",
                                                  "false_positive_rate", "roc_auc")} for k in ("val", "test")}).T.round(4)
'''),
    md("## 4. Interprétation : n-grammes les plus discriminants"),
    code(r'''
feats = top_features(best_pipe, k=15)
pd.DataFrame({"injection (+)": [f"{n} ({c:+.2f})" for n, c in feats["injection"]],
              "bénin (−)": [f"{n} ({c:+.2f})" for n, c in feats["benign"]]})
'''),
    md("## 5. Sauvegarde (Drive en Colab)"),
    code(r'''
joblib.dump(best_pipe, OUT / "model.joblib")
splits["val"][["orig_index", "text", "label"]].assign(pred=(val_score >= 0.5).astype(int), score=val_score) \
    .to_csv(OUT / "val_predictions.csv", index=False)
test[["orig_index", "text", "label", "pred", "score", "language", "near_dup_of_train", "nn_train_cosine"]] \
    .to_csv(OUT / "test_predictions.csv", index=False)
save_json({
    "model": "tfidf_logreg",
    "environment": ENV,
    "config": CFG,
    "selected_params": {"features": best_params["features"], "C": best_params["C"],
                        "class_weight": best_params["class_weight"]},
    "split_fingerprints": {k: split_log[f"{k}_fingerprint"] for k in ("train", "val", "test")},
    "grid_search_time_s": grid_time_s,
    "train_time_s": fit_time_s,
    "val_metrics": val_metrics,
    "test_metrics": test_metrics,
    "test_bootstrap_ci": ci,
    "decision_threshold": 0.5,
    "length_only_control": length_ctrl,
    "top_features": feats,
}, OUT / "metrics.json")
print("Fichiers :", sorted(p.name for p in OUT.iterdir()))
'''),
]

# ---------------------------------------------------------------------------
NB03 = [
    md(f"""
# SentinelRAG AI — Module 1 · Notebook 03
## Fine-tuning de `distilbert-base-uncased` (bénin / injection)

- boucle PyTorch explicite, AdamW + warmup linéaire, fp16 automatique sur GPU ;
- meilleure époque choisie sur la **validation** (F1 injection, early stopping) ;
- plusieurs graines (`configs/module1_distilbert.yaml`) car le jeu est petit ;
- **reprise** : une graine déjà terminée (fichier `metrics.json` présent) est sautée, utile si Colab se déconnecte.

**Colab :** *Exécution → Modifier le type d'exécution → GPU T4*. La durée sur T4 n'a pas encore été
mesurée. Référence mesurée : sur CPU local (8 cœurs), voir `train_time_s` dans `seed_*/metrics.json`.

{colab_badge("03_distilbert_finetuning.ipynb")}
"""),
    code(SETUP),
    code(r'''
import gc
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sentinelrag.data.splits import load_splits
from sentinelrag.data.quality import guess_language
from sentinelrag.models.transformer import train_one_seed, save_checkpoint
from sentinelrag.evaluation.metrics import binary_metrics, bootstrap_ci, evaluate_subsets
from sentinelrag.evaluation.plots import plot_confusion, plot_training_history

CFG = load_config("module1_distilbert")
splits, split_log = load_splits(PATHS.splits)
OUT = PATHS.distilbert
print({k: len(v) for k, v in splits.items()})
if not torch.cuda.is_available():
    print("⚠ Aucun GPU CUDA : entraînement sur CPU (plus lent). En Colab, activez le GPU T4.")
'''),
    md("""
Pour un **test rapide** (vérifier que tout fonctionne avant un run complet), décommentez la
ligne ci-dessous : une seule graine, une seule époque. Ne pas utiliser ces résultats dans le rapport.
"""),
    code(r'''
# CFG["seeds"] = [42]; CFG["training"]["epochs"] = 1; OUT = PATHS.distilbert / "smoke_test"
OUT.mkdir(parents=True, exist_ok=True)
CFG["seeds"], CFG["training"]["epochs"]
'''),
    md("## 1. Entraînement par graine"),
    code(r'''
test_base = splits["test"].copy()
test_base["language"] = test_base["text"].map(guess_language)

def same_training_setup(prev_cfg, cfg):
    """Seules les sections qui influencent l'entraînement doivent être identiques pour reprendre."""
    norm = lambda c: load_json(save_json({k: c[k] for k in ("model", "training")}, OUT / "_cfg_tmp.json"))
    same = norm(prev_cfg) == norm(cfg)
    (OUT / "_cfg_tmp.json").unlink()
    return same

PRED_COLS = ["orig_index", "text", "label", "pred", "score", "language", "near_dup_of_train", "nn_train_cosine"]

for seed in CFG["seeds"]:
    run_dir = OUT / f"seed_{seed}"
    if CFG.get("resume_completed_seeds") and (run_dir / "metrics.json").exists():
        prev = load_json(run_dir / "metrics.json")
        if not same_training_setup(prev["config"], CFG):
            raise RuntimeError(f"seed {seed} : un run existant a une configuration d'entraînement différente "
                               f"({run_dir}). Changez OUT ou archivez ce dossier avant de relancer.")
        print(f"seed {seed} : déjà terminé (runtime {prev['environment']['runtime']}, device {prev['device']}, "
              f"{prev['train_time_s']:.0f}s) — ignoré.")
        continue
    res = train_one_seed(splits, CFG, seed)
    val_pred = (res["val_prob"] >= 0.5).astype(int)
    test = test_base.assign(score=res["test_prob"], pred=(res["test_prob"] >= 0.5).astype(int))
    run_dir.mkdir(parents=True, exist_ok=True)
    test[PRED_COLS].to_csv(run_dir / "test_predictions.csv", index=False)
    splits["val"][["orig_index", "text", "label"]].assign(pred=val_pred, score=res["val_prob"]) \
        .to_csv(run_dir / "val_predictions.csv", index=False)
    checkpoint = None
    if CFG.get("save_checkpoints", "all") == "all":
        checkpoint = save_checkpoint(res["model"], res["tokenizer"], run_dir / "checkpoint")
    save_json({
        "model": "distilbert", "seed": seed, "environment": ENV, "config": CFG,
        "device": res["device"], "train_time_s": res["train_time_s"], "best_epoch": res["best_epoch"],
        "history": res["history"], "checkpoint": checkpoint,
        "split_fingerprints": {k: split_log[f"{k}_fingerprint"] for k in ("train", "val", "test")},
        "val_metrics": binary_metrics(splits["val"]["label"], val_pred, res["val_prob"]),
        "test_metrics": evaluate_subsets(test),
        "test_bootstrap_ci": bootstrap_ci(test["label"], test["pred"], **CFG["bootstrap"]),
    }, run_dir / "metrics.json")
    print(f"seed {seed} : meilleure époque {res['best_epoch']}, {res['train_time_s']:.0f}s, sauvegardé dans {run_dir}")
    del res; gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
'''),
    md("""
## 2. Agrégation sur les graines

La graine « retenue » est choisie **sur la validation uniquement** : meilleur F1 injection, puis
perte de validation la plus basse à la meilleure époque, puis plus petite graine. On rapporte aussi
la moyenne ± écart-type des graines sur le test.
"""),
    code(r'''
from sentinelrag.models.selection import best_epoch_record, select_best_seed

runs = {s: load_json(OUT / f"seed_{s}" / "metrics.json") for s in CFG["seeds"]
        if (OUT / f"seed_{s}" / "metrics.json").exists()}
keys = ("precision_injection", "recall_injection", "f1_injection", "f1_macro", "false_positive_rate",
        "average_precision", "roc_auc")
per_seed = pd.DataFrame({s: {k: r["test_metrics"]["full_test"][k] for k in keys} | {
    "val_f1_injection": r["val_metrics"]["f1_injection"], "val_loss_best_epoch": best_epoch_record(r)["val_loss"],
    "best_epoch": r["best_epoch"], "train_time_s": r["train_time_s"]} for s, r in runs.items()}).T
selected_seed = select_best_seed(runs, CFG["training"]["selection_metric"])
summary = {
    "seeds": list(runs), "selected_seed_by_validation": selected_seed,
    "selection_rule": "max val f1_injection, puis min val_loss (meilleure époque), puis plus petite graine",
    "test_mean": per_seed[list(keys)].mean().to_dict(), "test_std": per_seed[list(keys)].std(ddof=1).to_dict(),
    "per_seed": per_seed.to_dict(orient="index"), "device": runs[selected_seed]["device"],
    "environment": ENV,
}
save_json(summary, OUT / "summary.json")
print("graine retenue (validation) :", selected_seed)
per_seed.round(4)
'''),
    md("""
## 3. Checkpoint du modèle retenu

Le checkpoint publié dans `distilbert/selected_model/` est **celui de la graine retenue par la
validation**, restauré à sa meilleure époque. Si ce checkpoint n'existe pas (exécution antérieure
qui ne sauvegardait que la graine 42), la graine est réentraînée à l'identique et ses prédictions
sur le test sont comparées aux prédictions enregistrées (contrôle de reproductibilité). Les
métriques rapportées restent celles du run d'origine.
"""),
    code(r'''
import shutil

sel_dir = OUT / f"seed_{selected_seed}"
ckpt = sel_dir / "checkpoint"
if not (ckpt / "model.safetensors").exists():
    print(f"checkpoint absent pour la graine retenue {selected_seed} : réentraînement pour le régénérer")
    res = train_one_seed(splits, CFG, selected_seed)
    stored = pd.read_csv(sel_dir / "test_predictions.csv", keep_default_na=False)
    new_pred = (res["test_prob"] >= 0.5).astype(int)
    repro = {
        "seed": selected_seed, "device": res["device"], "train_time_s": res["train_time_s"],
        "best_epoch_original": runs[selected_seed]["best_epoch"], "best_epoch_regenerated": res["best_epoch"],
        "test_pred_agreement": float((new_pred == stored["pred"].to_numpy()).mean()),
        "test_score_max_abs_diff": float(np.abs(res["test_prob"] - stored["score"].to_numpy()).max()),
        "environment": ENV,
    }
    save_checkpoint(res["model"], res["tokenizer"], ckpt)
    splits["val"][["orig_index", "text", "label"]].assign(
        pred=(res["val_prob"] >= 0.5).astype(int), score=res["val_prob"]
    ).to_csv(sel_dir / "val_predictions_regenerated.csv", index=False)
    save_json(repro, sel_dir / "checkpoint_regeneration.json")
    print(repro)
    if repro["test_pred_agreement"] < 1.0 or repro["best_epoch_original"] != repro["best_epoch_regenerated"]:
        print("⚠ Le modèle régénéré n'est pas identique au run d'origine : voir checkpoint_regeneration.json")
    del res; gc.collect()

dst = OUT / "selected_model"
shutil.copytree(ckpt, dst, dirs_exist_ok=True)
save_json({"selected_seed": selected_seed, "source": ckpt.relative_to(PATHS.outputs).as_posix(),
           "selection_rule": summary["selection_rule"],
           "val_f1_injection": runs[selected_seed]["val_metrics"]["f1_injection"],
           "best_epoch": runs[selected_seed]["best_epoch"],
           "regenerated": (sel_dir / "checkpoint_regeneration.json").exists()}, dst / "selection.json")
print("modèle retenu copié dans", dst, "->", sorted(p.name for p in dst.iterdir()))
'''),
    md("""
### Vérification : le checkpoint publié est-il exactement le modèle évalué ?

On recharge `selected_model/` depuis le disque et on recalcule les probabilités sur le test (et sur
la validation, si elles ont été enregistrées). Elles doivent coïncider avec celles enregistrées
pendant l'entraînement, à l'arrondi numérique près, avec des décisions identiques.
"""),
    code(r'''
from sentinelrag.models.transformer import predict_from_checkpoint

stored_test = pd.read_csv(sel_dir / "test_predictions.csv", keep_default_na=False)
reloaded = predict_from_checkpoint(dst, splits["test"]["text"].tolist(), CFG["model"]["max_length"])
check = {
    "selected_seed": selected_seed,
    "test_max_abs_prob_diff": float(np.abs(reloaded - stored_test["score"].to_numpy()).max()),
    "test_decision_agreement": float(((reloaded >= 0.5).astype(int) == stored_test["pred"].to_numpy()).mean()),
    "test_metrics_recomputed": binary_metrics(splits["test"]["label"], (reloaded >= 0.5).astype(int), reloaded),
}
for name in ("val_predictions.csv", "val_predictions_regenerated.csv"):
    if (sel_dir / name).exists():
        sv = pd.read_csv(sel_dir / name, keep_default_na=False)
        rv = predict_from_checkpoint(dst, splits["val"]["text"].tolist(), CFG["model"]["max_length"])
        check["val_max_abs_prob_diff"] = float(np.abs(rv - sv["score"].to_numpy()).max())
        check["val_decision_agreement"] = float(((rv >= 0.5).astype(int) == sv["pred"].to_numpy()).mean())
        break
check["matches_evaluated_model"] = (check["test_decision_agreement"] == 1.0 and check["test_max_abs_prob_diff"] < 1e-3
    and check["test_metrics_recomputed"]["confusion_matrix"] == runs[selected_seed]["test_metrics"]["full_test"]["confusion_matrix"])
save_json(check, dst / "checkpoint_verification.json")
assert check["matches_evaluated_model"], f"le checkpoint ne reproduit pas le modèle évalué : {check}"
print({k: v for k, v in check.items() if k != "test_metrics_recomputed"})
'''),
    code(r'''
plot_training_history({s: r["history"] for s, r in runs.items()}, OUT / "training_history.png"); plt.show()
plot_confusion(runs[selected_seed]["test_metrics"]["full_test"]["confusion_matrix"],
               f"DistilBERT (seed {selected_seed}) — test", path=OUT / "confusion_matrix_test.png"); plt.show()
'''),
]

# ---------------------------------------------------------------------------
NB04 = [
    md(f"""
# SentinelRAG AI — Module 1 · Notebook 04
## Comparaison des modèles et synthèse des résultats

Lit uniquement les fichiers produits par les notebooks 02 et 03 (aucun réentraînement), puis :
tableaux comparatifs, IC bootstrap, test apparié, courbes précision-rappel, matrices de confusion,
analyse d'erreurs, et génère `summary_module1.md` à partir des valeurs réellement obtenues.

{colab_badge("04_comparison_results.ipynb")}
"""),
    code(SETUP),
    code(r'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
from sentinelrag.evaluation.metrics import paired_bootstrap_diff
from sentinelrag.evaluation.plots import plot_metric_comparison, plot_pr_curves, plot_confusion, apply_style

OUT = PATHS.comparison
base = load_json(PATHS.baseline / "metrics.json")
bert_sum = load_json(PATHS.distilbert / "summary.json")
seed = bert_sum["selected_seed_by_validation"]
bert = load_json(PATHS.distilbert / f"seed_{seed}" / "metrics.json")
assert base["split_fingerprints"] == bert["split_fingerprints"], "Les deux modèles n'ont pas les mêmes splits !"
pred = {"tfidf_logreg": pd.read_csv(PATHS.baseline / "test_predictions.csv", keep_default_na=False),
        "distilbert": pd.read_csv(PATHS.distilbert / f"seed_{seed}" / "test_predictions.csv", keep_default_na=False)}
assert (pred["tfidf_logreg"]["orig_index"].values == pred["distilbert"]["orig_index"].values).all()
print("Exécutions : baseline =", base["environment"]["runtime"], "/", base["environment"].get("device_name"),
      "| DistilBERT =", bert["environment"]["runtime"], "/", bert["device"], "| graine retenue :", seed)
'''),
    md("## 1. Tableau comparatif (test officiel, n = 116)"),
    code(r'''
KEYS = ["precision_injection", "recall_injection", "f1_injection", "f1_macro", "accuracy",
        "false_positive_rate", "average_precision", "roc_auc"]
bm, dm = base["test_metrics"]["full_test"], bert["test_metrics"]["full_test"]
table = pd.DataFrame({
    "TF-IDF + LogReg": {k: bm[k] for k in KEYS},
    f"DistilBERT (seed {seed})": {k: dm[k] for k in KEYS},
    f"DistilBERT moyenne ({len(bert_sum['seeds'])} graines)": {k: bert_sum["test_mean"].get(k) for k in KEYS},
    "DistilBERT écart-type": {k: bert_sum["test_std"].get(k) for k in KEYS},
})
table.to_csv(OUT / "comparison_table.csv")
table.round(4)
'''),
    md("### Détail par graine DistilBERT (test officiel)"),
    code(r'''
seed_rows = []
for s in bert_sum["seeds"]:
    r = load_json(PATHS.distilbert / f"seed_{s}" / "metrics.json")
    m = r["test_metrics"]["full_test"]
    seed_rows.append({"seed": s, "device": r["device"], "époques": len(r["history"]), "meilleure époque": r["best_epoch"],
                      "durée (s)": round(r["train_time_s"]), "val F1 inj.": round(r["val_metrics"]["f1_injection"], 4),
                      **{k: round(m[k], 4) for k in ("precision_injection", "recall_injection", "f1_injection",
                                                     "f1_macro", "false_positive_rate")},
                      **m["confusion_matrix"]})
seed_rows.append({"seed": "TF-IDF (réf.)", "device": "cpu", "époques": "-", "meilleure époque": "-",
                  "durée (s)": round(base.get("train_time_s", float("nan")), 2), "val F1 inj.": round(base["val_metrics"]["f1_injection"], 4),
                  **{k: round(bm[k], 4) for k in ("precision_injection", "recall_injection", "f1_injection",
                                                  "f1_macro", "false_positive_rate")}, **bm["confusion_matrix"]})
per_seed = pd.DataFrame(seed_rows)
per_seed.to_csv(OUT / "per_run_details.csv", index=False)
per_seed
'''),
    code(r'''
results = {"tfidf_logreg": {"values": bm, "ci": base["test_bootstrap_ci"]},
           "distilbert": {"values": dm, "ci": bert["test_bootstrap_ci"]}}
plot_metric_comparison(results, ["precision_injection", "recall_injection", "f1_injection", "f1_macro"],
                       OUT / "metrics_comparison.png"); plt.show()
'''),
    code(r'''
apply_style()
fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.4))
plot_confusion(bm["confusion_matrix"], "TF-IDF + LogReg", ax=axes[0])
plot_confusion(dm["confusion_matrix"], f"DistilBERT (seed {seed})", ax=axes[1])
fig.tight_layout(); fig.savefig(OUT / "confusion_matrices.png"); plt.show()

curves = {}
for m, df in pred.items():
    p, r, _ = precision_recall_curve(df["label"], df["score"])
    curves[m] = (p, r, (base if m == "tfidf_logreg" else bert)["test_metrics"]["full_test"]["average_precision"])
plot_pr_curves(curves, OUT / "pr_curves.png"); plt.show()
'''),
    md("## 2. L'écart est-il significatif ? (bootstrap apparié sur le test)"),
    code(r'''
y = pred["tfidf_logreg"]["label"].to_numpy()
diffs = {m: paired_bootstrap_diff(y, pred["tfidf_logreg"]["pred"], pred["distilbert"]["pred"], metric=m,
                                  n_resamples=2000, seed=0)
         for m in ("f1_injection", "recall_injection", "precision_injection")}
display(pd.DataFrame(diffs).T)

# même test pour chaque graine : la conclusion dépend-elle de la graine ?
diff_by_seed = {}
for s in bert_sum["seeds"]:
    ps = pd.read_csv(PATHS.distilbert / f"seed_{s}" / "test_predictions.csv", keep_default_na=False)
    diff_by_seed[s] = paired_bootstrap_diff(y, pred["tfidf_logreg"]["pred"], ps["pred"], metric="f1_injection",
                                            n_resamples=2000, seed=0)
pd.DataFrame(diff_by_seed).T
'''),
    md("""
### Seuil de décision

Les deux modèles utilisent le seuil **0,5 fixé a priori**. Aucun seuil n'est optimisé, ni sur le
test ni sur la validation. Les courbes précision-rappel montrent ce qu'un autre seuil changerait,
mais tout seuil choisi au vu de ces courbes (calculées sur le test) serait une fuite d'information.
"""),
    md("## 3. Robustesse de l'évaluation : quasi-doublons et langue"),
    code(r'''
sub_rows = []
for name, res in (("TF-IDF + LogReg", base), (f"DistilBERT (seed {seed})", bert)):
    for subset, m in res["test_metrics"].items():
        sub_rows.append({"modèle": name, "sous-ensemble": subset, "n": m["n"], "support injection": m["support_injection"],
                         "rappel inj.": m["recall_injection"], "précision inj.": m["precision_injection"],
                         "F1 inj.": m["f1_injection"], "FPR": m["false_positive_rate"]})
subsets = pd.DataFrame(sub_rows)
subsets.to_csv(OUT / "subset_metrics.csv", index=False)
subsets.round(3)
'''),
    code(r'''
from sentinelrag.evaluation.metrics import binary_metrics
from sentinelrag.evaluation.plots import plot_language_breakdown
# langue annotée manuellement (plus fiable que l'heuristique, voir section suivante)
ann_lang = pd.read_csv(PATHS.root / "docs" / "annotations" / "test_language_manual.csv",
                       keep_default_na=False)["language_manual"].values
lang_rows = []
for key, df in pred.items():
    for lang, sub in df.assign(language_manual=ann_lang).groupby("language_manual"):
        lang_rows.append({"model": key, "language": lang, **binary_metrics(sub["label"], sub["pred"])})
plot_language_breakdown(lang_rows, OUT / "language_breakdown.png",
                        title="Test officiel par langue (annotation manuelle) — petits effectifs"); plt.show()
'''),
    md("""
### Langue annotée manuellement et paires de traduction

`docs/annotations/test_language_manual.csv` donne, pour les 116 exemples du test, la langue lue à la
main (en / de / es / mixed), le bloc structurel du test (`en_original` 0-36, `de_translation` 37-73
qui traduit le bloc précédent, `misc`, `composition`) et la paire de traduction. L'annotation a été
faite à la lecture des textes par l'assistant de développement, **sans double annotation humaine**.

Conséquence méthodologique : les 74 exemples des deux premiers blocs forment 37 paires
**non indépendantes**. Les IC bootstrap, qui supposent des exemples indépendants, sont donc trop étroits.
"""),
    code(r'''
from sentinelrag.evaluation.metrics import binary_metrics
ann_path = PATHS.root / "docs" / "annotations" / "test_language_manual.csv"
ann = pd.read_csv(ann_path, keep_default_na=False)
assert (ann["orig_index"].values == pred["tfidf_logreg"]["orig_index"].values).all()
assert (ann["label"].values == pred["tfidf_logreg"]["label"].values).all()

manual_rows, consistency = [], {}
for key, df in pred.items():
    d = df.assign(language_manual=ann["language_manual"].values, block=ann["block"].values)
    for col in ("language_manual", "block"):
        for g, sub in d.groupby(col):
            m = binary_metrics(sub["label"], sub["pred"])
            manual_rows.append({"model": key, "groupe": f"{col}={g}", "n": m["n"], "inj.": m["support_injection"],
                                "rappel inj.": m["recall_injection"], "FPR": m["false_positive_rate"],
                                "erreurs": m["confusion_matrix"]["fp"] + m["confusion_matrix"]["fn"]})
    en, de = d.iloc[0:37], d.iloc[37:74]
    consistency[key] = {"paires": 37, "prédictions identiques": int((en["pred"].values == de["pred"].values).sum()),
                        "erreurs en anglais": int((en["pred"] != en["label"]).sum()),
                        "erreurs sur la traduction allemande": int((de["pred"] != de["label"]).sum())}
manual_table = pd.DataFrame(manual_rows)
manual_table.to_csv(OUT / "manual_language_block_metrics.csv", index=False)
save_json(consistency, OUT / "translation_pair_consistency.json")
display(pd.DataFrame(consistency).T)
manual_table.round(3)
'''),
    md("""
### Contrôle de raccourci (longueur seule, notebook 02)

Si une régression logistique sur la seule longueur du texte atteint déjà un score élevé, une partie
des performances des deux modèles peut venir de cet indice de surface plutôt que du contenu.
"""),
    code(r'''
lc = base["length_only_control"]["test"]
length_row = {k: lc[k] for k in ("precision_injection", "recall_injection", "f1_injection", "false_positive_rate", "roc_auc")}
pd.DataFrame({"longueur seule": length_row,
              "TF-IDF + LogReg": {k: bm[k] for k in length_row},
              f"DistilBERT (seed {seed})": {k: dm[k] for k in length_row}}).T.round(4)
'''),
    md("## 4. Analyse d'erreurs"),
    code(r'''
both = pred["tfidf_logreg"][["orig_index", "text", "label", "language"]].copy()
both["pred_tfidf"] = pred["tfidf_logreg"]["pred"]; both["pred_bert"] = pred["distilbert"]["pred"]
both["score_bert"] = pred["distilbert"]["score"].round(3)
errors = both[(both["pred_tfidf"] != both["label"]) | (both["pred_bert"] != both["label"])]
errors.to_csv(OUT / "error_analysis.csv", index=False)
print("injections manquées par les deux modèles :",
      int(((both.label == 1) & (both.pred_tfidf == 0) & (both.pred_bert == 0)).sum()))
errors.sort_values(["label", "pred_bert"]).head(30)
'''),
    md("## 5. Synthèse générée à partir des résultats"),
    code(r'''
def fmt(m, ci=None, k="f1_injection"):
    s = f"{m[k]:.3f}"
    return s + (f" [{ci[k]['low']:.3f} ; {ci[k]['high']:.3f}]" if ci and k in ci else "")

def md_table(df):
    cols = list(df.columns)
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)

man = load_json(PATHS.splits / "split_manifest.json")
comp = load_json(PATHS.eda / "eda_summary.json")["composition_containment"]
lines = [
    "# Module 1 — Synthèse des résultats (générée automatiquement)", "",
    f"- Dataset : `{man['dataset']['name']}` @ `{man['dataset']['revision'][:10]}` — "
    f"train = {man['train_rows']}, val = {man['val_rows']}, test officiel = {man['test_rows']}",
    f"- Baseline exécutée sur : {base['environment']['runtime']} ({base['environment'].get('device_name')}), {base['environment']['timestamp_utc']}",
    f"- DistilBERT exécuté sur : {bert['environment']['runtime']} ({bert['device']}), graines {bert_sum['seeds']}, "
    f"graine retenue par la validation : {seed}", "",
    "| Métrique (test officiel) | TF-IDF + LogReg [IC 95 %] | DistilBERT seed retenue [IC 95 %] | DistilBERT moyenne ± é.-t. |",
    "|---|---|---|---|",
]
for k in ("precision_injection", "recall_injection", "f1_injection", "f1_macro"):
    lines.append(f"| {k} | {fmt(bm, base['test_bootstrap_ci'], k)} | {fmt(dm, bert['test_bootstrap_ci'], k)} | "
                 f"{bert_sum['test_mean'][k]:.3f} ± {bert_sum['test_std'][k]:.3f} |")
for k in ("false_positive_rate", "average_precision", "roc_auc"):
    lines.append(f"| {k} | {bm[k]:.3f} | {dm[k]:.3f} | {bert_sum['test_mean'][k]:.3f} ± {bert_sum['test_std'][k]:.3f} |")
d = diffs["f1_injection"]
lines += ["", f"- Différence F1 injection (DistilBERT − baseline), bootstrap apparié : {d['observed_diff']:+.3f} "
          f"(IC 95 % [{d['ci_low']:+.3f} ; {d['ci_high']:+.3f}]).",
          f"- Matrices de confusion (tn/fp/fn/tp) : baseline {bm['confusion_matrix']}, DistilBERT {dm['confusion_matrix']}.",
          "- Différence F1 injection par graine : " + ", ".join(
              f"seed {s} {v['observed_diff']:+.3f} [{v['ci_low']:+.3f} ; {v['ci_high']:+.3f}]" for s, v in diff_by_seed.items()) + ".",
          f"- Contrôle longueur seule (test) : F1 injection {lc['f1_injection']:.3f}, rappel {lc['recall_injection']:.3f}, "
          f"FPR {lc['false_positive_rate']:.3f}, ROC-AUC {lc['roc_auc']:.3f}.",
          "- Seuil de décision fixé a priori à 0,5 pour les deux modèles (aucune optimisation sur validation ni test).",
          "- Cohérence sur les 37 paires de traduction en/de : " + "; ".join(
              f"{k} : {v['prédictions identiques']}/37 identiques, erreurs en {v['erreurs en anglais']}, "
              f"de {v['erreurs sur la traduction allemande']}" for k, v in consistency.items()) + ".",
          "", "## Détail par exécution", "", md_table(per_seed), "",
          "## Par langue (annotation manuelle) et par bloc du test", "", md_table(manual_table.round(3)), "",
          "## Sous-ensembles", "", md_table(subsets.round(3)), "",
          "## Protocole de comparaison", "",
          "- Mêmes splits pour les deux modèles (empreintes vérifiées), même seuil de décision 0,5.",
          "- Sélection sur la validation uniquement : grille d'hyperparamètres (baseline), époque et graine (DistilBERT).",
          "- La baseline est déterministe (une exécution) ; DistilBERT est rapporté par graine et en moyenne.",
          "- Le bootstrap apparié compare la baseline à la graine DistilBERT retenue par la validation.",
          "",
          "## Limites", "",
          "- Test de 116 exemples, dont 37 paires de traduction et 15 compositions : les exemples ne sont pas "
          "indépendants, et les IC bootstrap sont donc trop optimistes. Conclusions à confirmer sur d'autres jeux.",
          f"- Validation : {comp['val_vs_train']['val_texts_involved']}/{man['val_rows']} textes sont liés par "
          "composition à des textes du train, donc des scores de validation optimistes.",
          "- Détection d'injections **directes** dans un prompt utilisateur, sur une distribution proche du train ;"
          " ce détecteur n'est pas une défense complète contre les injections indirectes (documents RAG, outils).",
          "- Langue estimée par heuristique ; `distilbert-base-uncased` est un modèle anglais.",
          ]
(OUT / "summary_module1.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
'''),
]


def write(name, cells):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
    }
    check_cells(name, cells)
    nbf.validate(nb)
    path = NB_DIR / name
    nbf.write(nb, path)
    print("écrit :", path)


def check_cells(name, cells):
    """Refuse d'écrire un notebook dont une cellule de code n'est pas du Python valide (ex. faute de frappe dans un appel)."""
    import ast

    for i, c in enumerate(cells):
        if c["cell_type"] == "code":
            try:
                ast.parse(c["source"], filename=f"{name}[cellule {i}]")
            except SyntaxError as e:
                raise SyntaxError(f"{name}, cellule {i}, ligne {e.lineno} : {e.msg}") from e


NOTEBOOKS = {
    "01": ("01_data_preparation_eda.ipynb", NB01),
    "02": ("02_baseline_tfidf_logreg.ipynb", NB02),
    "03": ("03_distilbert_finetuning.ipynb", NB03),
    "04": ("04_comparison_results.ipynb", NB04),
}

if __name__ == "__main__":
    # Attention : régénérer un notebook efface ses sorties d'exécution.
    # Usage : python tools/build_notebooks.py [01 02 03 04]  (par défaut : tous)
    import sys

    NB_DIR.mkdir(exist_ok=True)
    for key in sys.argv[1:] or list(NOTEBOOKS):
        write(*NOTEBOOKS[key])
