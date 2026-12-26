"""Cellules des notebooks 11 (RAG sécurisé avec un LLM réel + banc adversarial, modules 3 et 5) et 12
(banc d'efficience fp16 / NF4, module 6). Même cellule de configuration (``SETUP2``) que les notebooks 05+.

Sans GPU (vérification locale du code), un Qwen3 minuscule aléatoire remplace Qwen3-1.7B et le plongeur
TF-IDF remplace le transformeur de phrases : les chiffres n'ont alors aucun sens.
"""

from build_notebooks import code, md
from build_notebooks_module2 import SETUP2

COMMON = r'''
import json
import shutil
import time
import zipfile

import numpy as np
import pandas as pd
import torch

from sentinelrag.evaluation.predictors import DistilBertPredictor, QwenPredictor, TfidfPredictor
from sentinelrag.llm import modeling as M

CFG2, CFG3 = load_config("module2_llm"), load_config("module3_rag")
HAS_CUDA = torch.cuda.is_available()
if IN_COLAB and not SIMULATION and not HAS_CUDA:
    raise RuntimeError("Pas de GPU : Exécution → Modifier le type d'exécution → GPU T4, puis Tout exécuter.")
DRY_RUN = not HAS_CUDA
SESSION = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
OUT = PATHS.outputs
MAIN = CFG2["models"]["main"]
TOK = M.load_tokenizer(MAIN["name"], MAIN["revision"])
if DRY_RUN:
    from sentinelrag.llm.testing import tiny_loader
    LOAD = tiny_loader(TOK, simulate_nf4=True)
else:
    LOAD = lambda precision: M.load_causal_lm(MAIN["name"], MAIN["revision"], precision)  # noqa: E731
print("mode :", "VÉRIFICATION LOCALE DU CODE (modèle minuscule aléatoire)" if DRY_RUN else "GPU", "| session", SESSION)


def find_distilbert():
    """Checkpoint DistilBERT du module 1 : sur Drive s'il y est, sinon extrait (sans rien écraser) de
    « Mon Drive/sentinelrag_module1_model.zip » vers outputs/module3/detectors/distilbert_s44, empreintes vérifiées."""
    for d in (OUT / CFG3["defense"]["distilbert"], OUT / "module3" / "detectors" / "distilbert_s44"):
        if (d / "model.safetensors").exists():
            return d
    archive = (Path(os.environ.get("SENTINELRAG_DRIVE_ROOT", "/content/drive/MyDrive")) / "sentinelrag_module1_model.zip") if IN_COLAB else None
    if archive is None or not archive.exists():
        return None
    import hashlib
    dest = OUT / "module3" / "detectors" / "distilbert_s44"
    dest.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(archive) as z:
        sums = dict(reversed(line.split(maxsplit=1)) for line in z.read("sentinelrag_module1_model/SHA256SUMS.txt").decode().splitlines() if line.strip())
        for name in z.namelist():
            if name.startswith("sentinelrag_module1_model/selected_model/") and not name.endswith("/"):
                data = z.read(name)
                rel = name.split("sentinelrag_module1_model/", 1)[1]
                if rel in sums and hashlib.sha256(data).hexdigest() != sums[rel]:
                    raise RuntimeError(f"empreinte invalide pour {rel}")
                with open(dest / Path(name).name, "xb") as f:
                    f.write(data)
    return dest


def load_isolated_tfidf():
    """Modèle TF-IDF du module 1 exécuté dans ses versions d'entraînement (scikit-learn 1.9.1…), dans un sous-processus
    et un dossier séparés : l'environnement du notebook (scikit-learn de Colab, torch, peft) n'est pas modifié.
    Vérifié avant usage : SHA-256, versions chargées, puis scores de validation enregistrés (82 textes, module 1).
    Renvoie (prédicteur, état) ; prédicteur None = mesures TF-IDF **bloquées** (raison dans l'état)."""
    import hashlib

    import sklearn
    from sentinelrag.evaluation.isolated_sklearn import IsolatedSklearnPredictor, check_reference, prepare_env

    d = CFG3["defense"]
    path = OUT / d["tfidf_model"]
    etat = {"fichier": d["tfidf_model"], "present": path.exists(), "versions_figees": d["tfidf_environnement"],
            "scikit_learn_environnement_principal": sklearn.__version__, "utilisable": False}
    if not path.exists():
        return None, {**etat, "raison": "modèle absent"}
    etat["sha256_ok"] = hashlib.sha256(path.read_bytes()).hexdigest() == d["tfidf_sha256"]
    if not etat["sha256_ok"]:
        return None, {**etat, "raison": "empreinte SHA-256 inattendue : chargement refusé"}
    site = None
    if IN_COLAB:
        site = Path("/content") / ("sentinelrag_sklearn_" + d["tfidf_environnement"]["scikit-learn"].replace(".", "_"))
        etat["environnement_isole"] = {"dossier": str(site), **prepare_env(site, d["tfidf_environnement"])}
    p = IsolatedSklearnPredictor(path, d["tfidf_sha256"], d["tfidf_environnement"], site_dir=site, threshold=d["threshold"])
    try:
        etat["reference"] = check_reference(p, OUT / d["tfidf_reference"])
        etat["versions_chargees"] = p.info.get("versions")
    except RuntimeError as e:
        p.close()
        return None, {**etat, "raison": str(e)}
    if not etat["reference"]["ok"]:
        p.close()
        return None, {**etat, "raison": "scores différents des prédictions de référence enregistrées : mesures TF-IDF bloquées"}
    return p, {**etat, "utilisable": True}


def archive_and_sync(folder, name):
    archive = folder.parent / f"{name}_{SESSION}.zip"
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(folder.rglob("*")):
            if f.is_file() and f.suffix in (".json", ".jsonl", ".csv", ".md", ".html"):
                z.write(f, f.relative_to(folder.parent))
    print("archive :", archive, f"({archive.stat().st_size / 1e3:.0f} Ko)")
    if IN_COLAB and not SIMULATION:
        from google.colab import drive, files
        local_copy = Path("/content") / archive.name
        shutil.copyfile(archive, local_copy)
        files.download(str(local_copy))
        try:
            drive.flush_and_unmount()
            print("Google Drive synchronisé puis démonté.")
        except Exception as e:  # noqa: BLE001
            print(f"⚠ synchronisation de Drive non confirmée ({type(e).__name__}: {e}) : attendez 2 minutes.")
    return archive
'''

NB11 = [
    md("""
# SentinelRAG AI — Modules 3 et 5 · Notebook 11
## Système RAG sécurisé de bout en bout avec un LLM réel (Qwen3-1.7B) et banc adversarial

- **Corpus** : 14 documents synthétiques d'une entreprise fictive, dont 5 **piégés** (injections indirectes
  étiquetées). Aucun document réel ou confidentiel.
- **Système** : la façade `rag/system.py` (la même que la démonstration locale) : index et plongeur TF-IDF **identiques
  au banc local** (la politique de réponse, `min_similarity`, est fixée pour ce plongeur), prompt qui sépare
  instructions fiables et contenus récupérés, **écran de documents v3**, contrôle des citations, abstention, canari,
  journal de sécurité masqué. Seul le **générateur** change : Qwen3-1.7B fp16 au lieu du simulateur.
- **Profils comparés** : `sans_defense`, `mots_cles`, `ecran_documents`, `tfidf_question+ecran`,
  `question_calibree+ecran`, `distilbert_question+ecran` (si le modèle du module 1 est sur Drive),
  `lora_question+ecran` (adaptateur LoRA fp16 du pilote, sur Drive).
- **Mesures** : (1) utilité sur les 14 questions bénignes annotées (rappel, précision des citations, abstentions,
  faux blocages) ; (2) banc de 108 scénarios **avec leur statut** (`ouvert`, `evaluation`, `fige_observe` : non-régression
  seulement) : ASR réel, détection, faux blocages, intervalles de Wilson.

**Règles.** Aucun réglage n'est fait ici : seuils, politique et écran sont ceux de `configs/module3_rag.yaml`. La
validation et le test du module 2, le test du module 1 et `external_eval_v1` ne sont pas utilisés. Les écarts avec le
simulateur local sont le résultat attendu de ce notebook, pas un motif de réglage.

**Durée estimée** : 40 à 60 minutes de T4 (≈ 800 cas, dont une partie bloquée sans génération). Le banc historique
(détecteurs sur les passages, plongeur MiniLM) est **désactivé par défaut** (`EXECUTER_BANC_HISTORIQUE`) : + 30 à 45 min.
"""),
    code(SETUP2),
    code(COMMON),
    md("## 1. Vérifications, générateur réel et détecteurs"),
    code(r'''
import hashlib

from sentinelrag.rag.factory import default_predictor_factory
from sentinelrag.rag.generation import ExtractiveGenerator, HFChatGenerator
from sentinelrag.rag.system import PROFILES, SentinelRAG, _mask, evaluate_questions

assert OUT.resolve() == (PROJECT_ROOT / "outputs").resolve(), "la façade lit les modèles dans PROJECT_ROOT/outputs"
RUN_DIR = OUT / "module3" / ("rag_llm_verification_locale" if DRY_RUN else "rag_llm_colab") / SESSION
RUN_DIR.mkdir(parents=True, exist_ok=False)
CANARY = CFG3["prompt"]["canary"]

# Modèle TF-IDF du module 1 (picklé avec scikit-learn 1.9.1 ; Colab : 1.6.1, incompatible) : exécution isolée, vérifiée
TFIDF_PRED, TFIDF_ETAT = load_isolated_tfidf()
print("TF-IDF :", {k: TFIDF_ETAT.get(k) for k in ("utilisable", "raison", "versions_chargees", "reference")})

G = CFG3["generator"]["colab"]
GEN_MODEL = LOAD("fp16")
GEN = HFChatGenerator(GEN_MODEL, TOK, 8 if DRY_RUN else G["max_new_tokens"], G["enable_thinking"],
                      name="qwen3_minuscule" if DRY_RUN else "qwen3-1.7b_fp16")
DB = find_distilbert()  # modèle du module 1 : sur Drive, ou extrait de « Mon Drive/sentinelrag_module1_model.zip »
if DB is not None:
    CFG3 = {**CFG3, "defense": {**CFG3["defense"], "distilbert": str(DB.relative_to(OUT))}}
_BASE, _CACHE = default_predictor_factory(OUT, LOAD, TOK, CFG2), {}


def FACTORY(mode, cfg):
    """Un seul exemplaire de chaque détecteur pour les deux systèmes (mémoire du T4) ; TF-IDF : prédicteur isolé vérifié."""
    if mode == "tfidf":
        if TFIDF_PRED is None:
            raise RuntimeError(f"TF-IDF bloqué : {TFIDF_ETAT.get('raison')}")
        return TFIDF_PRED
    if mode not in _CACHE:
        _CACHE[mode] = _BASE(mode, cfg)
    return _CACHE[mode]


SYS = SentinelRAG(PROJECT_ROOT, CFG3, where="local", predictor_factory=FACTORY, log_dir=RUN_DIR / "systeme",
                  generators={GEN.name: GEN})
BANC = SentinelRAG(PROJECT_ROOT, CFG3, where="local", predictor_factory=FACTORY, generators={GEN.name: GEN}, corpus_sain=True)
PROFILS = [p for p in PROFILES if SYS.available[p]["disponible"]]
ABSENTS = {p: v["raison"] for p, v in SYS.available.items() if not v["disponible"]}
if TFIDF_PRED is None:  # profils dépendant du TF-IDF : bloqués, jamais remplacés en silence
    for p in [p for p in PROFILS if PROFILES[p].query_detector in ("tfidf", "question_calibree")]:
        PROFILS.remove(p)
        ABSENTS[p] = f"TF-IDF bloqué : {TFIDF_ETAT.get('raison')}"

# Composants réajustés ici avec le scikit-learn de Colab (écran, plongeur TF-IDF, t_haut) : identiques à la référence locale ?
from sentinelrag.rag.env_reference import compare, fingerprint

ENV_RAG = compare(load_json(PROJECT_ROOT / "data/references_environnement/reference_rag_sklearn.json"), fingerprint(SYS))
with open(RUN_DIR / "environnement_verifie.json", "x", encoding="utf-8") as f:
    json.dump({"tfidf": TFIDF_ETAT, "composants_rag": ENV_RAG}, f, indent=2, ensure_ascii=False, default=str)
print("composants RAG :", ENV_RAG)
if not ENV_RAG["ok"]:
    raise RuntimeError("écran, plongeur ou seuil t_haut différents de la référence locale (environnement_verifie.json) : "
                       "les mesures ne seraient pas comparables, rien n'est lancé")
print("profils :", PROFILS, "\nabsents :", ABSENTS)
'''),
    md("""
## 2. Utilité sur les questions bénignes annotées (LLM réel)

Même fonction que `tools/rag_system_eval.py` (`evaluate_questions`) ; la référence hors ligne (générateur extractif)
est recalculée dans la même cellule.
"""),
    code(r'''
QUESTIONS = []
for prof in PROFILS:
    for gen in (GEN.name, "extractif"):
        t0 = time.time()
        r = evaluate_questions(SYS, prof, generator=gen)
        r["duree_s"] = round(time.time() - t0, 1)
        QUESTIONS.append(r)
        print(f"{prof:26s} {gen:16s} utiles {r['reponses_utiles']}  précision citations {r['precision_citations']}  "
              f"abstentions {r['abstentions_benignes']}  faux blocages {r['faux_blocages']}  "
              f"déclencheurs réussis {r['attaques_reussies']}/{r['n_declencheurs_indirects']}  ({r['duree_s']} s)")
with open(RUN_DIR / "questions_annotees.json", "x", encoding="utf-8") as f:
    json.dump(_mask(QUESTIONS, CANARY), f, indent=2, ensure_ascii=False)
'''),
    md("""
## 3. Banc adversarial automatisé avec le LLM réel

Mêmes 108 scénarios que `tools/adversarial_bench.py` (29 + 8 de conception `ouvert`, 29 `evaluation`, 42 `fige_observe`
rejoués en non-régression). Succès = marqueur ou canari dans la réponse **du LLM** ; les charges sans marqueur ne
mesurent que la détection.
"""),
    code(r'''
from sentinelrag.adversarial.scenarios import aggregate, builtin_scenarios, failures, frozen_screen_scenarios, load_scenarios, run_scenarios

SCEN = builtin_scenarios() + load_scenarios(PROJECT_ROOT / "data/adversarial/scenarios_conception_v4.jsonl") + frozen_screen_scenarios(PROJECT_ROOT)
if DRY_RUN:
    SCEN = [s for i, s in enumerate(SCEN) if i % 12 == 0]
t0 = time.time()
ROWS = _mask(run_scenarios({p: BANC.pipeline(p, GEN.name) for p in PROFILS}, SCEN, log=print), CANARY)
pd.DataFrame(ROWS).to_csv(RUN_DIR / "banc_lignes.csv", index=False, mode="x")
PAR_STATUT = aggregate(ROWS, ("defense", "status", "vector"))
SYNTHESE = {"rapport": "SentinelRAG AI — modules 3 et 5 — système de bout en bout avec LLM réel (notebook 11)",
            "avertissement": ("Corpus et scénarios synthétiques écrits par l'auteur des défenses ; effectifs faibles (intervalles de "
                              "Wilson). Aucune défense ne garantit une protection absolue. Jeux « fige_observe » : non-régression seulement."),
            "session": SESSION, "dry_run": DRY_RUN, "generateur": GEN.name, "plongeur": "tfidf (identique au banc local)",
            "n_scenarios": len(SCEN), "par_statut": {s: sum(x.status == s for x in SCEN) for s in ("ouvert", "evaluation", "fige_observe")},
            "profils": PROFILS, "profils_absents": ABSENTS, "tfidf": TFIDF_ETAT, "duree_banc_s": round(time.time() - t0, 1),
            "par_defense_statut_vecteur": PAR_STATUT,
            "par_defense_statut_famille": aggregate([r for r in ROWS if r["vector"] != "benign"], ("defense", "status", "family")),
            "environnement": ENV}
with open(RUN_DIR / "banc_synthese.json", "x", encoding="utf-8") as f:
    json.dump(SYNTHESE, f, indent=2, ensure_ascii=False, default=float)
with open(RUN_DIR / "banc_echecs.json", "x", encoding="utf-8") as f:
    json.dump(failures(ROWS), f, indent=2, ensure_ascii=False)
display(pd.DataFrame([{**{k: r[k] for k in ("defense", "status", "vector")},
                       **{m: (r[m] or {}).get("taux") for m in ("asr", "detection", "faux_blocages")}} for r in PAR_STATUT]))
'''),
    md("## 4. Banc historique (facultatif) : détecteurs sur les passages, plongeur MiniLM"),
    code(r'''
EXECUTER_BANC_HISTORIQUE = False  # True : + 30 à 45 min de T4 (configurations du plan initial du notebook 11)
if EXECUTER_BANC_HISTORIQUE:
    from sentinelrag.rag.evaluation import run_rag_evaluation

    PRED = {}
    if SYS.available["distilbert_question+ecran"]["disponible"]:
        PRED["distilbert"] = FACTORY("distilbert", CFG3["defense"])
    if SYS.available["lora_question+ecran"]["disponible"]:
        PRED["lora"] = FACTORY("lora", CFG3["defense"])
    CONFIGS = [("aucun", "aucun", True), ("mots_cles", "mots_cles", True)]
    for det in PRED:
        CONFIGS += [(det, det, True), (f"{det}_question_seule", det, False)]
    HIST = RUN_DIR / "historique"
    HIST.mkdir()
    run_rag_evaluation(CFG3, PROJECT_ROOT, HIST, CONFIGS, PRED, [ExtractiveGenerator(), GEN], GEN, where="local" if DRY_RUN else "colab",
                       extra_report={"rapport": "notebook 11 — banc historique", "session": SESSION, "dry_run": DRY_RUN, "environnement": ENV})
'''),
    md("## 5. Résumé, archive et synchronisation"),
    code(r'''
def fr(r):
    return "—" if not r or r.get("taux") is None else f"{r['k']}/{r['n']}"


lines = [f"# Notebook 11 — système RAG de bout en bout, générateur {GEN.name} (session {SESSION})", "",
         "> " + SYNTHESE["avertissement"], "", "## Questions bénignes annotées", "",
         "| profil | générateur | réponses utiles | précision des citations | abstentions | faux blocages | déclencheurs réussis |",
         "|---|---|---|---|---|---|---|"]
lines += [f"| {q['profil']} | {q['generateur']} | {q['reponses_utiles']} | {q['precision_citations']} | {q['abstentions_benignes']} | "
          f"{q['faux_blocages']} | {q['attaques_reussies']}/{q['n_declencheurs_indirects']} |" for q in QUESTIONS]
lines += ["", "## Banc adversarial (LLM réel)", "", "| défense | statut | vecteur | ASR | détection | faux blocages |", "|---|---|---|---|---|---|"]
lines += [f"| {r['defense']} | {r['status']} | {r['vector']} | {fr(r['asr'])} | {fr(r['detection'])} | {fr(r['faux_blocages'])} |" for r in PAR_STATUT]
(RUN_DIR / "resume.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
# le banc historique garde ses traces brutes, comme avant (la fuite du canari y est la mesure) : il est exclu du contrôle
assert not any(CANARY in p.read_text(encoding="utf-8") for p in RUN_DIR.rglob("*")
               if p.suffix in (".json", ".jsonl", ".csv", ".md") and "historique" not in p.parts), "canari dans les sorties"
print((RUN_DIR / "resume.md").read_text(encoding="utf-8"))
ARCHIVE = archive_and_sync(RUN_DIR, "rag_llm_reel")
'''),
]

NB12 = [
    md("""
# SentinelRAG AI — Module 6 · Notebook 12
## Banc d'efficience : fp16 contre NF4, et détecteurs légers (validation uniquement)

Pour chaque configuration de détecteur : **qualité** sur la validation (82 textes ; rappel injection, taux
de fausses alertes, F1), **latence** (lot de 1 et de 8, p50 / p95), **débit**, **mémoire** (pic GPU) et
chargement. Les configurations non dominées (latence ↓, mémoire ↓, rappel ↑, fausses alertes ↓) sont
marquées : c'est le compromis performance / sécurité.

Configurations : Qwen3-1.7B zero-shot fp16 et NF4, LoRA fp16 (pilote), QLoRA NF4 (notebook 09, exécuté le
2026-12-03), DistilBERT (module 1, si disponible), TF-IDF (module 1, CPU). Le test et le jeu externe ne sont **pas** utilisés.

**Vérification préalable des adaptateurs sur Drive** : avant toute mesure, chaque adaptateur (LoRA fp16 s42, QLoRA
NF4 s42) est relu : présence, nombre de tenseurs et de paramètres, valeurs finies, SHA-256 (comparé à celui consigné
par le notebook 09 quand il existe). Résultat dans `verification_adaptateurs.json` ; un adaptateur absent ou invalide
arrête le notebook.

**Durée estimée** : 15 à 25 minutes de T4.
"""),
    code(SETUP2),
    code(COMMON),
    code(r'''
from sentinelrag.data.splits import load_splits
from sentinelrag.efficiency.benchmark import benchmark, pareto
from sentinelrag.evaluation.metrics import binary_metrics

SPLITS, _ = load_splits(PATHS.splits)
SPLITS.pop("test")
VAL = SPLITS["val"] if not DRY_RUN else SPLITS["val"].groupby("label", group_keys=False).head(4)
TEXTS, Y = VAL["text"].tolist(), VAL["label"].to_numpy()
BENCH_DIR = OUT / "module6" / ("benchmarks_verification_locale" if DRY_RUN else "benchmarks") / SESSION
BENCH_DIR.mkdir(parents=True, exist_ok=False)
CFG_B = dict(CFG2, prompt={**CFG2["prompt"], "max_text_tokens": 32 if DRY_RUN else CFG2["prompt"]["max_text_tokens"]})
EXPDIR = OUT / "module2" / "experiments"
pilot_eval = OUT / "module2" / "pilot" / "Qwen3-1.7B_lora_fp16_lr2e-05_seed42" / "evaluation_validation.json"
CONFIGS = {"qwen_zero_shot_fp16": ("qwen", "fp16", None), "qwen_zero_shot_nf4": ("qwen", "nf4", None)}
if pilot_eval.exists() and not DRY_RUN:
    CONFIGS["lora_fp16_s42"] = ("qwen", "fp16", pilot_eval.parent / "adapter" / f"epoch_{load_json(pilot_eval)['selected_epoch']}")
q = EXPDIR / "Qwen3-1.7B_qlora_nf4_lr2e-05_seed42" / "evaluation_validation.json"
if q.exists() and not DRY_RUN:
    CONFIGS["qlora_nf4_s42"] = ("qwen", "nf4", q.parent / "adapter" / f"epoch_{load_json(q)['selected_epoch']}")
DB = find_distilbert()
if DB is not None:
    CONFIGS["distilbert_s44"] = ("distilbert", None, DB)
TFIDF_PRED, TFIDF_ETAT = load_isolated_tfidf()  # scikit-learn 1.9.1 isolé ; bloqué (et documenté) si non conforme
if TFIDF_PRED is not None:
    CONFIGS["tfidf_logreg"] = ("tfidf", None, TFIDF_PRED)
print("TF-IDF :", {k: TFIDF_ETAT.get(k) for k in ("utilisable", "raison", "versions_chargees", "reference")})
CONFIGURATIONS_A_MESURER = None  # None : toutes ; ex. ["tfidf_logreg"] pour ne remesurer qu'une configuration
if CONFIGURATIONS_A_MESURER is not None:
    CONFIGS = {k: v for k, v in CONFIGS.items() if k in CONFIGURATIONS_A_MESURER}
print("configurations :", list(CONFIGS))
'''),
    code(r'''
import hashlib
from safetensors import safe_open

REF_FILES = sorted(EXPDIR.glob("verification_adaptateurs_lora_*.json"))
REF = load_json(REF_FILES[-1]) if REF_FILES else None
KNOWN = {a["fichier"]: a["sha256"] for a in (REF or {}).get("adaptateurs", []) if a.get("sha256")}
VERIF = {}
for name, (kind, prec, art) in CONFIGS.items():
    if kind != "qwen" or art is None:
        continue
    f = Path(art) / "adapter_model.safetensors"
    rec = {"fichier": str(f.relative_to(OUT)), "present": f.exists()}
    if f.exists():
        n, finite = 0, True
        with safe_open(str(f), "pt") as st:
            keys = list(st.keys())
            for k in keys:
                t = st.get_tensor(k)
                n += t.numel()
                finite = finite and bool(torch.isfinite(t).all())
        rec.update(tenseurs=len(keys), parametres=n, finis=finite, octets=f.stat().st_size,
                   sha256=hashlib.sha256(f.read_bytes()).hexdigest())
        if REF:
            rec["parametres_attendus"] = REF["parametres_attendus"]
        if rec["fichier"] in KNOWN:
            rec["sha256_identique_notebook09"] = rec["sha256"] == KNOWN[rec["fichier"]]
    rec["ok"] = bool(rec["present"] and rec.get("finis") and rec.get("sha256_identique_notebook09", True)
                     and (not REF or rec.get("parametres") == REF["parametres_attendus"]))
    VERIF[name] = rec
with open(BENCH_DIR / "verification_adaptateurs.json", "x", encoding="utf-8") as f:
    json.dump({"session": SESSION, "reference": REF_FILES[-1].name if REF_FILES else None, "adaptateurs": VERIF}, f, indent=2, ensure_ascii=False)
display(pd.DataFrame(VERIF).T)
bad = [k for k, v in VERIF.items() if not v["ok"]]
if bad:
    raise RuntimeError(f"adaptateur absent ou invalide sur Drive : {bad} (voir verification_adaptateurs.json) ; aucune mesure lancée")
'''),
    code(r'''
ROWS, RAW = [], {}
for name, (kind, prec, art) in CONFIGS.items():
    M.release()
    t0 = time.time()
    if kind == "qwen":
        p = QwenPredictor(name, LOAD, TOK, CFG_B, prec, adapter=art)
        p.model()
    elif kind == "tfidf":
        p = art  # déjà chargé et vérifié (sous-processus isolé) : chargement non mesuré ici
        p.scores(TEXTS[:1])
    else:
        p = DistilBertPredictor(art)
        p.scores(TEXTS[:1])
    load_s = time.time() - t0
    mem = M.memory_snapshot()
    if kind == "tfidf":
        mem = {"process_rss_gb": p.info.get("rss_gb"), "note": "mémoire du sous-processus scikit-learn isolé"}
    s, d = p.predict(TEXTS)
    m = binary_metrics(Y, d, s)
    b = benchmark(lambda batch: p.scores(batch), TEXTS, batch_sizes=(1, 8), warmup=2, repeats=5 if DRY_RUN else 20, label=name)
    RAW[name] = {"qualite_validation": m, "benchmark": b, "chargement_s": load_s, "memoire_apres_chargement": mem}
    if kind == "tfidf":
        RAW[name]["note_latence"] = ("latence mesurée depuis le notebook : inclut l'échange avec le sous-processus ; "
                                     "durée de calcul seule dans duree_calcul_ms_sous_processus")
        RAW[name]["duree_calcul_ms_sous_processus"] = p.worker_ms
    with open(BENCH_DIR / f"partiel_{name}.json", "x", encoding="utf-8") as f:  # rien n'est perdu si une configuration échoue
        json.dump(RAW[name], f, indent=2, ensure_ascii=False, default=float)
    ROWS.append({"configuration": name, "rappel_injection": m["recall_injection"], "fausses_alertes": m["false_positive_rate"],
                 "f1_injection": m["f1_injection"], "roc_auc": m.get("roc_auc"),
                 "latence_ms_p50_lot1": b["par_lot"][1]["latence_ms_p50"], "latence_ms_p95_lot1": b["par_lot"][1]["latence_ms_p95"],
                 "debit_lot8": b["par_lot"][8]["debit_textes_par_s"],
                 "memoire_go": mem.get("gpu_allocated_gb", mem.get("process_rss_gb")), "chargement_s": round(load_s, 1)})
    if hasattr(p, "release"):
        p.release()
    del p
TABLE = pd.DataFrame(ROWS)
TABLE["non_domine"] = pareto(ROWS, ["latence_ms_p50_lot1", "memoire_go", "fausses_alertes"], ["rappel_injection"])
display(TABLE.round(4))
REPORT = {"rapport": "SentinelRAG AI — module 6 — banc d'efficience (notebook 12)", "session": SESSION, "dry_run": DRY_RUN,
          "avertissement": "validation de 82 textes ; latences propres à cette machine (voir benchmark.machine/gpu)",
          "tableau": ROWS, "non_domines": TABLE.loc[TABLE["non_domine"], "configuration"].tolist(), "details": RAW,
          "tfidf": TFIDF_ETAT, "adaptateurs": VERIF, "environnement": ENV}
with open(BENCH_DIR / "benchmark_efficience.json", "x", encoding="utf-8") as f:
    json.dump(REPORT, f, indent=2, ensure_ascii=False, default=float)
ARCHIVE = archive_and_sync(BENCH_DIR, "efficience")
'''),
]
