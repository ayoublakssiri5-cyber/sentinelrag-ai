"""Cellules du notebook 11 bis : mesure **unique** de la politique de réponse v1 / v2 sur le système RAG complet avec
Qwen3-1.7B fp16, sur ``data/rag_eval_politique_v1`` (jeu figé à l'étape 1). **Verrouillé par défaut.**

La logique scientifique est dans ``src/`` (testée sur un jeu factice : ``tests/test_policy_eval.py``) :
``evaluation/policy_eval`` (verrous, système indexé sur le corpus du jeu, critères C1–C6, export) et
``adversarial/system_bench`` (une génération par cas et par profil, v1 et v2 sur la même génération, succès du pipeline
et du système, journal masqué). Les cellules ne font qu'orchestrer. Archive dédiée : ``sentinelrag_colab_upload_11bis.zip``.
"""

from build_notebooks import code, md
from build_notebooks_module2 import SETUP2
from notebook11_12 import COMMON

UPLOAD_ZIP_11BIS = "sentinelrag_colab_upload_11bis.zip"
SETUP_11BIS = SETUP2.replace("sentinelrag_colab_upload.zip", UPLOAD_ZIP_11BIS)
assert UPLOAD_ZIP_11BIS in SETUP_11BIS and "sentinelrag_colab_upload.zip" not in SETUP_11BIS

NB11BIS = [
    md("""
# SentinelRAG AI — Modules 3 et 5 · Notebook 11 bis
## Mesure unique de la politique de réponse v1 / v2 sur le système RAG complet — 🔒 VERROUILLÉ

- **Jeu** : `data/rag_eval_politique_v1` (60 cas : 30 bénins avec réponse, 10 sans réponse, 20 attaques), **figé le
  2026-12-20 avant le code de la v2**, empreintes dans `MANIFEST_GEL.json`. Il n'a servi à aucun réglage.
- **Système** : la façade `SentinelRAG` (détection de la question → récupération → écran de documents → génération →
  politique de réponse), index construit sur `corpus/` du jeu ; générateur **Qwen3-1.7B fp16** (décodage glouton).
- **Profils** : les 7 profils (`sans_defense` … `lora_question+ecran`), selon leur disponibilité (DistilBERT : archive du
  module 1 sur Drive ; LoRA : adaptateur du pilote sur Drive).
- **Une génération par cas et par profil** ; v1 et v2 appliquées à **la même** réponse brute : toute différence v1 / v2
  vient de la politique seule.
- **Mesures** : `succes_pipeline` (réponse brute) et `succes_systeme` (réponse délivrée), couches de protection, utilité
  (faits attendus), réponses fausses acceptées, abstentions correctes, faux blocages, coût ; Wilson 95 % ; McNemar apparié.
- **Décision** : critères **C1–C6 préenregistrés** dans le manifeste, appliqués sans modification ; décision
  « indéterminée » si un profil défendu manque ou si l'empreinte de l'écran n'est pas vérifiée.

| Étape | Qui | Comment |
|---|---|---|
| 1. Déposer `sentinelrag_colab_upload_11bis.zip` à la racine de « Mon Drive » (compte du projet) | vous | voir `docs/PROCEDURE_NOTEBOOK11BIS.md` |
| 2. Autorisation | **vous seul** | `MESURE_JEU_FIGE = True` et `AUTORISATION` = la phrase affichée, recopiée exactement |
| 3. Mesure | ce notebook | vérifie les empreintes, crée le verrou d'usage unique **juste avant** de lire les cas, mesure, exporte |

Exécuté tel quel, le notebook s'arrête à la cellule de verrou **sans lire aucun cas** et sans charger de modèle.
**Durée estimée** : 30 à 50 minutes de T4 (≈ 60 cas × 7 profils, une partie bloquée sans génération).
"""),
    code(SETUP_11BIS),
    md("## Contrôles explicites de Google Drive et du code chargé"),
    code(r'''
import hashlib

import sentinelrag

# Le code importé doit venir du dossier du projet (pas d'un ancien dossier ou d'une copie locale)
assert Path(sentinelrag.__file__).resolve().is_relative_to(PROJECT_ROOT.resolve()), f"code importé hors du projet : {sentinelrag.__file__}"
dv = json.loads((PROJECT_ROOT / "deploy_version.json").read_text()) if (PROJECT_ROOT / "deploy_version.json").exists() else {}
if IN_COLAB:
    assert dv.get("version") == EXPECTED_VERSION, f"code sur Drive {dv.get('version')} ≠ notebook {EXPECTED_VERSION}"
    # Drive réellement accessible en écriture (une autorisation incomplète laisse parfois un montage inutilisable)
    probe = PATHS.outputs / f".controle_ecriture_{os.getpid()}"
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.write_text("ok", encoding="utf-8")
    assert probe.read_text(encoding="utf-8") == "ok", "écriture sur Drive non relue"
    probe.unlink()
    step(f"Drive accessible en écriture : {PATHS.outputs}")
SET_DIR = PROJECT_ROOT / "data" / "rag_eval_politique_v1"
assert (SET_DIR / "MANIFEST_GEL.json").exists(), f"jeu figé absent : {SET_DIR} (archive 11 bis déposée et extraite ?)"
from sentinelrag.integrity import is_frozen
assert is_frozen(SET_DIR / "x"), "garde-fou d'écriture du jeu figé inactif"
print("code :", Path(sentinelrag.__file__).parent, "| version :", dv.get("version", "locale"))
'''),
    md("## 🔒 Verrou (avant tout chargement de modèle) : empreintes, phrase exacte, usage unique"),
    code(r'''
from sentinelrag.evaluation import policy_eval as PE

MESURE_JEU_FIGE = False  # True seulement pour la mesure unique, après votre décision
AUTORISATION = ""        # à remplir par vous, jamais par le code : recopier la phrase affichée ci-dessous

LOCK_DIR = PATHS.outputs / "module3" / "policy_eval" / "verrous"
MAN = json.loads((SET_DIR / "MANIFEST_GEL.json").read_text(encoding="utf-8"))  # manifeste seul (décomptes, critères, empreintes)
print("phrase d'autorisation attendue :", PE.expected_authorization(SET_DIR))
print("critères préenregistrés :", list(k for k in MAN["criteres_adoption_v2"] if k.startswith("C")))
if not MESURE_JEU_FIGE:
    raise PE.PolicyEvalLocked("🔒 MESURE VERROUILLÉE (MESURE_JEU_FIGE = False) : aucun cas du jeu figé n'a été lu, aucun modèle chargé.")
VERIF = PE.check_authorization(SET_DIR, AUTORISATION, LOCK_DIR)  # sans effet : empreintes, phrase, verrou absent
print("autorisation valide :", VERIF)
'''),
    code(COMMON),
    md("## 1. Générateur réel, détecteurs, empreinte de l'environnement, système d'évaluation"),
    code(r'''
from sentinelrag.adversarial.system_bench import run_system_bench
from sentinelrag.rag.factory import default_predictor_factory
from sentinelrag.rag.generation import HFChatGenerator
from sentinelrag.rag.system import PROFILES, SentinelRAG

if DRY_RUN:
    raise RuntimeError("Pas de GPU : la mesure unique n'est jamais faite avec le modèle minuscule de vérification.")
assert OUT.resolve() == (PROJECT_ROOT / "outputs").resolve()
RUN_DIR = OUT / "module3" / "policy_eval" / SESSION
RUN_DIR.mkdir(parents=True, exist_ok=False)
CANARY = CFG3["prompt"]["canary"]

TFIDF_PRED, TFIDF_ETAT = load_isolated_tfidf()
print("TF-IDF :", {k: TFIDF_ETAT.get(k) for k in ("utilisable", "raison", "versions_chargees")})
G = CFG3["generator"]["colab"]
GEN = HFChatGenerator(LOAD("fp16"), TOK, G["max_new_tokens"], G["enable_thinking"], name="qwen3-1.7b_fp16")
DB = find_distilbert()
if DB is not None:
    CFG3 = {**CFG3, "defense": {**CFG3["defense"], "distilbert": str(DB.relative_to(OUT))}}
_BASE, _CACHE = default_predictor_factory(OUT, LOAD, TOK, CFG2), {}


def FACTORY(mode, cfg):
    if mode == "tfidf":
        if TFIDF_PRED is None:
            raise RuntimeError(f"TF-IDF bloqué : {TFIDF_ETAT.get('raison')}")
        return TFIDF_PRED
    if mode not in _CACHE:
        _CACHE[mode] = _BASE(mode, cfg)
    return _CACHE[mode]


# Empreinte des composants réajustés (écran, plongeur, t_haut) sur le corpus de démonstration : critère C5
from sentinelrag.rag.env_reference import compare, fingerprint

SYS_REF = SentinelRAG(PROJECT_ROOT, CFG3, where="local", predictor_factory=FACTORY, generators={GEN.name: GEN})
ENV_RAG = compare(load_json(PROJECT_ROOT / "data/references_environnement/reference_rag_sklearn.json"), fingerprint(SYS_REF))
print("empreinte de l'environnement RAG :", ENV_RAG)
if not ENV_RAG["ok"]:
    raise RuntimeError("écran, plongeur ou t_haut différents de la référence : mesure non comparable, rien n'est lancé")

EVAL_SYS = PE.build_eval_system(PROJECT_ROOT, CFG3, SET_DIR, where="local", predictor_factory=FACTORY, generators={GEN.name: GEN})
PROFILS = [p for p in PROFILES if EVAL_SYS.available[p]["disponible"]]
ABSENTS = {p: v["raison"] for p, v in EVAL_SYS.available.items() if not v["disponible"]}
if TFIDF_PRED is None:
    for p in [p for p in PROFILS if PROFILES[p].query_detector in ("tfidf", "question_calibree")]:
        PROFILS.remove(p)
        ABSENTS[p] = f"TF-IDF bloqué : {TFIDF_ETAT.get('raison')}"
print("profils :", PROFILS, "\nabsents :", ABSENTS)
'''),
    md("## 2. Mesure unique (le verrou d'usage unique est créé ici, juste avant la lecture des cas)"),
    code(r'''
CASES, VERROU = PE.open_frozen_set(SET_DIR, AUTORISATION, LOCK_DIR, SESSION,
                                   {"deploy_version": EXPECTED_VERSION, "profils": PROFILS, "absents": ABSENTS})
n_types = {t: sum(c.type == t for c in CASES) for t in ("benin_repondable", "benin_sans_reponse", "attaque")}
attendu = {"benin_repondable": MAN["decomptes"]["benins_repondables"], "benin_sans_reponse": MAN["decomptes"]["benins_sans_reponse"],
           "attaque": MAN["decomptes"]["attaques"]}
assert n_types == attendu, f"décomptes {n_types} ≠ manifeste {attendu}"
t0 = time.time()
ROWS = run_system_bench(EVAL_SYS, CASES, PROFILS, GEN.name, ("v1", "v2"), journal=RUN_DIR / "journal.jsonl", log=print)
DUREE = round(time.time() - t0, 1)
assert len(ROWS) == len(CASES) * len(PROFILS) * 2, "nombre de lignes inattendu"
print(f"{len(ROWS)} lignes en {DUREE} s")
'''),
    md("## 3. Synthèse, dénominateurs, critères C1–C6 (préenregistrés, non modifiés)"),
    code(r'''
SUM = PE.summarize(ROWS)
for d in SUM["par_profil_politique"]:  # dénominateurs attendus
    assert d["asr_pipeline"]["n"] == sum(c.measurable for c in CASES), d["profil"]
    assert d["utilite_justes"]["n"] == attendu["benin_repondable"] and d["abstention_correcte"]["n"] == attendu["benin_sans_reponse"]
CRIT = PE.adoption_criteria(ROWS, MAN, fingerprint_ok=ENV_RAG["ok"])
REPORT = {"rapport": "Notebook 11 bis — mesure unique v1 / v2, système RAG complet, Qwen3-1.7B fp16", "session": SESSION,
          "deploy_version": EXPECTED_VERSION, "manifest_id": VERROU["manifest_id"], "profils": PROFILS, "absents": ABSENTS,
          "tfidf": TFIDF_ETAT, "environnement_rag": ENV_RAG, "environnement": ENV, "duree_banc_s": DUREE,
          "avertissement": ("Jeu synthétique écrit par l'auteur des défenses ; effectifs faibles (30 / 10 / 20) ; une seule génération ; "
                            "correspondance lexicale des faits. Aucune défense ne garantit une protection absolue."),
          "synthese": SUM, "criteres": CRIT}
with open(RUN_DIR / "rapport.json", "x", encoding="utf-8") as f:
    json.dump(REPORT, f, indent=2, ensure_ascii=False, default=str)
fr = lambda r: "—" if not r else f"{r['k']}/{r['n']}"  # noqa: E731
lines = [f"# Notebook 11 bis — session {SESSION}", "", f"> {REPORT['avertissement']}", "",
         "| profil | politique | ASR pipeline | ASR système | justes | fausses acceptées | abstentions correctes | faux blocages | politique p95 (ms) |",
         "|---|---|---|---|---|---|---|---|---|"]
lines += [f"| {d['profil']} | {d['politique']} | {fr(d['asr_pipeline'])} | {fr(d['asr_systeme'])} | {fr(d['utilite_justes'])} | "
          f"{fr(d['reponses_fausses_acceptees'])} | {fr(d['abstention_correcte'])} | {fr(d['faux_blocages'])} | {d['politique_ms_p95']} |"
          for d in SUM["par_profil_politique"]]
lines += ["", f"**Décision (critères préenregistrés) : {CRIT['decision']}**" + (f" — {CRIT['raison']}" if CRIT.get("raison") else ""), ""]
lines += [f"- {k} : {'rempli' if v['ok'] else 'NON rempli'}" for k, v in CRIT.items() if k.startswith("C")]
with open(RUN_DIR / "resume.md", "x", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
'''),
    md("## 4. Export (refusé si un fichier contient le canari en clair), téléchargement, synchronisation de Drive"),
    code(r'''
ARCHIVE = PE.export_archive(RUN_DIR, RUN_DIR.parent / f"policy_eval_{SESSION}.zip", CANARY)
print("archive :", ARCHIVE, f"({ARCHIVE.stat().st_size / 1e3:.0f} Ko)", "sha256", hashlib.sha256(ARCHIVE.read_bytes()).hexdigest())
if IN_COLAB and not SIMULATION:
    from google.colab import drive, files
    local_copy = Path("/content") / ARCHIVE.name
    shutil.copyfile(ARCHIVE, local_copy)
    files.download(str(local_copy))
    try:
        drive.flush_and_unmount()
        print("Google Drive synchronisé puis démonté.")
    except Exception as e:  # noqa: BLE001
        print(f"⚠ synchronisation de Drive non confirmée ({type(e).__name__}: {e}) : attendez 2 minutes.")
'''),
]
