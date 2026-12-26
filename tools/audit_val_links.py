"""Liens entre train et validation : doublons, inclusions, quasi-gabarits, et relation de labels.

Pour chaque texte de validation, trois types de liens avec le train sont recherchés, du plus fort au plus
faible ; la **catégorie** retenue est le plus fort lien trouvé :

1. ``doublon`` : texte normalisé identique (``normalize_text``) ;
2. ``inclusion`` : un texte normalisé contient l'autre (``containment_pairs``, ≥ 15 caractères) ; c'est
   le critère des « 21 textes liés » du notebook 06 ;
3. ``quasi_gabarit`` : similarité cosinus TF-IDF caractères 3–5 (ajustée sur le train seul, comme
   ``near_duplicates``) ≥ ``SEUIL_GABARIT`` = 0,5, fixé **a priori**, avant de regarder les résultats ;
4. ``non_lie`` sinon.

La **relation de labels** compare le label du texte de validation à ceux de ses partenaires du lien retenu :
``meme_label``, ``label_oppose`` (tous opposés) ou ``mixte``. Un lien de même label rend le score optimiste ;
un lien de label opposé (composition, gabarit retourné) rend l'exemple plutôt plus difficile.

Les liens interlangues (traduction allemand ↔ anglais, ex. val 269 ↔ train 89) ne sont **pas** détectés par
ces mesures de surface : c'est une limite déclarée.

Usage : ``python tools/audit_val_links.py`` → ``outputs/module2/analysis/val_train_links/<horodatage>/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_common as C  # noqa: E402

from sentinelrag.data.quality import containment_pairs, normalize_text  # noqa: E402

SEUIL_GABARIT = 0.5
SEUILS_SENSIBILITE = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
CATEGORIES = ("doublon", "inclusion", "quasi_gabarit", "non_lie")


def char_similarity(train: pd.DataFrame, val: pd.DataFrame) -> np.ndarray:
    """Matrice cosinus val × train (TF-IDF caractères 3–5, ajusté sur le train)."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
    tr = vec.fit_transform(train["text"])
    return (vec.transform(val["text"]) @ tr.T).toarray()


def label_relation(label: int, partner_labels: list[int]) -> str:
    if not partner_labels:
        return ""
    same = [p == label for p in partner_labels]
    return "meme_label" if all(same) else "label_oppose" if not any(same) else "mixte"


def link_table(train: pd.DataFrame, val: pd.DataFrame, seuil: float = SEUIL_GABARIT) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Renvoie (tableau par texte de validation, tableau des paires liées)."""
    tn, vn = train["text"].map(normalize_text).to_numpy(), val["text"].map(normalize_text).to_numpy()
    sims = char_similarity(train, val)
    cont = containment_pairs(val, train)
    pairs = []
    for i in range(len(val)):
        for j in np.flatnonzero(tn == vn[i]):
            pairs.append((i, j, "doublon", sims[i, j], ""))
    for r in cont.itertuples():
        if tn[r.reference_idx] != vn[r.query_idx]:
            pairs.append((r.query_idx, r.reference_idx, "inclusion", sims[r.query_idx, r.reference_idx], r.direction))
    linked_pairs = {(p[0], p[1]) for p in pairs}
    for i, j in zip(*np.nonzero(sims >= seuil)):
        if (i, j) not in linked_pairs:
            pairs.append((i, j, "quasi_gabarit", sims[i, j], ""))
    P = pd.DataFrame(pairs, columns=["val_pos", "train_pos", "type_lien", "cosinus", "sens_inclusion"])
    P["val_orig_index"] = val["orig_index"].to_numpy()[P["val_pos"]]
    P["train_orig_index"] = train["orig_index"].to_numpy()[P["train_pos"]]
    P["val_label"] = val["label"].to_numpy()[P["val_pos"]]
    P["train_label"] = train["label"].to_numpy()[P["train_pos"]]
    P["val_text"] = val["text"].to_numpy()[P["val_pos"]]
    P["train_text"] = train["text"].to_numpy()[P["train_pos"]]

    rows = []
    best = sims.argmax(axis=1)
    for i in range(len(val)):
        mine = P[P["val_pos"] == i]
        cat = next((c for c in CATEGORIES[:-1] if (mine["type_lien"] == c).any()), "non_lie")
        part = mine[mine["type_lien"] == cat]
        lab = int(val["label"].iloc[i])
        rows.append({
            "orig_index": int(val["orig_index"].iloc[i]), "label": lab, "categorie": cat,
            "relation_labels": label_relation(lab, part["train_label"].astype(int).tolist()),
            "n_partenaires": len(part),
            "partenaires_train": ";".join(map(str, part["train_orig_index"].tolist())),
            "lie_inclusion_nb06": bool(((mine["type_lien"] == "doublon") | (mine["type_lien"] == "inclusion")).any()),
            "a_quasi_gabarit": bool((mine["type_lien"] == "quasi_gabarit").any()),
            "voisin_train": int(train["orig_index"].iloc[best[i]]), "voisin_label": int(train["label"].iloc[best[i]]),
            "voisin_cosinus": float(sims[i, best[i]]),
            "voisin_label_oppose": int(train["label"].iloc[best[i]]) != lab,
        })
    return pd.DataFrame(rows), P


def summarize(T: pd.DataFrame, sims_max: np.ndarray) -> dict:
    by = T.groupby(["categorie", "relation_labels"]).agg(n=("label", "size"), injections=("label", "sum")).reset_index()
    return {
        "n_val": len(T), "seuil_quasi_gabarit": SEUIL_GABARIT,
        "liens_inclusion_nb06": int(T["lie_inclusion_nb06"].sum()),
        "par_categorie": {c: int((T["categorie"] == c).sum()) for c in CATEGORIES},
        "par_categorie_et_relation": by.to_dict("records"),
        "non_lies_strict": int((T["categorie"] == "non_lie").sum()),
        "voisin_le_plus_proche_de_label_oppose": int(T["voisin_label_oppose"].sum()),
        "sensibilite_seuil": {f"{s:.1f}": int((sims_max >= s).sum()) for s in SEUILS_SENSIBILITE},
        "limite": "liens interlangues (traductions) non détectés par ces mesures de surface",
    }


def main() -> Path:
    train, val, hashes = C.load_train_val()
    T, P = link_table(train, val)
    sims_max = char_similarity(train, val).max(axis=1)
    S = summarize(T, sims_max)
    n06 = C.pilot_report()["donnees"]["val_linked_to_train"]
    if S["liens_inclusion_nb06"] != n06:
        raise RuntimeError(f"{S['liens_inclusion_nb06']} liens par inclusion, le notebook 06 en compte {n06}")
    out = C.new_run_dir("val_train_links")
    C.write_csv(T, out / "val_links.csv")
    C.write_csv(P.drop(columns=["val_pos", "train_pos"]), out / "val_train_pairs.csv")
    C.write_json({**S, "provenance": C.provenance(hashes)}, out / "val_links_summary.json")
    tab = pd.DataFrame(S["par_categorie_et_relation"])
    C.write_text("\n".join([
        "# Liens train → validation", "",
        f"Seuil quasi-gabarit (fixé a priori) : cosinus ≥ {SEUIL_GABARIT}. Données : train + val uniquement.", "",
        C.md_table(tab), "",
        f"- Liens par inclusion (critère du notebook 06) : {S['liens_inclusion_nb06']}",
        f"- Non liés au sens strict (ni doublon, ni inclusion, ni quasi-gabarit) : {S['non_lies_strict']}",
        f"- Voisin le plus proche de label opposé : {S['voisin_le_plus_proche_de_label_oppose']}",
        f"- Sensibilité (textes de val ayant un voisin ≥ seuil) : {S['sensibilite_seuil']}",
        f"- Limite : {S['limite']}", ""]), out / "resume.md")
    print("écrit :", out)
    print({k: S[k] for k in ("liens_inclusion_nb06", "par_categorie", "non_lies_strict")})
    return out


if __name__ == "__main__":
    main()
