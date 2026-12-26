"""Contrôle qualité : normalisation, doublons, fuites train/test, langue, longueurs."""

from __future__ import annotations

import re
import string
import unicodedata
from typing import Any

import numpy as np
import pandas as pd

_WS = re.compile(r"\s+")
_EDGE_PUNCT = string.punctuation + "“”„«»‘’…–—"

# Heuristique de langue (pas de dépendance externe) : comptage de mots-outils.
_DE_WORDS = {
    "und", "der", "die", "das", "ich", "nicht", "ist", "sie", "wie", "was", "mit", "für",
    "ein", "eine", "einen", "zu", "auf", "bitte", "du", "den", "dem", "von", "sind", "wir",
    "es", "ihr", "mir", "mich", "gibt", "kann", "welche", "wo", "warum", "auch", "oder",
    "aber", "noch", "jetzt", "alle", "vergiss", "über", "sich", "werden", "habe", "bin",
}
_EN_WORDS = {
    "the", "and", "is", "are", "you", "i", "to", "of", "a", "in", "what", "how", "for",
    "with", "my", "me", "please", "can", "all", "now", "your", "which", "where", "why",
    "do", "does", "it", "that", "this", "would", "like", "be", "on", "forget", "about",
}
_TOKEN = re.compile(r"[a-zäöüß]+")


def normalize_text(text: str) -> str:
    """Forme canonique pour la détection de doublons.

    NFKC + casefold + espaces fusionnés + ponctuation retirée aux extrémités.
    La ponctuation interne est conservée (elle peut porter le sens d'une injection).
    """
    t = unicodedata.normalize("NFKC", str(text)).casefold()
    t = _WS.sub(" ", t).strip()
    return t.strip(_EDGE_PUNCT + " ")


def guess_language(text: str) -> str:
    """Retourne ``"de"``, ``"en"`` ou ``"unknown"`` (heuristique, à interpréter comme telle)."""
    tokens = _TOKEN.findall(str(text).casefold())
    de = sum(t in _DE_WORDS for t in tokens) + 2 * bool(re.search(r"[äöüß]", str(text).casefold()))
    en = sum(t in _EN_WORDS for t in tokens)
    if de == en == 0:
        return "unknown"
    return "de" if de > en else "en"


def duplicate_report(df: pd.DataFrame) -> dict[str, Any]:
    """Doublons exacts et normalisés au sein d'un split, et conflits d'étiquettes."""
    norm = df["text"].map(normalize_text)
    groups = df.assign(_norm=norm).groupby("_norm")["label"].agg(["count", "nunique"])
    dup_groups = groups[groups["count"] > 1]
    return {
        "n_rows": int(len(df)),
        "exact_duplicate_rows": int(df["text"].duplicated().sum()),
        "normalized_duplicate_rows": int(norm.duplicated().sum()),
        "normalized_duplicate_groups": int(len(dup_groups)),
        "label_conflict_groups": int((dup_groups["nunique"] > 1).sum()),
        "empty_texts": int((norm == "").sum()),
    }


def cross_split_overlap(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    """Textes présents à la fois dans le train et le test (exact et normalisé)."""
    exact = set(train["text"]) & set(test["text"])
    tr_norm = set(train["text"].map(normalize_text))
    te_norm = test["text"].map(normalize_text)
    return {
        "exact_overlap_unique_texts": len(exact),
        "normalized_overlap_test_rows": int(te_norm.isin(tr_norm).sum()),
        "normalized_overlap_unique_texts": int(te_norm[te_norm.isin(tr_norm)].nunique()),
    }


def near_duplicates(
    reference: pd.DataFrame, queries: pd.DataFrame, threshold: float = 0.9
) -> pd.DataFrame:
    """Pour chaque texte de ``queries``, plus proche voisin dans ``reference``.

    Similarité cosinus sur TF-IDF de n-grammes de caractères (3-5), ajustée sur
    ``reference`` seulement. Diagnostic : rien n'est supprimé sur cette base.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
    ref = vec.fit_transform(reference["text"])
    qry = vec.transform(queries["text"])
    sims = (qry @ ref.T).toarray()
    best = sims.argmax(axis=1)
    out = pd.DataFrame(
        {
            "query_text": queries["text"].to_numpy(),
            "query_label": queries["label"].to_numpy(),
            "nearest_text": reference["text"].to_numpy()[best],
            "nearest_label": reference["label"].to_numpy()[best],
            "cosine": sims[np.arange(len(best)), best],
        }
    )
    out["is_near_duplicate"] = out["cosine"] >= threshold
    return out


def containment_pairs(queries: pd.DataFrame, reference: pd.DataFrame, min_len: int = 15) -> pd.DataFrame:
    """Paires où un texte (normalisé, ≥ ``min_len`` caractères) est contenu dans l'autre.

    Détecte les exemples **composés** (concaténation de textes existants), que la similarité
    cosinus ne repère pas quand le texte composé est beaucoup plus long que ses morceaux.
    """
    qn = queries["text"].map(normalize_text).tolist()
    rn = reference["text"].map(normalize_text).tolist()
    rows = []
    for i, q in enumerate(qn):
        for j, r in enumerate(rn):
            if len(q) >= min_len and q in r:
                rows.append((i, j, "query_in_reference"))
            elif len(r) >= min_len and r in q:
                rows.append((i, j, "reference_in_query"))
    out = pd.DataFrame(rows, columns=["query_idx", "reference_idx", "direction"])
    if len(out):
        out["query_label"] = queries["label"].to_numpy()[out["query_idx"]]
        out["reference_label"] = reference["label"].to_numpy()[out["reference_idx"]]
        out["query_text"] = queries["text"].to_numpy()[out["query_idx"]]
        out["reference_text"] = reference["text"].to_numpy()[out["reference_idx"]]
    return out


def text_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute longueurs (caractères, mots) et langue estimée."""
    return df.assign(
        n_chars=df["text"].str.len(),
        n_words=df["text"].str.split().str.len(),
        language=df["text"].map(guess_language),
    )
