"""Découpages train / validation / test sans fuite de données.

* Sentiment : on déduplique sur le TEXTE NETTOYÉ (les textes aux labels contradictoires sont
  retirés en entier) puis on découpe de façon stratifiée.
* Autocomplétion : on découpe par DOCUMENT (paragraphe/ligne/phrase source), jamais par n-gramme :
  un découpage aléatoire des préfixes d'une même phrase mettrait des fragments d'un même texte
  à la fois dans le train et dans le test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ..config import SEED


def _check_ratios(ratios):
    if len(ratios) != 3 or abs(sum(ratios) - 1.0) > 1e-9 or min(ratios) <= 0:
        raise ValueError("ratios doit contenir 3 valeurs positives de somme 1, ex. (0.8, 0.1, 0.1)")


def deduplicate_labeled(df: pd.DataFrame, text_col: str, label_col: str):
    """Retire textes vides, doublons et textes à labels contradictoires.

    Retourne (df_propre, rapport) ; le rapport chiffre chaque suppression.
    """
    n0 = len(df)
    df = df[df[text_col].astype(str).str.strip() != ""]
    n_empty = n0 - len(df)
    n_labels = df.groupby(text_col)[label_col].nunique()
    conflicting = set(n_labels[n_labels > 1].index)
    df_noconf = df[~df[text_col].isin(conflicting)]
    n_conflict_rows = len(df) - len(df_noconf)
    out = df_noconf.drop_duplicates(subset=[text_col], keep="first").reset_index(drop=True)
    report = {
        "rows_initial": n0,
        "removed_empty_after_cleaning": n_empty,
        "conflicting_texts": len(conflicting),
        "removed_rows_conflicting_labels": n_conflict_rows,
        "removed_exact_duplicates": len(df_noconf) - len(out),
        "rows_final": len(out),
    }
    return out, report


def stratified_split(df: pd.DataFrame, label_col: str, ratios=(0.8, 0.1, 0.1), seed: int = SEED):
    """Découpage stratifié train/val/test ; retourne trois DataFrames indépendants."""
    _check_ratios(ratios)
    train_r, val_r, test_r = ratios
    train, rest = train_test_split(df, test_size=1 - train_r, stratify=df[label_col], random_state=seed)
    val, test = train_test_split(
        rest, test_size=test_r / (val_r + test_r), stratify=rest[label_col], random_state=seed
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def stratified_subsample(df: pd.DataFrame, label_col: str, n: int, seed: int = SEED) -> pd.DataFrame:
    """Sous-échantillon stratifié de n lignes (recherche d'hyperparamètres)."""
    if n >= len(df):
        return df.copy()
    sub, _ = train_test_split(df, train_size=n, stratify=df[label_col], random_state=seed)
    return sub.reset_index(drop=True)


def split_documents(docs: list[str], ratios=(0.8, 0.1, 0.1), seed: int = SEED, mode: str = "random"):
    """Découpe une liste de documents (lignes/paragraphes) en train/val/test.

    mode="random" : mélange puis découpe (doublons exacts d'abord retirés).
    mode="block"  : blocs contigus dans l'ordre d'origine (plus strict pour un texte narratif :
                    évite que des paragraphes voisins d'une même scène soient séparés).
    Retourne (train, val, test, rapport).
    """
    _check_ratios(ratios)
    if mode not in {"random", "block"}:
        raise ValueError("mode doit valoir 'random' ou 'block'")
    clean = [d for d in (str(x).strip() for x in docs) if d]
    seen, unique = set(), []
    for d in clean:
        if d not in seen:
            seen.add(d)
            unique.append(d)
    if len(unique) < 10:
        raise ValueError("Trop peu de documents pour un découpage train/val/test fiable (< 10).")
    if mode == "random":
        idx = np.random.default_rng(seed).permutation(len(unique))
        unique = [unique[i] for i in idx]
    n = len(unique)
    n_train, n_val = int(round(n * ratios[0])), int(round(n * ratios[1]))
    train, val, test = unique[:n_train], unique[n_train : n_train + n_val], unique[n_train + n_val :]
    report = {
        "docs_initial": len(docs), "docs_empty": len(docs) - len(clean),
        "docs_duplicates_removed": len(clean) - len(unique),
        "docs_train": len(train), "docs_val": len(val), "docs_test": len(test), "mode": mode,
    }
    return train, val, test, report


def count_overlap(*splits) -> dict[str, int]:
    """Nombre d'éléments communs entre chaque paire d'ensembles (doit valoir 0)."""
    names = ["train", "val", "test"][: len(splits)]
    sets = [set(s) for s in splits]
    out = {}
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            out[f"{names[i]}&{names[j]}"] = len(sets[i] & sets[j])
    return out
