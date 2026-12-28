"""Accès au dataset GalsenAI « french-wolof-translation » (français ↔ wolof) et filtres de qualité TRAÇABLES.

Aucune hypothèse de qualité n'est faite : chaque filtre est optionnel, documenté et son effet est compté.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd

from ..config import DATA_RAW

REPO_ID = "galsenai/french-wolof-translation"
PARQUET_IN_REPO = "data/train-00000-of-00001.parquet"
LOCAL_DIR = DATA_RAW / "galsenai"

FR_STOP = {"le", "la", "les", "des", "du", "une", "un", "est", "que", "qui", "pour", "dans", "pas", "avec", "sur"}
_MARKUP = re.compile(r"https?://\S+|&\w+;|<[^>]+>")


def find_parquet(root: Path | None = None) -> Path | None:
    root = Path(root) if root else LOCAL_DIR
    found = sorted(root.rglob("*.parquet")) if root.exists() else []
    return found[0] if found else None


def download(token: str | None = None) -> Path:
    """Télécharge le parquet dans data/raw/galsenai/ (nécessite huggingface_hub et Internet)."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError("Installer huggingface_hub : pip install huggingface_hub") from exc
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    token = token or os.environ.get("HF_TOKEN")
    try:
        path = hf_hub_download(REPO_ID, PARQUET_IN_REPO, repo_type="dataset", token=token, local_dir=LOCAL_DIR)
    except Exception as exc:
        raise RuntimeError(f"Téléchargement GalsenAI impossible ({type(exc).__name__}). Si le dataset est protégé, "
                           "définir la variable d'environnement HF_TOKEN, ou lancer scripts/audit_galsenai.py.") from exc
    return Path(path)


def load_galsenai(auto_download: bool = True) -> pd.DataFrame:
    """Charge le dataset (colonnes attendues : french, wolof ; éventuellement sources)."""
    path = find_parquet() or (download() if auto_download else None)
    if path is None:
        raise FileNotFoundError("Dataset GalsenAI absent de data/raw/galsenai/. Lancer scripts/audit_galsenai.py.")
    df = pd.read_parquet(path)
    missing = {"french", "wolof"} - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes attendues absentes : {sorted(missing)} (trouvées : {list(df.columns)})")
    return df


def quality_filter(df: pd.DataFrame, column: str, drop_identical: bool = True, drop_markup: bool = True,
                   drop_frenchlike: bool = False) -> tuple[list[str], dict]:
    """Retourne (textes de ``column`` conservés, rapport chiffré des suppressions).

    * lignes vides ;
    * (``drop_identical``) wolof identique au français : probable absence de traduction ;
    * (``drop_markup``) URL / entités HTML / balises ;
    * (``drop_frenchlike``, désactivé par défaut) ≥ 3 mots-outils français dans le texte wolof : heuristique
      FRAGILE (le wolof emprunte des mots français) ; on la compte toujours, on ne l'applique que sur demande.
    """
    text = df[column].fillna("").astype(str)
    fr = df["french"].fillna("").astype(str)
    mask = pd.Series(True, index=df.index)
    rep = {"rows_initial": int(len(df))}
    empty = text.str.strip() == ""
    rep["removed_empty"] = int(empty.sum()); mask &= ~empty
    ident = (text.str.strip().str.lower() == fr.str.strip().str.lower()) & ~empty
    rep["identical_to_french"] = int(ident.sum())
    if column == "wolof" and drop_identical:
        mask &= ~ident
    marked = text.map(lambda s: bool(_MARKUP.search(s)))
    rep["with_markup"] = int(marked.sum())
    if drop_markup:
        mask &= ~marked
    flike = text.str.lower().map(lambda s: len(set(re.findall(r"\w+", s)) & FR_STOP) >= 3)
    rep["frenchlike_rows_detected"] = int(flike.sum())
    if column == "wolof" and drop_frenchlike:
        mask &= ~flike
    kept = text[mask].tolist()
    rep["rows_kept"] = len(kept)
    rep["applied"] = {"drop_identical": bool(drop_identical and column == "wolof"), "drop_markup": drop_markup,
                      "drop_frenchlike": bool(drop_frenchlike and column == "wolof")}
    return kept, rep
