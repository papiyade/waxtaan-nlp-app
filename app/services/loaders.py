"""Chargement des modèles avec cache Streamlit : un modèle n'est chargé qu'une fois, jamais à chaque interaction."""
from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import streamlit as st

from nlpkit.inference.autocomplete import AutocompleteEngine
from nlpkit.inference.sentiment import ArtifactError, SentimentPredictor


@st.cache_resource(show_spinner="Chargement du modèle…", max_entries=4)
def load_sentiment(path: str, mtime: float):
    """Retourne (prédicteur, None) ou (None, message d'erreur lisible). ``mtime`` invalide le cache si le fichier change."""
    try:
        return SentimentPredictor.load(path), None
    except ArtifactError as exc:
        return None, str(exc)
    except Exception:  # fichier corrompu, version de Keras incompatible…
        return None, "Impossible de charger ce modèle (fichier corrompu ou version de Keras incompatible)."


@st.cache_resource(show_spinner="Chargement du modèle…", max_entries=4)
def load_engine(path: str, mtime: float):
    try:
        return AutocompleteEngine.load(path), None
    except ArtifactError as exc:
        return None, str(exc)
    except Exception:
        return None, "Impossible de charger ce modèle (fichier corrompu ou version de Keras incompatible)."
