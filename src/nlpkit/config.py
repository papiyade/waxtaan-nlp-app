"""Configuration centrale : chemins, graine aléatoire, architectures et langues."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

SEED = 42

# Jetons spéciaux : l'ordre fixe les identifiants 0..3 (le 0 sert de padding/masquage).
PAD, UNK, BOS, EOS = "<pad>", "<unk>", "<bos>", "<eos>"
SPECIAL_TOKENS = (PAD, UNK, BOS, EOS)


def project_root() -> Path:
    """Racine du projet : variable NLPKIT_ROOT, sinon on remonte jusqu'à pyproject.toml."""
    env = os.environ.get("NLPKIT_ROOT")
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


ROOT = project_root()
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
# NLPKIT_MODELS_DIR permet de pointer l'application vers un autre dossier de modèles (tests, déploiement).
MODELS_DIR = Path(os.environ.get("NLPKIT_MODELS_DIR", ROOT / "models"))
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"

# Les six architectures imposées par les consignes.
ARCHITECTURES = {
    "simplernn": {"label": "SimpleRNN", "cell": "SimpleRNN", "bidirectional": False},
    "bi_simplernn": {"label": "Bidirectional SimpleRNN", "cell": "SimpleRNN", "bidirectional": True},
    "lstm": {"label": "LSTM", "cell": "LSTM", "bidirectional": False},
    "bi_lstm": {"label": "Bidirectional LSTM", "cell": "LSTM", "bidirectional": True},
    "gru": {"label": "GRU", "cell": "GRU", "bidirectional": False},
    "bi_gru": {"label": "Bidirectional GRU", "cell": "GRU", "bidirectional": True},
}
ARCH_NAMES = tuple(ARCHITECTURES)

# Paramètres linguistiques par langue d'autocomplétion.
# Dossier de sortie par langue (sous models/).
LANG_DIRS = {"en": "english", "fr": "french", "wo": "wolof"}

LANGUAGES = {
    "en": {"name": "English", "split_elision": False},
    "fr": {"name": "Français", "split_elision": True},   # l'homme -> l' homme
    "wo": {"name": "Wolof", "split_elision": False},      # pas de découpage d'élision a priori
}


def set_global_seed(seed: int = SEED) -> None:
    """Fixe les graines Python, NumPy et (si disponible) TensorFlow/Keras."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import keras

        keras.utils.set_random_seed(seed)
    except Exception:  # TensorFlow absent : les modules de prétraitement restent utilisables
        pass
