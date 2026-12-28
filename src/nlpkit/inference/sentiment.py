"""Prédiction de sentiment à partir d'un dossier d'artefacts (model.keras, vocab.json, config.json)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..data.windows import pad_classification
from ..preprocessing.tweets import clean_tweet
from ..preprocessing.vocab import Vocab

MAX_CHARS = 1000
LABELS = {0: "négatif", 1: "positif"}


class ArtifactError(RuntimeError):
    """Artefacts manquants ou incohérents (message lisible, sans chemin local)."""


def _require(path: Path, what: str) -> Path:
    if not path.exists():
        raise ArtifactError(f"Fichier manquant : {what}. Le modèle n'a pas été entraîné ou exporté.")
    return path


class SentimentPredictor:
    def __init__(self, model, vocab: Vocab, config: dict):
        self.model, self.vocab, self.config = model, vocab, config
        self.maxlen = int(config["maxlen"])
        self.strategy = config.get("clean_strategy", "standard")
        self.threshold = float(config.get("threshold", 0.5))
        expected = int(model.input_shape[1])
        if expected != self.maxlen or int(model.get_layer("embedding").input_dim) != len(vocab):
            raise ArtifactError("Incohérence modèle / vocabulaire / configuration.")

    @classmethod
    def load(cls, directory) -> "SentimentPredictor":
        import keras

        d = Path(directory)
        config = json.loads(_require(d / "config.json", "config.json").read_text(encoding="utf-8"))
        vocab = Vocab.load(_require(d / "vocab.json", "vocab.json"))
        model = keras.models.load_model(_require(d / "model.keras", "model.keras"), compile=False)
        return cls(model, vocab, config)

    def _encode(self, texts: list[str]):
        cleaned = [clean_tweet(t, self.strategy) for t in texts]
        ids = [self.vocab.encode(c.split()) for c in cleaned]
        return cleaned, ids, pad_classification(ids, self.maxlen)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Probabilité de la classe positive pour chaque texte (batch)."""
        _, _, X = self._encode([str(t)[:MAX_CHARS] for t in texts])
        return np.asarray(self.model(X, training=False)).reshape(-1)

    def predict(self, text) -> dict:
        """Analyse un texte ; ne lève pas d'exception pour une entrée vide ou inhabituelle."""
        if not isinstance(text, str) or not text.strip():
            return {"ok": False, "error": "Veuillez saisir un texte non vide."}
        truncated = len(text) > MAX_CHARS
        cleaned, ids, X = self._encode([text[:MAX_CHARS]])
        n_tokens = len(ids[0])
        if not any(any(c.isalnum() for c in t) for t in cleaned[0].split()):
            return {"ok": False, "error": "Le texte ne contient aucun mot exploitable après nettoyage."}
        n_unk = sum(i == self.vocab.unk_id for i in ids[0])
        p_pos = float(np.asarray(self.model(X, training=False)).reshape(-1)[0])
        label = int(p_pos >= self.threshold)
        warnings = []
        if n_unk / n_tokens > 0.5:
            warnings.append("Plus de la moitié des mots sont inconnus du modèle : prédiction peu fiable.")
        if truncated:
            warnings.append(f"Texte tronqué à {MAX_CHARS} caractères.")
        if n_tokens > self.maxlen:
            warnings.append(f"Seuls les {self.maxlen} premiers mots sont analysés.")
        return {"ok": True, "label": label, "label_name": LABELS[label], "proba_positive": p_pos,
                "proba_negative": 1.0 - p_pos, "clean_text": cleaned[0], "n_tokens": n_tokens,
                "n_unknown": int(n_unk), "warnings": warnings}
