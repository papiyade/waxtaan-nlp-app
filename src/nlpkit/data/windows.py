"""Construction des fenêtres de contexte pour la prédiction du mot suivant.

Chaque exemple = (L jetons précédents, jeton suivant). Les débuts de phrase sont complétés à gauche
par <bos> ; chaque phrase se termine par <eos>. Un exemple n'utilise donc JAMAIS de jeton futur :
même avec une couche bidirectionnelle, le modèle ne lit que le passé disponible à la saisie
(la bidirectionnalité s'applique à la fenêtre de contexte, pas à la cible).
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def make_lm_windows(sentences_ids: list[list[int]], context_len: int, bos_id: int, eos_id: int,
                    max_examples: int | None = None, seed: int = 42):
    """Phrases (listes d'identifiants) -> (X [N, L] int32, y [N] int32)."""
    xs, ys = [], []
    for ids in sentences_ids:
        if not ids:
            continue
        seq = np.asarray(list(ids) + [eos_id], dtype=np.int32)
        padded = np.concatenate([np.full(context_len, bos_id, dtype=np.int32), seq])
        windows = sliding_window_view(padded, context_len)[: len(seq)]  # fenêtre i = padded[i:i+L]
        xs.append(windows)
        ys.append(seq)
    if not xs:
        return np.zeros((0, context_len), np.int32), np.zeros((0,), np.int32)
    X, y = np.concatenate(xs), np.concatenate(ys)
    if max_examples is not None and len(X) > max_examples:
        keep = np.random.default_rng(seed).choice(len(X), size=max_examples, replace=False)
        X, y = X[keep], y[keep]
    return np.ascontiguousarray(X), y


def encode_context(ids: list[int], context_len: int, bos_id: int) -> np.ndarray:
    """Contexte utilisateur -> vecteur [L] (les L derniers jetons, complétés à gauche par <bos>)."""
    tail = list(ids)[-context_len:]
    return np.asarray([bos_id] * (context_len - len(tail)) + tail, dtype=np.int32)


def pad_classification(seqs: list[list[int]], maxlen: int, pad_id: int = 0) -> np.ndarray:
    """Séquences de longueurs variables -> [N, maxlen] ; troncature et padding à DROITE (masquage)."""
    out = np.full((len(seqs), maxlen), pad_id, dtype=np.int32)
    for i, s in enumerate(seqs):
        s = s[:maxlen]
        out[i, : len(s)] = s
    return out
