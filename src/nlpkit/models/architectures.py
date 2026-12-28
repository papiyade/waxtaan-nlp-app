"""Les six architectures récurrentes, pour la classification et le modèle de langage.

SimpleRNN, LSTM, GRU et leurs versions bidirectionnelles (``keras.layers.Bidirectional``,
fusion par concaténation). Une même fonction construit les six variantes : seule la couche
récurrente change, ce qui rend la comparaison équitable.

Choix de conception
-------------------
* Classification (sentiment) : Embedding(mask_zero) -> pile récurrente -> Dropout -> Dense(1, sigmoid),
  perte ``binary_crossentropy``. Le padding est à droite et masqué : les « 0 » ne polluent pas l'état.
* Modèle de langage : Embedding -> pile récurrente -> Dropout -> Dense(V, softmax), perte
  ``sparse_categorical_crossentropy`` (cible = indice du mot suivant, sans one-hot de taille V).
  Le BiRNN lit uniquement la fenêtre de contexte passée (voir ``data.windows``).
* Pas de dropout récurrent : on garde les noyaux cuDNN rapides sur GPU (Colab/Kaggle).
* Écrêtage du gradient (clipnorm=1) : indispensable pour SimpleRNN (gradients explosifs).
"""
from __future__ import annotations

import keras
from keras import layers

from ..config import ARCHITECTURES

_CELLS = {"SimpleRNN": layers.SimpleRNN, "LSTM": layers.LSTM, "GRU": layers.GRU}


def _check_arch(arch: str) -> dict:
    if arch not in ARCHITECTURES:
        raise ValueError(f"Architecture inconnue : {arch!r}. Choix : {list(ARCHITECTURES)}")
    return ARCHITECTURES[arch]


def _recurrent_stack(x, arch: str, units: int, n_layers: int, dropout: float, mask=None):
    spec = _check_arch(arch)
    cell = _CELLS[spec["cell"]]
    for i in range(n_layers):
        last = i == n_layers - 1
        layer = cell(units, return_sequences=not last, name=f"{arch}_{i + 1}")
        if spec["bidirectional"]:
            layer = layers.Bidirectional(layer, merge_mode="concat", name=f"bi_{arch}_{i + 1}")
        # Keras 3 n'attache pas de masque à la sortie des couches récurrentes : sans transmission explicite,
        # la 2e couche d'une pile lirait le padding comme de vrais mots. Testé dans tests/test_models.py.
        x = layer(x, mask=mask) if mask is not None else layer(x)
        if not last and dropout > 0:
            x = layers.Dropout(dropout, name=f"dropout_{i + 1}")(x)
    return x


def make_optimizer(name: str = "adam", learning_rate: float = 1e-3, clipnorm: float = 1.0):
    name = name.lower()
    table = {"adam": keras.optimizers.Adam, "rmsprop": keras.optimizers.RMSprop,
             "adamw": keras.optimizers.AdamW}
    if name not in table:
        raise ValueError(f"Optimiseur inconnu : {name!r}. Choix : {list(table)}")
    return table[name](learning_rate=learning_rate, clipnorm=clipnorm)


def build_classifier(arch: str, vocab_size: int, maxlen: int, emb_dim: int = 100, units: int = 128,
                     n_layers: int = 1, dropout: float = 0.3, learning_rate: float = 1e-3,
                     optimizer: str = "adam") -> keras.Model:
    """Classifieur binaire de tweets (0 = négatif, 1 = positif)."""
    inputs = keras.Input(shape=(maxlen,), dtype="int32", name="tokens")
    x = layers.Embedding(vocab_size, emb_dim, mask_zero=True, name="embedding")(inputs)
    mask = x._keras_mask  # masque du padding (jeton 0), transmis explicitement à chaque couche récurrente
    x = _recurrent_stack(x, arch, units, n_layers, dropout, mask=mask)
    x = layers.Dropout(dropout, name="dropout_out")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="positive_proba")(x)
    model = keras.Model(inputs, outputs, name=f"clf_{arch}")
    model.compile(
        loss="binary_crossentropy",
        optimizer=make_optimizer(optimizer, learning_rate),
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )
    return model


def build_language_model(arch: str, vocab_size: int, context_len: int, emb_dim: int = 100,
                         units: int = 128, n_layers: int = 1, dropout: float = 0.3,
                         learning_rate: float = 1e-3, optimizer: str = "adam") -> keras.Model:
    """Modèle de langage : prédit la distribution du mot suivant à partir de L mots de contexte."""
    inputs = keras.Input(shape=(context_len,), dtype="int32", name="context")
    x = layers.Embedding(vocab_size, emb_dim, name="embedding")(inputs)
    x = _recurrent_stack(x, arch, units, n_layers, dropout)
    x = layers.Dropout(dropout, name="dropout_out")(x)
    outputs = layers.Dense(vocab_size, activation="softmax", name="next_token_proba")(x)
    model = keras.Model(inputs, outputs, name=f"lm_{arch}")
    model.compile(
        loss="sparse_categorical_crossentropy",
        optimizer=make_optimizer(optimizer, learning_rate),
        metrics=[
            keras.metrics.SparseCategoricalAccuracy(name="top1"),
            keras.metrics.SparseTopKCategoricalAccuracy(k=5, name="top5"),
        ],
    )
    return model


def describe_architecture(model: keras.Model) -> dict:
    """Résumé vérifiable : types de couches récurrentes et bidirectionnalité réelle."""
    rec, bidir = [], False
    for layer in model.layers:
        if isinstance(layer, layers.Bidirectional):
            bidir = True
            rec.append(type(layer.forward_layer).__name__)
        elif isinstance(layer, (layers.SimpleRNN, layers.LSTM, layers.GRU)):
            rec.append(type(layer).__name__)
    return {"recurrent_cells": rec, "bidirectional": bidir, "n_params": int(model.count_params())}
