"""Entraînement, historique et sauvegarde des artefacts (modèle, vocabulaire, configuration)."""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import keras
import numpy as np

from ..preprocessing.vocab import Vocab


def _jsonable(obj):
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Non sérialisable : {type(obj)}")


def fit_model(model: keras.Model, train_data, val_data, out_dir=None, epochs: int = 30,
              batch_size: int = 128, patience: int = 3, monitor: str = "val_loss",
              verbose: int = 2) -> dict:
    """Entraîne avec arrêt anticipé (poids du meilleur epoch restaurés) et trace l'historique.

    ``train_data`` / ``val_data`` : tuples (X, y). Le jeu de TEST n'est jamais passé ici.
    Si ``out_dir`` est fourni : meilleurs poids (``best.weights.h5``), ``history.json``, ``train_log.csv``.
    """
    mode = "max" if any(k in monitor for k in ("acc", "auc", "top")) else "min"
    callbacks = [
        keras.callbacks.EarlyStopping(monitor=monitor, mode=mode, patience=patience,
                                      restore_best_weights=True, verbose=0),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=max(1, patience - 1),
                                          min_lr=1e-6, verbose=0),
    ]
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        callbacks += [
            keras.callbacks.ModelCheckpoint(str(out_dir / "best.weights.h5"), monitor=monitor, mode=mode,
                                            save_best_only=True, save_weights_only=True),
            keras.callbacks.CSVLogger(str(out_dir / "train_log.csv")),
        ]
    t0 = time.perf_counter()
    hist = model.fit(train_data[0], train_data[1], validation_data=val_data, epochs=epochs,
                     batch_size=batch_size, callbacks=callbacks, verbose=verbose)
    seconds = time.perf_counter() - t0
    h = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
    series = np.asarray(h[monitor])
    best_epoch = int(series.argmax() if mode == "max" else series.argmin()) + 1
    summary = {
        "history": h, "epochs_run": len(series), "best_epoch": best_epoch, "monitor": monitor,
        "best_" + monitor: float(series[best_epoch - 1]), "train_seconds": round(seconds, 1),
        "n_params": int(model.count_params()), "batch_size": batch_size,
    }
    if out_dir is not None:
        (out_dir / "history.json").write_text(json.dumps(summary, indent=2, default=_jsonable), encoding="utf-8")
    return summary


def save_artifacts(out_dir, model: keras.Model, vocab: Vocab, config: dict, metrics: dict | None = None) -> Path:
    """Sauvegarde cohérente : ``model.keras``, ``vocab.json``, ``config.json`` (+ ``metrics.json``).

    ``config`` doit contenir tout ce dont l'inférence a besoin (task, arch, lang, context_len/maxlen,
    stratégie de nettoyage…). Les versions des bibliothèques sont ajoutées pour la reproductibilité.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(out_dir / "model.keras")
    vocab.save(out_dir / "vocab.json")
    cfg = dict(config)
    cfg["vocab_size"] = len(vocab)
    cfg["versions"] = {"python": platform.python_version(), "keras": keras.__version__,
                       "numpy": np.__version__}
    try:
        import tensorflow as tf

        cfg["versions"]["tensorflow"] = tf.__version__
    except Exception:
        pass
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False, default=_jsonable),
                                         encoding="utf-8")
    if metrics is not None:
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False,
                                                         default=_jsonable), encoding="utf-8")
    return out_dir
