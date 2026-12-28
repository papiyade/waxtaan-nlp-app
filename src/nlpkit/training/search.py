"""Recherche d'hyperparamètres : recherche aléatoire graine-fixée, tracée essai par essai.

Pourquoi une recherche aléatoire plutôt qu'une grille complète ? Avec 6 architectures × 7 hyper-
paramètres, une grille explose ; la recherche aléatoire couvre mieux l'espace à budget égal
(Bergstra & Bengio, 2012). Chaque essai est écrit dans un fichier JSONL : rien n'est perdu et
tout est vérifiable. Le critère est calculé sur la VALIDATION (jamais sur train ni sur test).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import keras
import numpy as np
import pandas as pd

DEFAULT_SPACE = {
    "emb_dim": [50, 100, 200],
    "units": [64, 128, 256],
    "n_layers": [1, 2],
    "dropout": [0.2, 0.3, 0.5],
    "learning_rate": ("log", 3e-4, 3e-3),
    "batch_size": [128, 256, 512],
    "optimizer": ["adam", "rmsprop"],
}
FIT_ONLY_KEYS = {"batch_size"}


def sample_params(space: dict, rng: np.random.Generator) -> dict:
    params = {}
    for key, spec in space.items():
        if isinstance(spec, tuple) and spec[0] == "log":
            params[key] = float(np.exp(rng.uniform(np.log(spec[1]), np.log(spec[2]))))
        else:
            params[key] = spec[int(rng.integers(len(spec)))]
            if isinstance(params[key], np.generic):
                params[key] = params[key].item()
    return params


def random_search(build_fn, arch: str, train_data, val_data, n_trials: int = 8, max_epochs: int = 6,
                  patience: int = 2, objective: str = "val_loss", space: dict | None = None,
                  seed: int = 42, log_path=None, verbose: int = 0) -> pd.DataFrame:
    """Teste ``n_trials`` configurations pour ``arch`` ; retourne un DataFrame trié (meilleur d'abord).

    ``build_fn(arch, **params)`` doit renvoyer un modèle compilé. L'objectif est lu à l'epoch optimal
    (poids restaurés), ce qui évite de juger un essai sur un epoch de surapprentissage.
    """
    space = space or DEFAULT_SPACE
    maximize = any(k in objective for k in ("acc", "auc", "top"))
    rng = np.random.default_rng(seed)
    rows = []
    log_file = Path(log_path) if log_path else None
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
    for trial in range(n_trials):
        params = sample_params(space, rng)
        model_params = {k: v for k, v in params.items() if k not in FIT_ONLY_KEYS}
        row = {"arch": arch, "trial": trial, **params}
        keras.backend.clear_session()
        keras.utils.set_random_seed(seed + trial)
        t0 = time.perf_counter()
        try:
            model = build_fn(arch, **model_params)
            cb = keras.callbacks.EarlyStopping(monitor=objective, mode="max" if maximize else "min",
                                               patience=patience, restore_best_weights=True)
            hist = model.fit(train_data[0], train_data[1], validation_data=val_data, epochs=max_epochs,
                             batch_size=params.get("batch_size", 128), callbacks=[cb], verbose=verbose).history
            series = np.asarray(hist[objective])
            best = int(series.argmax() if maximize else series.argmin())
            row.update({objective: float(series[best]), "best_epoch": best + 1,
                        "epochs_run": len(series), "n_params": int(model.count_params()),
                        **{k: float(v[best]) for k, v in hist.items() if k.startswith("val_") and k != objective},
                        "train_loss_at_best": float(hist["loss"][best]), "status": "ok"})
        except Exception as exc:  # mémoire insuffisante, divergence… : on trace et on continue
            row.update({objective: np.nan, "status": f"error: {type(exc).__name__}: {exc}"[:200]})
        row["seconds"] = round(time.perf_counter() - t0, 1)
        rows.append(row)
        if log_file:
            with log_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    df = pd.DataFrame(rows)
    return df.sort_values(objective, ascending=not maximize, na_position="last").reset_index(drop=True)


def best_params(results: pd.DataFrame, space: dict | None = None) -> dict:
    """Extrait les hyperparamètres de la meilleure ligne (types Python natifs)."""
    keys = list((space or DEFAULT_SPACE).keys())
    row = results.iloc[0]
    out = {}
    for k in keys:
        v = row[k]
        out[k] = v.item() if hasattr(v, "item") else v
    return out
