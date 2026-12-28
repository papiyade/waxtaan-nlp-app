"""Métriques de classification et de modèle de langage, avec incertitude statistique.

Rappel méthodologique : ces fonctions doivent être appelées sur val (sélection) puis sur test
(évaluation finale, une seule fois par modèle retenu).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

# ----------------------------------------------------------------------------- classification
def classification_metrics(y_true, proba_pos, threshold: float = 0.5, class_names=("négatif", "positif")) -> dict:
    y_true = np.asarray(y_true).astype(int)
    proba_pos = np.asarray(proba_pos, dtype=float).reshape(-1)
    y_pred = (proba_pos >= threshold).astype(int)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba_pos)) if len(np.unique(y_true)) == 2 else None,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "report": classification_report(y_true, y_pred, target_names=list(class_names),
                                        output_dict=True, zero_division=0),
    }


def bootstrap_ci(metric_fn, y_true, y_pred, n_boot: int = 1000, alpha: float = 0.05, seed: int = 42):
    """Intervalle de confiance bootstrap (percentile) d'une métrique ``metric_fn(y_true, y_pred)``."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    stats = [metric_fn(y_true[i], y_pred[i]) for i in (rng.integers(0, n, n) for _ in range(n_boot))]
    return float(np.percentile(stats, 100 * alpha / 2)), float(np.percentile(stats, 100 * (1 - alpha / 2)))


def mcnemar_exact(y_true, pred_a, pred_b) -> dict:
    """Test de McNemar exact (bilatéral) : les deux classifieurs diffèrent-ils significativement ?

    Ne considère que les exemples où exactement un des deux se trompe. Une p-value élevée signifie
    qu'on ne peut PAS affirmer qu'un modèle est meilleur.
    """
    y_true, a, b = (np.asarray(x) for x in (y_true, pred_a, pred_b))
    a_only = int(np.sum((a == y_true) & (b != y_true)))   # A juste, B faux
    b_only = int(np.sum((a != y_true) & (b == y_true)))
    n = a_only + b_only
    p = 1.0 if n == 0 else float(binomtest(a_only, n, 0.5).pvalue)
    return {"a_correct_b_wrong": a_only, "b_correct_a_wrong": b_only, "p_value": p}


# ----------------------------------------------------------------------- modèle de langage
def evaluate_language_model(model, X, y, unk_id: int, batch_size: int = 512, ks=(1, 3, 5)) -> dict:
    """Perte, perplexité et top-k accuracy sur des exemples (contexte -> mot suivant) NON vus.

    * perplexité = exp(perte moyenne) ; valide car le modèle produit une vraie distribution
      (softmax) sur un vocabulaire fixe. Elle n'est comparable qu'entre modèles de MÊME vocabulaire.
    * ``*_known`` : mêmes métriques en excluant les cibles <unk> (mesure sur les mots connus).
    * ``token_losses`` (non sérialisé ici) permet un bootstrap apparié entre deux modèles.
    """
    X, y = np.asarray(X), np.asarray(y)
    losses = np.empty(len(y), dtype=np.float64)
    ranks = np.empty(len(y), dtype=np.int64)
    for start in range(0, len(y), batch_size):
        xb, yb = X[start:start + batch_size], y[start:start + batch_size]
        probs = np.asarray(model(xb, training=False), dtype=np.float64)
        p_true = probs[np.arange(len(yb)), yb]
        losses[start:start + len(yb)] = -np.log(np.clip(p_true, 1e-12, None))
        # rang pessimiste : les ex æquo comptent contre le modèle (jamais de score gonflé par des égalités)
        ranks[start:start + len(yb)] = (probs >= p_true[:, None]).sum(axis=1) - 1  # 0 = meilleur
    known = y != unk_id
    out = {"n_examples": int(len(y)), "loss": float(losses.mean()), "perplexity": float(np.exp(losses.mean())),
           "unk_target_rate": float(1 - known.mean())}
    for k in ks:
        out[f"top{k}"] = float((ranks < k).mean())
    if known.any():
        out["loss_known"] = float(losses[known].mean())
        out["perplexity_known"] = float(np.exp(losses[known].mean()))
        for k in ks:
            out[f"top{k}_known"] = float((ranks[known] < k).mean())
    out["token_losses"] = losses
    return out


def paired_bootstrap_diff(losses_a, losses_b, n_boot: int = 1000, alpha: float = 0.05, seed: int = 42) -> dict:
    """Différence de perte moyenne A − B sur les mêmes exemples, avec IC bootstrap.

    Si l'IC contient 0, la différence n'est pas démontrée. Les tokens d'une même phrase étant
    corrélés, l'IC est indicatif (optimiste) ; le notebook le signale.
    """
    a, b = np.asarray(losses_a), np.asarray(losses_b)
    if a.shape != b.shape:
        raise ValueError("Les deux vecteurs de pertes doivent porter sur les mêmes exemples.")
    d = a - b
    rng = np.random.default_rng(seed)
    means = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"mean_diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "significant": bool(lo > 0 or hi < 0)}


def serializable(metrics: dict) -> dict:
    """Retire les tableaux volumineux avant écriture JSON."""
    return {k: v for k, v in metrics.items() if k != "token_losses"}
