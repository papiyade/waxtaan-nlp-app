"""Graphiques réutilisables (titres, axes et légendes en français). Matplotlib uniquement."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

PALETTE = ["#4C6EF5", "#F76707", "#12B886", "#E64980", "#7048E8", "#868E96"]


def plot_class_distribution(counts: dict, title="Distribution des classes", ax=None):
    ax = ax or plt.gca()
    ax.bar([str(k) for k in counts], list(counts.values()), color=PALETTE[: len(counts)])
    ax.set(title=title, xlabel="Classe", ylabel="Nombre d'exemples")
    for i, v in enumerate(counts.values()):
        ax.text(i, v, f"{v:,}".replace(",", " "), ha="center", va="bottom", fontsize=9)
    return ax


def plot_length_hist(lengths, title="Longueur des textes", xlabel="Nombre de jetons", ax=None):
    ax = ax or plt.gca()
    ax.hist(lengths, bins=40, color=PALETTE[0], alpha=0.85)
    ax.axvline(np.percentile(lengths, 95), color=PALETTE[1], ls="--", label="95e percentile")
    ax.set(title=title, xlabel=xlabel, ylabel="Fréquence")
    ax.legend()
    return ax


def plot_history(histories: dict, metric: str = "loss", title=None, ax=None):
    """``histories`` : {nom: dict history Keras}. Trace train (pointillé) et validation (plein)."""
    ax = ax or plt.gca()
    for i, (name, h) in enumerate(histories.items()):
        c = PALETTE[i % len(PALETTE)]
        ax.plot(h[metric], ls="--", color=c, alpha=0.7)
        if f"val_{metric}" in h:
            ax.plot(h[f"val_{metric}"], color=c, label=name)
    ax.set(title=title or f"Évolution de {metric} (pointillé : entraînement, plein : validation)",
           xlabel="Epoch", ylabel=metric)
    ax.legend(fontsize=8)
    return ax


def plot_confusion_matrix(cm, class_names=("négatif", "positif"), title="Matrice de confusion", ax=None):
    ax = ax or plt.gca()
    cm = np.asarray(cm)
    ax.imshow(cm, cmap="Blues")
    ax.set(title=title, xlabel="Classe prédite", ylabel="Classe réelle",
           xticks=range(len(class_names)), yticks=range(len(class_names)),
           xticklabels=class_names, yticklabels=class_names)
    thresh = cm.max() / 2 if cm.max() else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:,}".replace(",", " "), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    return ax


def plot_model_comparison(df, metric: str, title=None, ax=None, lower_is_better=False, label_col="model"):
    """Barres horizontales triées ; ``df`` possède les colonnes ``label_col`` et ``metric``."""
    ax = ax or plt.gca()
    d = df.sort_values(metric, ascending=not lower_is_better)
    ax.barh(d[label_col], d[metric], color=PALETTE[0])
    ax.set(title=title or f"Comparaison des modèles — {metric}", xlabel=metric, ylabel="Architecture")
    for y, v in enumerate(d[metric]):
        ax.text(v, y, f" {v:.3f}", va="center", fontsize=9)
    ax.invert_yaxis()
    return ax
