"""Découverte des modèles ENTRAÎNÉS disponibles (aucun modèle n'est inventé ni simulé).

Un modèle est « disponible » s'il possède model.keras + vocab.json + config.json dans models/<tâche>/<architecture>/.
Les performances affichées viennent de metrics.json, écrit par les notebooks : jamais de chiffres codés en dur.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASK_DIRS = {"sentiment": "sentiment", "en": "english", "fr": "french", "wo": "wolof"}
TASK_LABELS = {"sentiment": "Analyse de sentiments (français)", "en": "Autocomplétion — English",
               "fr": "Autocomplétion — Français", "wo": "Autocomplétion — Wolof"}
ARCH_LABELS = {"simplernn": "SimpleRNN", "bi_simplernn": "Bidirectional SimpleRNN", "lstm": "LSTM",
               "bi_lstm": "Bidirectional LSTM", "gru": "GRU", "bi_gru": "Bidirectional GRU"}
ARCH_ORDER = list(ARCH_LABELS)
REQUIRED = ("model.keras", "vocab.json", "config.json")


def models_root() -> Path:
    return Path(os.environ.get("NLPKIT_MODELS_DIR", ROOT / "models"))


@dataclass
class ModelInfo:
    task: str
    arch: str
    path: Path
    config: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    is_best: bool = False

    @property
    def label(self) -> str:
        return ARCH_LABELS.get(self.arch, self.arch)

    @property
    def quick(self) -> bool:
        """Vrai si le modèle vient d'une exécution de CONTRÔLE (résultats sans valeur)."""
        return bool(self.config.get("data", {}).get("quick_mode", False))

    @property
    def mtime(self) -> float:
        try:
            return (self.path / "model.keras").stat().st_mtime
        except OSError:
            return 0.0

    def headline(self) -> dict:
        """Métriques de TEST à afficher ; vide si metrics.json absent."""
        t = self.metrics.get("test", {})
        if self.task == "sentiment":
            keys = {"accuracy": "Accuracy", "f1_macro": "F1 macro", "roc_auc": "AUC"}
        else:
            keys = {"perplexity": "Perplexité", "top1": "Top-1", "top5": "Top-5"}
        return {label: t[k] for k, label in keys.items() if isinstance(t.get(k), (int, float))}


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def discover(task: str) -> list[ModelInfo]:
    """Modèles complets d'une tâche, le meilleur (best.json) en premier, puis l'ordre canonique des architectures."""
    base = models_root() / TASK_DIRS[task]
    if not base.is_dir():
        return []
    best = _read_json(base / "best.json").get("arch")
    out = []
    for d in sorted(p for p in base.iterdir() if p.is_dir() and p.name != "runs"):
        if all((d / f).exists() for f in REQUIRED):
            cfg = _read_json(d / "config.json")
            out.append(ModelInfo(task, d.name, d, cfg, _read_json(d / "metrics.json"), d.name == best))
    out.sort(key=lambda m: (not m.is_best, ARCH_ORDER.index(m.arch) if m.arch in ARCH_ORDER else 99))
    return out


def summary() -> dict[str, list[ModelInfo]]:
    return {t: discover(t) for t in TASK_DIRS}
