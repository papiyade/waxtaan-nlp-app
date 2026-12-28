"""Autocomplétion : suggestions du mot suivant et génération contrôlée, avec les VRAIS modèles.

Contrôle de la répétition (trois mécanismes combinables) :
* pénalité de répétition : la probabilité d'un mot récemment utilisé est divisée par ``repetition_penalty`` ;
* blocage des n-grammes : on interdit tout mot qui recréerait un n-gramme déjà présent (défaut n=3) ;
* échantillonnage (température, top-k, top-p) au lieu du seul argmax, qui boucle facilement.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from ..config import LANGUAGES
from ..data.windows import encode_context
from ..preprocessing.text_lm import detokenize, tokenize
from ..preprocessing.vocab import Vocab
from .sentiment import ArtifactError, _require

MAX_CONTEXT_CHARS = 2000
MAX_NEW_TOKENS = 100


def banned_by_ngram(ids: list[int], n: int) -> set[int]:
    """Mots interdits car ils recréeraient un n-gramme déjà présent dans ``ids``."""
    if n < 2 or len(ids) < n - 1:
        return set()
    prefix = tuple(ids[-(n - 1):])
    return {ids[i + n - 1] for i in range(len(ids) - n + 1) if tuple(ids[i:i + n - 1]) == prefix}


class AutocompleteEngine:
    def __init__(self, model, vocab: Vocab, config: dict):
        self.model, self.vocab, self.config = model, vocab, config
        self.lang = config["lang"]
        self.context_len = int(config["context_len"])
        if int(model.input_shape[1]) != self.context_len or int(model.output_shape[-1]) != len(vocab):
            raise ArtifactError("Incohérence modèle / vocabulaire / configuration.")
        self._blocked = np.array([vocab.pad_id, vocab.unk_id, vocab.bos_id])

    @classmethod
    def load(cls, directory) -> "AutocompleteEngine":
        import keras

        d = Path(directory)
        config = json.loads(_require(d / "config.json", "config.json").read_text(encoding="utf-8"))
        if config.get("lang") not in LANGUAGES:
            raise ArtifactError("Langue absente ou invalide dans config.json.")
        vocab = Vocab.load(_require(d / "vocab.json", "vocab.json"))
        model = keras.models.load_model(_require(d / "model.keras", "model.keras"), compile=False)
        return cls(model, vocab, config)

    # -- distribution du mot suivant ----------------------------------------------------------
    def _probs(self, ids: list[int]) -> np.ndarray:
        x = encode_context(ids, self.context_len, self.vocab.bos_id)[None, :]
        return np.asarray(self.model(x, training=False), dtype=np.float64)[0]

    def _prepare(self, text: str):
        text = (text or "")[:MAX_CONTEXT_CHARS]
        tokens = tokenize(text, self.lang)
        ids = self.vocab.encode(tokens)
        return tokens, ids, sum(i == self.vocab.unk_id for i in ids)

    def top_k_next(self, text: str, k: int = 5) -> list[tuple[str, float]]:
        """Les k mots suivants les plus probables (probabilités renormalisées hors jetons spéciaux).

        Un texte vide est un contexte valable : on obtient les débuts de phrase les plus probables.
        """
        _, ids, _ = self._prepare(text)
        p = self._probs(ids)
        p[self._blocked] = 0.0
        p[self.vocab.eos_id] = 0.0
        p /= p.sum() or 1.0
        top = np.argsort(-p)[:k]
        return [(self.vocab.itos[i], float(p[i])) for i in top]

    # -- génération -----------------------------------------------------------------------------
    def generate(self, text: str, n_tokens: int = 15, strategy: str = "sample", temperature: float = 0.8,
                 top_k: int = 40, top_p: float = 0.95, repetition_penalty: float = 1.3,
                 no_repeat_ngram: int = 3, seed: int | None = None, first_token: int | None = None) -> dict:
        """Continue ``text`` de ``n_tokens`` jetons (mots/ponctuation) avec le modèle entraîné.

        strategy : "greedy" (argmax, déterministe) ou "sample" (température + top-k + top-p).
        ``<eos>`` marque une fin de phrase apprise : le contexte est alors réinitialisé (nouvelle phrase).
        """
        if strategy not in {"greedy", "sample"}:
            raise ValueError("strategy doit valoir 'greedy' ou 'sample'")
        n_tokens = int(max(1, min(n_tokens, MAX_NEW_TOKENS)))
        rng = np.random.default_rng(seed)
        ctx_tokens, ids, n_unk = self._prepare(text)
        history = list(ids)             # sert aux pénalités / n-grammes
        sent_ids = list(ids)            # contexte de la phrase courante
        generated: list[str] = []

        steps, guard = 0, 0
        while steps < n_tokens and guard < n_tokens * 4:
            guard += 1
            p = self._probs(sent_ids)
            p[self._blocked] = 0.0
            if not sent_ids:                      # début de phrase : une phrase n'est jamais vide
                p[self.vocab.eos_id] = 0.0
            logp = np.log(np.clip(p, 1e-12, None))
            if strategy == "sample":
                logp = logp / max(temperature, 1e-3)
            if repetition_penalty > 1.0:
                recent = history[-30:]
                for tok in set(recent):
                    logp[tok] -= math.log(repetition_penalty) * min(recent.count(tok), 3)
            for tok in banned_by_ngram(history, no_repeat_ngram):
                logp[tok] = -np.inf
            logp[self._blocked] = -np.inf

            if first_token is not None and steps == 0:
                nxt = int(first_token)
            elif strategy == "greedy":
                nxt = int(np.argmax(logp))
            else:
                nxt = int(self._sample(logp, top_k, top_p, rng))

            if nxt == self.vocab.eos_id:   # fin de phrase : on repart d'un contexte vierge
                sent_ids = []
                continue
            generated.append(self.vocab.itos[nxt])
            history.append(nxt)
            sent_ids.append(nxt)
            steps += 1

        continuation = detokenize(generated, self.lang)
        full = detokenize(ctx_tokens + generated, self.lang)
        return {"continuation": continuation, "full_text": full, "tokens": generated,
                "context_tokens": len(ctx_tokens), "unknown_context_tokens": int(n_unk),
                "empty_context": len(ctx_tokens) == 0}

    @staticmethod
    def _sample(logp: np.ndarray, top_k: int, top_p: float, rng) -> int:
        order = np.argsort(-logp)
        if top_k and top_k > 0:
            order = order[:top_k]
        probs = np.exp(logp[order] - logp[order].max())
        probs = np.where(np.isfinite(logp[order]), probs, 0.0)
        probs /= probs.sum()
        if 0 < top_p < 1:
            cum = np.cumsum(probs)
            keep = max(1, int(np.searchsorted(cum, top_p) + 1))
            order, probs = order[:keep], probs[:keep] / probs[:keep].sum()
        return int(rng.choice(order, p=probs))

    def suggestions(self, text: str, n_suggestions: int = 3, n_tokens: int = 12, **kwargs) -> list[dict]:
        """Plusieurs propositions distinctes : chacune démarre par un des mots les plus probables,
        puis se poursuit de façon déterministe (greedy + pénalités). Aucune phrase n'est prédéfinie."""
        n_suggestions = int(max(1, min(n_suggestions, 5)))
        _, ids, _ = self._prepare(text)
        p = self._probs(ids)
        p[self._blocked] = 0.0
        p[self.vocab.eos_id] = 0.0
        firsts = np.argsort(-p)[:n_suggestions]
        out = []
        for tok in firsts:
            res = self.generate(text, n_tokens=n_tokens, strategy="greedy", first_token=int(tok), **kwargs)
            res["first_token_proba"] = float(p[tok] / p.sum())
            out.append(res)
        return out
