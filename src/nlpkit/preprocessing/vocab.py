"""Vocabulaire mot -> identifiant, partagé entre notebooks, inférence et application."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from ..config import BOS, EOS, PAD, SPECIAL_TOKENS, UNK


class Vocab:
    """Vocabulaire construit UNIQUEMENT sur l'ensemble d'entraînement (pas de fuite)."""

    def __init__(self, itos: list[str]):
        if list(itos[: len(SPECIAL_TOKENS)]) != list(SPECIAL_TOKENS):
            raise ValueError("Les 4 premiers jetons doivent être les jetons spéciaux.")
        self.itos = list(itos)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    # -- construction -------------------------------------------------------------------------
    @classmethod
    def build(cls, token_lists, max_size: int | None = None, min_freq: int = 1) -> "Vocab":
        counts = Counter(t for toks in token_lists for t in toks)
        words = [w for w, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])) if c >= min_freq]
        words = [w for w in words if w not in SPECIAL_TOKENS]
        if max_size is not None:
            words = words[: max(0, max_size - len(SPECIAL_TOKENS))]
        vocab = cls(list(SPECIAL_TOKENS) + words)
        vocab.counts = {w: counts[w] for w in vocab.itos[len(SPECIAL_TOKENS):]}
        return vocab

    # -- propriétés ---------------------------------------------------------------------------
    pad_id, unk_id, bos_id, eos_id = 0, 1, 2, 3
    counts: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self.itos)

    def __contains__(self, word: str) -> bool:
        return word in self.stoi

    # -- encodage / décodage ------------------------------------------------------------------
    def encode(self, tokens) -> list[int]:
        return [self.stoi.get(t, self.unk_id) for t in tokens]

    def decode(self, ids, skip_special: bool = True) -> list[str]:
        out = [self.itos[i] for i in ids if 0 <= i < len(self.itos)]
        return [w for w in out if not (skip_special and w in SPECIAL_TOKENS)]

    def oov_rate(self, token_lists) -> float:
        """Part des occurrences hors vocabulaire (à calculer sur val/test pour la couverture)."""
        total = unk = 0
        for toks in token_lists:
            total += len(toks)
            unk += sum(t not in self.stoi for t in toks)
        return unk / total if total else 0.0

    # -- persistance --------------------------------------------------------------------------
    def save(self, path) -> None:
        Path(path).write_text(json.dumps({"itos": self.itos}, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "Vocab":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["itos"])


assert (PAD, UNK, BOS, EOS) == SPECIAL_TOKENS
