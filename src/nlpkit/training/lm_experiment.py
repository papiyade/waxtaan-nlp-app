"""Briques de l'expérience d'autocomplétion, partagées par les notebooks 2 (EN, FR) et 3 (WO).

Chaque fonction correspond à une étape du protocole ; les notebooks les appellent une à une et affichent
les résultats, pour que la démarche reste visible sans dupliquer le code.
"""
from __future__ import annotations

import time
from collections import Counter

import keras
import numpy as np
import pandas as pd

from ..config import ARCH_NAMES, SEED, set_global_seed
from ..data.splits import count_overlap, split_documents
from ..data.windows import make_lm_windows
from ..evaluation.generation_metrics import generation_summary
from ..evaluation.metrics import evaluate_language_model
from ..inference.autocomplete import AutocompleteEngine
from ..models.architectures import build_language_model
from ..preprocessing.text_lm import detokenize, documents_to_sentence_tokens
from ..preprocessing.vocab import Vocab
from .search import best_params, random_search
from .trainer import fit_model


# ------------------------------------------------------------------------------------ données
def prepare_sentences(docs: list[str], lang: str, ratios=(0.8, 0.1, 0.1), seed: int = SEED, mode: str = "random") -> dict:
    """Documents -> phrases tokenisées par ensemble, SANS fuite.

    1. dédoublonnage + découpage PAR DOCUMENT ; 2. segmentation en phrases à l'intérieur de chaque ensemble ;
    3. retrait des phrases de val/test déjà présentes dans un ensemble précédent (phrases répétées d'un document à l'autre).
    """
    tr_d, va_d, te_d, rep = split_documents(docs, ratios, seed, mode)
    tr, va, te = (documents_to_sentence_tokens(d, lang) for d in (tr_d, va_d, te_d))
    seen = {tuple(s) for s in tr}
    va_f = [s for s in va if tuple(s) not in seen]
    seen |= {tuple(s) for s in va_f}
    te_f = [s for s in te if tuple(s) not in seen]
    rep.update({"sentences_train": len(tr), "sentences_val": len(va_f), "sentences_test": len(te_f),
                "val_sentences_removed_as_seen": len(va) - len(va_f), "test_sentences_removed_as_seen": len(te) - len(te_f)})
    rep["overlap_sentences"] = count_overlap([tuple(s) for s in tr], [tuple(s) for s in va_f], [tuple(s) for s in te_f])
    return {"train": tr, "val": va_f, "test": te_f, "report": rep}


def vocab_coverage_table(train_sents, val_sents, sizes, min_freq: int = 2) -> pd.DataFrame:
    """Taille de vocabulaire -> part de mots de VALIDATION hors vocabulaire (sans entraîner de modèle).

    On ne choisit pas la taille par la perplexité : elle dépend du vocabulaire (plus de <unk> = plus facile).
    """
    rows = []
    for size in sizes:
        v = Vocab.build(train_sents, max_size=size, min_freq=min_freq)
        rows.append({"taille demandée": size, "taille réelle": len(v), "OOV validation (%)": 100 * v.oov_rate(val_sents)})
    return pd.DataFrame(rows).drop_duplicates("taille réelle").reset_index(drop=True)


def choose_vocab_size(table: pd.DataFrame, target_oov_pct: float = 3.0) -> int:
    """Plus petite taille dont l'OOV de validation est ≤ cible ; à défaut, la plus grande."""
    ok = table[table["OOV validation (%)"] <= target_oov_pct]
    return int((ok if len(ok) else table).iloc[0 if len(ok) else -1]["taille demandée"])


def to_ids(vocab: Vocab, sents) -> list[list[int]]:
    return [vocab.encode(s) for s in sents]


def build_windows(vocab: Vocab, sents, context_len: int, max_examples: int | None = None, seed: int = SEED):
    return make_lm_windows(to_ids(vocab, sents), context_len, vocab.bos_id, vocab.eos_id, max_examples, seed)


# --------------------------------------------------------------------------- référence n-grammes
class NGramBaseline:
    """Unigramme / bigramme interpolé : référence non neuronale de perplexité (mêmes cibles que les réseaux)."""

    def __init__(self, vocab: Vocab):
        self.V, self.bos, self.eos = len(vocab), vocab.bos_id, vocab.eos_id
        self.uni = Counter(); self.bi = Counter(); self.ctx = Counter(); self.total = 0

    def fit(self, sent_ids) -> "NGramBaseline":
        for ids in sent_ids:
            prev = self.bos
            for tok in list(ids) + [self.eos]:
                self.uni[tok] += 1; self.bi[(prev, tok)] += 1; self.ctx[prev] += 1; self.total += 1
                prev = tok
        return self

    def losses(self, sent_ids, lam: float = 0.7) -> np.ndarray:
        out = []
        for ids in sent_ids:
            prev = self.bos
            for tok in list(ids) + [self.eos]:
                p_uni = (self.uni[tok] + 1) / (self.total + self.V)
                c = self.ctx[prev]
                p = lam * (self.bi[(prev, tok)] / c) + (1 - lam) * p_uni if c else p_uni
                out.append(-np.log(p)); prev = tok
        return np.asarray(out)

    def fit_lambda(self, val_ids, grid=(0.0, 0.2, 0.4, 0.6, 0.8, 0.9)) -> float:
        return float(min(grid, key=lambda l: self.losses(val_ids, l).mean()))


# ----------------------------------------------------------------------------- entraînement
REF_CFG = dict(emb_dim=100, units=128, n_layers=1, dropout=0.3, learning_rate=1e-3, optimizer="adam")


def context_len_study(vocab, train_sents, val_sents, candidates, epochs=4, max_train=200_000, max_val=40_000,
                      arch="gru", seed=SEED) -> pd.DataFrame:
    """Étude à un facteur : longueur du contexte (même vocabulaire, donc perte comparable). Critère : val_loss."""
    rows = []
    for L in candidates:
        keras.backend.clear_session(); set_global_seed(seed)
        Xa, ya = build_windows(vocab, train_sents, L, max_train, seed)
        Xb, yb = build_windows(vocab, val_sents, L, max_val, seed)
        m = build_language_model(arch, len(vocab), L, **REF_CFG)
        r = fit_model(m, (Xa, ya), (Xb, yb), epochs=epochs, batch_size=256, patience=2, verbose=0)
        rows.append({"contexte L": L, "exemples train": len(Xa), "val_loss": r["best_val_loss"],
                     "perplexité val": float(np.exp(r["best_val_loss"])), "val top5": r["history"]["val_top5"][r["best_epoch"] - 1]})
    return pd.DataFrame(rows)


def lm_search(archs, vocab, L, Xs, ys, Xsv, ysv, n_trials, max_epochs, log_path, seed=SEED):
    """Recherche aléatoire par architecture (critère : perte de validation). Retourne (résultats, meilleures configs)."""
    build = lambda arch, **p: build_language_model(arch, len(vocab), L, **p)
    results, best = {}, {}
    for a in archs:
        t0 = time.perf_counter()
        results[a] = random_search(build, a, (Xs, ys), (Xsv, ysv), n_trials=n_trials, max_epochs=max_epochs, patience=2,
                                   objective="val_loss", seed=seed, log_path=log_path)
        best[a] = best_params(results[a])
        results[a].attrs["seconds"] = round(time.perf_counter() - t0, 1)
    return results, best


def lm_train_all(archs, vocab, L, best_cfg, train, val, runs_dir, epochs, patience=3, verbose=2, seed=SEED):
    models, fits = {}, {}
    for a in archs:
        keras.backend.clear_session(); set_global_seed(seed)
        cfg = dict(best_cfg[a]); bs = cfg.pop("batch_size")
        model = build_language_model(a, len(vocab), L, **cfg)
        fits[a] = fit_model(model, train, val, out_dir=None if runs_dir is None else runs_dir / a, epochs=epochs,
                            batch_size=bs, patience=patience, monitor="val_loss", verbose=verbose)
        models[a] = model
    return models, fits


# ---------------------------------------------------------------------------------- génération
def make_prompts(sents, lang: str, n: int = 20, k_tokens: int = 3, min_len: int = 8, seed: int = SEED):
    """Amorces tirées de phrases de TEST : (début, suite réelle). Aucun texte n'est inventé à la main."""
    cands = [s for s in sents if len(s) >= min_len]
    idx = np.random.default_rng(seed).permutation(len(cands))[:n]
    return [(detokenize(cands[i][:k_tokens], lang), detokenize(cands[i][k_tokens:k_tokens + 12], lang)) for i in idx]


def engine_from_memory(model, vocab, lang, L) -> AutocompleteEngine:
    return AutocompleteEngine(model, vocab, {"lang": lang, "context_len": L})


GEN_SETTINGS = {
    "greedy sans contrôle": dict(strategy="greedy", repetition_penalty=1.0, no_repeat_ngram=0),
    "greedy + pénalité + blocage 3-grammes": dict(strategy="greedy", repetition_penalty=1.3, no_repeat_ngram=3),
    "échantillonnage + contrôles": dict(strategy="sample", temperature=0.8, top_k=40, top_p=0.95, repetition_penalty=1.3, no_repeat_ngram=3),
}


def compare_generation_settings(engine, prompts, n_tokens=25, seed=SEED) -> pd.DataFrame:
    rows = []
    for name, kw in GEN_SETTINGS.items():
        gens = [engine.generate(p, n_tokens=n_tokens, seed=seed + i, **kw)["tokens"] for i, (p, _) in enumerate(prompts)]
        rows.append({"réglage": name, **generation_summary(gens, 3)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------ utilitaires
def choose_min_freq(train_sents, small_corpus_tokens: int = 100_000) -> int:
    """min_freq = 1 pour un corpus minuscule (< 100 000 jetons : écarter les mots rares détruirait le peu de données),
    sinon 2. Règle documentée dans les notebooks."""
    return 1 if sum(len(s) for s in train_sents) < small_corpus_tokens else 2


def flat_targets(sent_ids, eos_id: int) -> np.ndarray:
    """Cibles dans l'ordre exact des fenêtres (mots de chaque phrase puis <eos>) : aligne la référence n-grammes."""
    return np.asarray([t for ids in sent_ids for t in list(ids) + [eos_id]], dtype=np.int64)
