"""Normalisation, tokenisation et détokenisation pour l'autocomplétion (en / fr / wo).

Principes :
* Unicode NFC : indispensable pour le wolof (ë, ñ, ŋ, à, é, ó…) car un même caractère peut
  exister sous forme composée ou décomposée ; sans NFC, deux graphies visuellement identiques
  deviendraient deux mots différents.
* Les diacritiques ne sont JAMAIS supprimés ni fusionnés automatiquement : on mesure les variantes
  (``diacritic_variants``) mais on ne décide pas à la place des locuteurs que « ñ » = « n ».
* Minuscules (``str.lower`` gère aussi Ŋ -> ŋ).
* Ponctuation de fin de phrase conservée comme jetons (. , ! ? ; :) pour que le modèle
  puisse produire des phrases ponctuées.
* Français : les élisions sont séparées (« l'homme » -> « l' » + « homme ») pour limiter
  la taille du vocabulaire ; elles sont recollées à la détokenisation.
"""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict

from ..config import LANGUAGES

_APOS = str.maketrans({"’": "'", "‘": "'", "´": "'", "`": "'", "′": "'"})
_QUOTES = str.maketrans({"“": '"', "”": '"', "«": '"', "»": '"', "„": '"'})
_INVISIBLE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
_WS = re.compile(r"\s+")

_PUNCT = r"[.,!?;:]"
_WORD = r"\w+(?:['\-]\w+)*"
_ELISION = r"(?:qu|jusqu|lorsqu|puisqu|[cdjlmnst])'(?=\w)"
_TOKEN_FR = re.compile(f"{_ELISION}|{_WORD}|{_PUNCT}")
_TOKEN_DEFAULT = re.compile(f"{_WORD}|{_PUNCT}")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def normalize_text(text: str, lang: str = "en") -> str:
    """NFC, apostrophes/guillemets typographiques unifiés, caractères invisibles retirés, minuscules."""
    _check_lang(lang)
    text = unicodedata.normalize("NFC", str(text))
    text = _INVISIBLE.sub("", text).translate(_APOS).translate(_QUOTES)
    return _WS.sub(" ", text).strip().lower()


def tokenize(text: str, lang: str = "en") -> list[str]:
    """Texte brut -> liste de jetons (mots, élisions françaises, ponctuation)."""
    _check_lang(lang)
    pattern = _TOKEN_FR if LANGUAGES[lang]["split_elision"] else _TOKEN_DEFAULT
    return pattern.findall(normalize_text(text, lang))


def detokenize(tokens: list[str], lang: str = "en", capitalize: bool = False) -> str:
    """Jetons -> texte lisible : pas d'espace avant la ponctuation ni après une élision."""
    out: list[str] = []
    glue_next = False
    for tok in tokens:
        if out and re.fullmatch(_PUNCT, tok):
            out[-1] += tok
        elif out and glue_next:
            out[-1] += tok
        else:
            out.append(tok)
        glue_next = tok.endswith("'") and len(tok) <= 7 and LANGUAGES[lang]["split_elision"]
    text = " ".join(out)
    if capitalize:
        text = re.sub(r"(^|[.!?]\s+)(\w)", lambda m: m.group(1) + m.group(2).upper(), text)
    return text


def segment_sentences(text: str) -> list[str]:
    """Découpe en phrases (fin de phrase . ! ? ou retour à la ligne)."""
    return [s.strip() for s in _SENT_SPLIT.split(text) if s and s.strip()]


def documents_to_sentence_tokens(docs: list[str], lang: str, min_tokens: int = 2) -> list[list[str]]:
    """Liste de documents -> liste de phrases tokenisées.

    À appeler APRÈS le découpage train/val/test des documents : segmenter avant le découpage
    mettrait des phrases voisines d'un même paragraphe de part et d'autre de la séparation.
    """
    sentences = []
    for doc in docs:
        for sent in segment_sentences(doc):
            toks = tokenize(sent, lang)
            if len(toks) >= min_tokens:
                sentences.append(toks)
    return sentences


def _fold(word: str) -> str:
    """Repli ASCII (suppression des diacritiques) — UNIQUEMENT pour mesurer les variantes."""
    decomposed = unicodedata.normalize("NFD", word)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).replace("ŋ", "n")


def diacritic_variants(tokens: list[str]) -> dict[str, list[str]]:
    """Mots qui ne diffèrent que par leurs diacritiques (ex. « ñëw » / « new »).

    Sert à documenter les variantes d'écriture d'un corpus ; ne fusionne rien.
    """
    groups: dict[str, set[str]] = defaultdict(set)
    for tok in set(tokens):
        if tok.isalpha():
            groups[_fold(tok)].add(tok)
    return {k: sorted(v) for k, v in groups.items() if len(v) > 1}


def character_inventory(texts: list[str]) -> dict[str, int]:
    """Fréquence des caractères non ASCII (utile pour auditer le wolof : ë ñ ŋ à é ó…)."""
    counts: dict[str, int] = defaultdict(int)
    for t in texts:
        for c in unicodedata.normalize("NFC", str(t)):
            if ord(c) > 127:
                counts[c] += 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def _check_lang(lang: str) -> None:
    if lang not in LANGUAGES:
        raise ValueError(f"Langue non supportée : {lang!r}. Choix : {list(LANGUAGES)}")
