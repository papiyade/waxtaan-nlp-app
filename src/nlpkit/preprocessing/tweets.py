"""Nettoyage de tweets français par expressions régulières.

Trois stratégies comparables (voir ``CLEANING_STRATEGIES``) :

* ``minimal``      : correction HTML, minuscules, suppression de la ponctuation (référence).
* ``standard``     : + URL/mentions/hashtags normalisés, émoticônes et émojis convertis en jetons,
                     allongements réduits, élisions séparées, « ! » et « ? » conservés.
* ``standard_neg`` : ``standard`` + marquage de la portée des négations françaises (suffixe ``_neg``).

Choix volontaires : on NE supprime PAS les accents, les négations, ni les marqueurs émotionnels
(émoticônes, « ! », « ? », contenu des hashtags) car ils portent de l'information de polarité.
"""
from __future__ import annotations

import html
import re
import unicodedata

CLEANING_STRATEGIES = {
    "minimal": "HTML corrigé, minuscules, ponctuation supprimée.",
    "standard": "minimal + URL/mention/hashtag, émoticônes, allongements, élisions, '!' et '?' conservés.",
    "standard_neg": "standard + marquage de la portée des négations (suffixe _neg).",
}

# --- Jetons de remplacement (mots simples : compatibles avec un tokenizer par espaces) ---------
TOK_URL, TOK_USER, TOK_EMO_POS, TOK_EMO_NEG = "tokurl", "tokuser", "emopos", "emoneg"

_URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#(\w+)")
# Entités HTML cassées observées dans le corpus : « & lt; / 3 », « & amp; ».
_HTML_BROKEN = re.compile(r"&\s*(lt|gt|amp|quot|apos)\s*;", re.I)
_HEART_BROKEN = re.compile(r"<\s*/\s*3")          # </3 : cœur brisé
_HEART = re.compile(r"<\s*3")                     # <3  : cœur
_EMO_POS = re.compile(r"(?<![\w/])(?:[:;=][\-o^']?[)\]dDpP3>}]|\^_?\^|[xX][dD](?![a-zA-Z]))(?!\w)")
_EMO_NEG = re.compile(r"(?<![\w/])(?:[:;=][\-o^']?[(\[/\\<{]|>[:;=]\-?\(|D:)(?!\w)")
_EMOJI_POS = set("😀😁😂🤣😃😄😅😆😊😍😘😎👍❤♥💕💖🥰😉🙂")
_EMOJI_NEG = set("😢😭😡😠😞😔😟😩😫😤👎💔😒🙁☹")
_ELONGATION = re.compile(r"(\w)\1{2,}")
_ELISION = re.compile(r"\b(qu|jusqu|lorsqu|puisqu|[cdjlmnst])'(?=\w)")
_TOKEN = re.compile(r"[^\W_]+(?:'[^\W_]+)*'?|[!?]+|[.,;:]")
_APOS = str.maketrans({"’": "'", "‘": "'", "´": "'", "`": "'", "′": "'"})

# Négation française : déclencheurs et portée (tokens marqués après le déclencheur).
_NEG_TRIGGERS = {"pas", "jamais", "rien", "aucun", "aucune", "sans", "ni", "guère", "personne"}
_NEG_CLITICS = {"ne", "n'"}
_PUNCT_STOP = {".", ",", ";", ":", "!", "?"}
NEG_SCOPE = 3
NEG_SUFFIX = "_neg"


def _fix_html_and_unicode(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = _HTML_BROKEN.sub(lambda m: f"&{m.group(1).lower()};", text)
    text = html.unescape(text)
    return text.translate(_APOS)


def _emoticons_to_tokens(text: str) -> str:
    text = _HEART_BROKEN.sub(f" {TOK_EMO_NEG} ", text)
    text = _HEART.sub(f" {TOK_EMO_POS} ", text)
    text = _EMO_POS.sub(f" {TOK_EMO_POS} ", text)
    text = _EMO_NEG.sub(f" {TOK_EMO_NEG} ", text)
    out = []
    for ch in text:
        if ch in _EMOJI_POS:
            out.append(f" {TOK_EMO_POS} ")
        elif ch in _EMOJI_NEG:
            out.append(f" {TOK_EMO_NEG} ")
        else:
            out.append(ch)
    return "".join(out)


_PLACEHOLDERS = {TOK_URL, TOK_USER, TOK_EMO_POS, TOK_EMO_NEG}
_WORD = re.compile(r"[^\W\d_]")


def _is_punct(tok: str) -> bool:
    return all(c in ".,;:!?" for c in tok)


def _canon_run(run: str) -> str:
    """Suite de ! et ? -> jeton canonique : '!', '!!', '?', '??', '?!'."""
    if set(run) == {"!"}:
        return "!" if len(run) == 1 else "!!"
    if set(run) == {"?"}:
        return "?" if len(run) == 1 else "??"
    return "?!"


def _mark_negation(tokens: list[str]) -> list[str]:
    """Suffixe ``_neg`` sur les NEG_SCOPE mots suivant un déclencheur de négation.

    « plus » n'est un déclencheur que précédé de « ne »/« n' » dans la même proposition
    (« je n'en peux plus ») : sinon c'est le comparatif « plus ». La portée s'arrête à la
    ponctuation. Les jetons de remplacement (URL, mention, émoticône) ne sont jamais marqués.
    """
    out, remaining, seen_clitic = [], 0, False
    for tok in tokens:
        if _is_punct(tok):
            remaining, seen_clitic = 0, False
            out.append(tok)
            continue
        if tok in _PLACEHOLDERS:
            out.append(tok)
            continue
        if remaining > 0 and tok not in _NEG_TRIGGERS and _WORD.search(tok):
            out.append(tok + NEG_SUFFIX)
            remaining -= 1
            continue
        if tok in _NEG_CLITICS:
            seen_clitic = True
        if tok in _NEG_TRIGGERS or (tok == "plus" and seen_clitic):
            remaining = NEG_SCOPE
        out.append(tok)
    return out


def clean_tweet(text, strategy: str = "standard") -> str:
    """Nettoie un tweet ; retourne une chaîne de jetons séparés par des espaces."""
    if strategy not in CLEANING_STRATEGIES:
        raise ValueError(f"Stratégie inconnue : {strategy!r}. Choix : {list(CLEANING_STRATEGIES)}")
    if text is None or (isinstance(text, float) and text != text):
        return ""
    text = _fix_html_and_unicode(str(text))
    text = _URL.sub(f" {TOK_URL} ", text)

    if strategy == "minimal":
        text = _MENTION.sub(" ", text)
        text = _HASHTAG.sub(r" \1 ", text)
        text = re.sub(r"[^\w\s']", " ", text.lower())
        return re.sub(r"\s+", " ", text).strip()

    text = _MENTION.sub(f" {TOK_USER} ", text)
    text = _HASHTAG.sub(r" \1 ", text)          # on garde le mot du hashtag : il porte du sens
    text = _emoticons_to_tokens(text)
    text = _ELONGATION.sub(r"\1\1", text.lower())
    text = _ELISION.sub(r"\1' ", text)
    tokens = [_canon_run(t) if t[0] in "!?" else t for t in _TOKEN.findall(text)]
    if strategy == "standard_neg":
        tokens = _mark_negation(tokens)
    # on garde '!' et '?' (intensité/question), on supprime . , ; :
    return " ".join(t for t in tokens if t not in {".", ",", ";", ":"})


def clean_series(texts, strategy: str = "standard") -> list[str]:
    return [clean_tweet(t, strategy) for t in texts]
