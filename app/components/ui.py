"""Composants d'interface réutilisables (HTML/CSS maîtrisé). Tout texte utilisateur est échappé."""
from __future__ import annotations

from html import escape as esc
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
PRODUCT = "Waxtaan"

def inject_css() -> None:
    css = (APP_DIR / "styles" / "theme.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<div class="wx-note">{esc(text)}</div>', unsafe_allow_html=True)


def empty_state(title: str, text: str, steps: list[str] | None = None) -> None:
    items = "".join(f"<li>{s}</li>" for s in (steps or []))   # steps : HTML de confiance écrit dans le code
    st.markdown(f'<div class="wx-empty"><h4>{esc(title)}</h4><p>{esc(text)}</p>{"<ol>" + items + "</ol>" if items else ""}</div>',
                unsafe_allow_html=True)


def quick_warning(is_quick: bool) -> None:
    if is_quick:
        note("Ce modèle provient d'une exécution de CONTRÔLE (données et epochs réduits) : ses résultats n'ont aucune valeur scientifique.")


def prob_bars(items: list[tuple[str, float]]) -> None:
    rows = "".join(
        f'<div class="wx-bar-row"><span>{esc(str(l))}</span><div class="wx-bar-track"><div class="wx-bar-fill" '
        f'style="width:{max(0.0, min(1.0, p)) * 100:.1f}%"></div></div><span class="wx-bar-val">{p * 100:.1f}%</span></div>' for l, p in items)
    st.markdown(f'<div class="wx-panel">{rows}</div>', unsafe_allow_html=True)


def sentiment_result(label_name: str, p_pos: float, model_label: str, n_tokens: int, n_unknown: int) -> None:
    pos = label_name == "positif"
    conf = p_pos if pos else 1 - p_pos
    st.markdown(
        f'<div class="wx-result"><div class="wx-label">Sentiment prédit · {esc(model_label)}</div>'
        f'<div class="wx-verdict {"pos" if pos else "neg"}">{esc(label_name.capitalize())}</div>'
        f'<div class="wx-sub">Probabilité de cette classe : {conf * 100:.1f} % · {n_tokens} mots analysés dont {n_unknown} inconnus</div>'
        f'<div class="wx-gauge"><div class="neg" style="width:{(1 - p_pos) * 100:.1f}%"></div><div class="pos" style="width:{p_pos * 100:.1f}%"></div></div>'
        f'<div class="wx-gauge-legend"><span style="color:var(--wx-neg)">Négatif {(1 - p_pos) * 100:.1f} %</span>'
        f'<span style="color:var(--wx-pos)">Positif {p_pos * 100:.1f} %</span></div></div>', unsafe_allow_html=True)


def generation_card(prompt: str, continuation: str, caption: str = "") -> None:
    p = esc(prompt)
    sep = " " if prompt and not prompt.endswith((" ", "'")) and continuation else ""
    st.markdown(f'<div class="wx-gen">{"<span class=prompt>" + p + "</span>" if p else ""}{sep}<span class="cont">{esc(continuation)}</span></div>'
                + (f'<div class="wx-sub" style="margin:.1rem .4rem .4rem">{esc(caption)}</div>' if caption else ""), unsafe_allow_html=True)
