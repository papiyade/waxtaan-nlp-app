import os, sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
_APP = Path(__file__).resolve().parents[1]          # rend components/, services/ et nlpkit importables
for _p in (_APP, _APP.parent / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import time

import streamlit as st

from components import ui
from services import loaders, registry

LANG_LABEL = {"en": "English", "fr": "Français", "wo": "Wolof"}
STARTERS = {"en": ["I think that", "She was walking"], "fr": ["Je pense que", "Il était une fois"], "wo": ["Nanga def", "Maa ngi fi"]}

summ = {k: registry.discover(k) for k in LANG_LABEL}
st.session_state.setdefault("w_lang", "fr")
lang = st.radio("Langue", list(LANG_LABEL), format_func=lambda k: f"{LANG_LABEL[k]} · {len(summ[k])} modèle(s)" if summ[k] else f"{LANG_LABEL[k]} · indisponible",
                horizontal=True, key="w_lang")
models = summ[lang]
if not models:
    ui.empty_state(f"Aucun modèle d'autocomplétion pour {LANG_LABEL[lang]}", "Aucune génération n'est simulée : un modèle entraîné doit d'abord être installé.",
                   ["Exécuter le notebook correspondant (<code>02</code> pour l'anglais et le français, <code>03</code> pour le wolof) sur Colab ou Kaggle.",
                    f"Copier le dossier <code>models/{registry.TASK_DIRS[lang]}</code> dans le projet puis relancer l'application."])
    st.stop()

by_label = {m.label: m for m in models}
for k, v in {f"w_model_{lang}": next(iter(by_label)), f"w_ac_text_{lang}": "", "w_len": 15, "w_mode": "Propositions",
             "w_nsug": 3, "w_temp": 0.8, "w_topp": 0.95, "w_rep": 1.3, "w_ngram": 3, "w_seed": 42}.items():
    st.session_state.setdefault(k, v)
if st.session_state[f"w_model_{lang}"] not in by_label:
    st.session_state[f"w_model_{lang}"] = next(iter(by_label))
def use_starter(value):
    st.session_state[f"w_ac_text_{lang}"] = value
text = st.text_area("Début de phrase", key=f"w_ac_text_{lang}", height=130, max_chars=2000,
                    placeholder="Écrivez le début d’une phrase, ou laissez vide")
for col, s in zip(st.columns(len(STARTERS[lang])), STARTERS[lang]):
    col.button(s, key=f"st_{lang}_{s}", on_click=use_starter, args=(s,), width="stretch")
choice = st.selectbox("Architecture", list(by_label), key=f"w_model_{lang}")
with st.expander("Paramètres avancés"):
    a1, a2 = st.columns(2)
    n_tokens = a1.slider("Longueur (mots)", 1, 60, key="w_len")
    n_sug = a2.slider("Nombre de propositions", 1, 5, key="w_nsug")
    mode = st.radio("Mode", ["Propositions", "Créatif"], horizontal=True, key="w_mode",
                    help="Propositions : débuts différents puis suite déterministe. Créatif : échantillonnage aléatoire.")
    temperature = a1.slider("Température (mode créatif)", 0.3, 1.5, step=0.05, key="w_temp")
    top_p = a2.slider("Top-p (mode créatif)", 0.5, 1.0, step=0.01, key="w_topp")
    rep_pen = a1.slider("Pénalité de répétition", 1.0, 2.0, step=0.05, key="w_rep")
    ngram = a2.selectbox("Blocage des n-grammes répétés", [0, 2, 3, 4], key="w_ngram", help="0 = désactivé")
    seed = st.number_input("Graine aléatoire", 0, 10_000, key="w_seed")

b1, b2 = st.columns([3, 1])
go = b1.button("Générer la suite", type="primary", width="stretch")
regen = b2.button("Régénérer", width="stretch")
if go or regen:
    m = by_label[choice]
    engine, err = loaders.load_engine(str(m.path), m.mtime)
    if err:
        st.error(err)
    else:
        base_seed = int(seed) + (int(time.time()) % 1000 if regen else 0)
        with st.spinner("Génération en cours…"):
            if mode == "Propositions":
                outs = engine.suggestions(text, n_suggestions=n_sug, n_tokens=n_tokens, repetition_penalty=rep_pen, no_repeat_ngram=ngram)
            else:
                outs = [engine.generate(text, n_tokens=n_tokens, strategy="sample", temperature=temperature, top_p=top_p,
                                        repetition_penalty=rep_pen, no_repeat_ngram=ngram, seed=base_seed + i) for i in range(n_sug)]
            nxt = engine.top_k_next(text, 8)
        st.session_state["ac_out"] = {"outs": outs, "next": nxt, "prompt": text, "quick": m.quick, "label": m.label, "lang": lang}

res = st.session_state.get("ac_out")
if res and res["lang"] == lang:
    ui.quick_warning(res["quick"])
    first = res["outs"][0]
    if first["empty_context"]:
        st.info("Texte vide : le modèle propose des débuts de phrase.")
    elif first["unknown_context_tokens"]:
        st.warning(f"{first['unknown_context_tokens']} mot(s) de votre texte sont inconnus du modèle (vocabulaire limité au corpus d'entraînement).")
    st.markdown(f'<div class="wx-label" style="margin-top:1rem">Continuations · {res["label"]}</div>', unsafe_allow_html=True)
    for i, o in enumerate(res["outs"], 1):
        ui.generation_card(res["prompt"].strip(), o["continuation"], f"Proposition {i}")
        st.code(o["continuation"], language=None)   # l'icône de copie de ce bloc copie la continuation
    st.markdown('<div class="wx-label" style="margin-top:1.2rem">Mots suivants les plus probables</div>', unsafe_allow_html=True)
    ui.prob_bars(res["next"])
    st.caption("Les continuations sont produites par le modèle entraîné ; leur correction linguistique n'est pas garantie (voir la page « Démarche scientifique »).")
