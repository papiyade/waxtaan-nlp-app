"""Point d'entrée : streamlit run app/streamlit_app.py  (depuis la racine du projet)."""
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
APP_DIR = Path(__file__).resolve().parent
for p in (APP_DIR, APP_DIR.parent / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import streamlit as st

from components import ui

st.set_page_config(page_title="Waxtaan · NLP", page_icon="💬", layout="wide", initial_sidebar_state="auto")
ui.inject_css()

pages = [
    st.Page("views/home.py", title="Accueil", icon=":material/home:", default=True),
    st.Page("views/workspace.py", title="Espace de test", icon=":material/terminal:"),
    st.Page("views/laboratoire.py", title="Laboratoire", icon=":material/science:"),
    st.Page("views/science.py", title="Démarche scientifique", icon=":material/menu_book:"),
]
# Conserve les saisies quand on change de page ou d'expérience (clés « w_ »).
for key in list(st.session_state):
    if str(key).startswith("w_"):
        st.session_state[key] = st.session_state[key]
st.logo(str(APP_DIR / "styles" / "logo.svg"), size="large")
page = st.navigation(pages)
with st.sidebar:
    with st.expander("À propos", icon=":material/info:"):
        st.write("Démonstrateur NLP : sentiments en français, autocomplétion en anglais, français et wolof. Projet universitaire.")
    st.caption("Waxtaan · version 2.0")
page.run()
