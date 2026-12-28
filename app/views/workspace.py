"""Espace de test : une seule page, deux expériences."""
import runpy
from pathlib import Path

import streamlit as st

st.title("Espace de test")
st.session_state.setdefault("w_exp", "Analyse de sentiments")
exp = st.radio("Expérience", ["Analyse de sentiments", "Autocomplétion"], key="w_exp",
               horizontal=True, label_visibility="collapsed")
runpy.run_path(str(Path(__file__).with_name("sentiment.py" if exp.startswith("Analyse") else "autocompletion.py")))
