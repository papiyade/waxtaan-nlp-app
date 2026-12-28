import os, sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
_APP = Path(__file__).resolve().parents[1]          # rend components/, services/ et nlpkit importables
for _p in (_APP, _APP.parent / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import streamlit as st

from services import registry

st.markdown('<div class="wx-welcome"><h1>Que voulez-vous tester ?</h1>'
            '<p>Waxtaan explore le langage en français, anglais et wolof.</p></div>', unsafe_allow_html=True)
for col, (name, icon, hint) in zip(st.columns(2), [
        ("Analyse de sentiments", ":material/mood:", "Positif ou négatif, pour un texte en français"),
        ("Autocomplétion", ":material/edit_note:", "Continuer une phrase dans trois langues")]):
    if col.button(name, icon=icon, type="primary", width="stretch"):
        st.session_state["w_exp"] = name
        st.switch_page("views/workspace.py")
    col.caption(hint)
for col, (path, label) in zip(st.columns(2), [("views/laboratoire.py", "Comparer les modèles"),
                                             ("views/science.py", "Lire la démarche scientifique")]):
    try:
        col.page_link(path, label=label)
    except Exception:  # page lancée seule
        pass
found = registry.summary()
total = sum(map(len, found.values()))
ready = sum(bool(v) for v in found.values())
text = f"{total} modèles détectés, {ready} tâches sur 4 disponibles" if total else "Aucun modèle détecté dans le dossier models/"
st.markdown(f'<p class="wx-status">{text}</p>', unsafe_allow_html=True)
