import os, sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
_APP = Path(__file__).resolve().parents[1]          # rend components/, services/ et nlpkit importables
for _p in (_APP, _APP.parent / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import streamlit as st

from components import ui
from services import loaders, registry

models = registry.discover("sentiment")
if not models:
    ui.empty_state("Aucun modèle de sentiment disponible",
                   "Aucune prédiction n'est simulée : un modèle entraîné doit d'abord être installé.",
                   ["Exécuter <code>notebooks/01_sentiment_analysis_fr.ipynb</code> sur Google Colab (GPU).",
                    "Copier le dossier <code>models/sentiment</code> obtenu dans le projet puis relancer l'application."])
    st.stop()

EXAMPLES = {"Enthousiaste": "Je suis ravi de cette journée, tout s'est super bien passé !",
            "Déçu": "Service vraiment décevant, je ne recommande pas du tout.",
            "Négation": "Je n'ai pas aimé ce film, je ne suis pas content.",
            "Neutre": "Il pleut ce matin sur la ville."}
EXAMPLES = {"Enthousiaste": "Je suis ravi de cette journée, tout s'est super bien passé !",
            "Déçu": "Service vraiment décevant, je ne recommande pas du tout.",
            "Négation": "Je n'ai pas aimé ce film, je ne suis pas content.",
            "Neutre": "Il pleut ce matin sur la ville."}
st.session_state.setdefault("w_sent_text", "")
by_label = {m.label: m for m in models}
if st.session_state.get("w_sent_model") not in by_label:
    st.session_state["w_sent_model"] = next(iter(by_label))
text = st.text_area("Texte à analyser (français)", key="w_sent_text", height=150, max_chars=1000,
                    placeholder="Saisissez un tweet ou une phrase en français…")
main_label = st.selectbox("Architecture", list(by_label), key="w_sent_model",
                          help="La première de la liste est celle retenue sur la validation, si elle est désignée.")
with st.expander("Paramètres avancés"):
    others = [l for l in by_label if l != main_label]
    st.session_state["w_sent_extra"] = [l for l in st.session_state.get("w_sent_extra", []) if l in others]
    extra = st.multiselect("Comparer avec", others, key="w_sent_extra")
go = st.button("Analyser le texte", type="primary", width="stretch")
st.caption("Classification binaire : un texte neutre est aussi classé positif ou négatif.")
def use_example(value):
    st.session_state["w_sent_text"] = value
with st.expander("Essayer un exemple"):
    for name, txt in EXAMPLES.items():
        st.button(f"{name} : {txt}", key=f"ex_{name}", on_click=use_example, args=(txt,), width="stretch")

if go:
    chosen = [by_label[main_label]] + [by_label[l] for l in extra]
    results = []
    with st.spinner("Le modèle analyse le texte…"):
      for m in chosen:
        predictor, err = loaders.load_sentiment(str(m.path), m.mtime)
        if err:
            st.error(f"{m.label} : {err}")
            continue
        results.append((m, predictor.predict(text)))
    st.session_state["sent_out"] = (text, [l.label for l in chosen], results)

if st.session_state.get("sent_out"):
    source, names, results = st.session_state["sent_out"]
    if source != text or names[0] != main_label:
        st.caption("Le résultat ci-dessous correspond à la saisie précédente. Relancez l’analyse pour l’actualiser.")
    if results:
        m0, r0 = results[0]
        if not r0["ok"]:
            st.warning(r0["error"])
        else:
            ui.quick_warning(m0.quick)
            ui.sentiment_result(r0["label_name"], r0["proba_positive"], m0.label, r0["n_tokens"], r0["n_unknown"])
            for w in r0["warnings"]:
                st.warning(w)
            with st.expander("Voir le texte tel que le modèle le lit"):
                st.code(r0["clean_text"], language=None)
            if len(results) > 1:
                st.markdown("### Comparaison des modèles")
                rows = [{"Modèle": m.label, "Prédiction": r["label_name"], "P(positif)": round(r["proba_positive"], 3)} for m, r in results if r["ok"]]
                st.dataframe(rows, width="stretch", hide_index=True)
                labels = {r["label_name"] for _, r in results if r["ok"]}
                st.caption("Les modèles s'accordent." if len(labels) == 1 else "Les modèles ne s'accordent pas : le texte est ambigu pour au moins un d'entre eux.")
            hl = m0.headline()
            if hl:
                st.caption("Performances de ce modèle sur le jeu de test : " + " · ".join(f"{k} {v:.3f}" for k, v in hl.items()))
