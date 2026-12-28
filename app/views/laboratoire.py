import os, sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
_APP = Path(__file__).resolve().parents[1]          # rend components/, services/ et nlpkit importables
for _p in (_APP, _APP.parent / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import pandas as pd
import streamlit as st

from components import ui
from services import registry

st.title("Laboratoire")
perf, archi, files = st.tabs(["Performances", "Architectures", "Artefacts"])

ARCH_INFO = {
    "simplernn": ("SimpleRNN", ["Récurrent"], "Un état caché mis à jour mot après mot par une seule transformation non linéaire.",
                  "Rapide et léger, mais les gradients disparaissent ou explosent sur les longues séquences : il oublie vite.",
                  "Référence de base pour mesurer l'apport des portes."),
    "bi_simplernn": ("Bidirectional SimpleRNN", ["Récurrent", "Bidirectionnel"], "Deux SimpleRNN : l'un lit de gauche à droite, l'autre de droite à gauche ; sorties concaténées.",
                     "Voit le contexte dans les deux sens, au prix de deux fois plus de paramètres.",
                     "Sentiment : tweet complet disponible. Autocomplétion : lit uniquement la fenêtre de contexte passée."),
    "lstm": ("LSTM", ["Portes", "Mémoire"], "Une cellule mémoire protégée par des portes d'entrée, d'oubli et de sortie.",
             "Conserve l'information sur de longues distances ; plus de paramètres et plus lent qu'un GRU.",
             "Capte les dépendances à moyenne distance (négations, accords)."),
    "bi_lstm": ("Bidirectional LSTM", ["Portes", "Bidirectionnel"], "Deux LSTM de sens opposés dont les sorties sont concaténées.",
                "Le plus riche en paramètres de la famille.", "Souvent un bon candidat en classification de texte."),
    "gru": ("GRU", ["Portes"], "Deux portes (mise à jour, réinitialisation) et pas de cellule mémoire séparée.",
            "Proche du LSTM avec moins de paramètres ; entraînement plus rapide.", "Bon compromis précision / coût."),
    "bi_gru": ("Bidirectional GRU", ["Portes", "Bidirectionnel"], "Deux GRU de sens opposés dont les sorties sont concaténées.",
               "Compromis entre bidirectionnalité et légèreté.", "Alternative plus légère au BiLSTM."),
}
with archi:
    for name, tags, principle, special, use in ARCH_INFO.values():
        with st.expander(f"{name} ({', '.join(tags).lower()})"):
            st.markdown(f"**Principe.** {principle}\n\n**Particularité.** {special}\n\n**Dans le projet.** {use}")
    ui.note("Bidirectionnel en autocomplétion : la couche lit la fenêtre déjà saisie dans les deux sens, jamais de mot futur.")
with files:
    for task, label in registry.TASK_LABELS.items():
        st.subheader(label)
        found = registry.discover(task)
        if not found:
            st.caption("Aucun artefact complet détecté.")
        for m in found:
            with st.expander(m.label):
                st.write("Fichiers : " + ", ".join(sorted(p.name for p in m.path.iterdir())))
                st.json(m.config, expanded=False)

st.caption("Valeurs lues dans les fichiers metrics.json produits par les notebooks (jeu de test, jamais utilisé pour choisir les modèles).")

def table(task):
    rows = []
    for m in registry.discover(task):
        hl = m.headline()
        tr = m.metrics.get("training", {})
        rows.append({"Modèle": ("★ " if m.is_best else "") + m.label, **{k: round(v, 4) for k, v in hl.items()},
                     "Paramètres": tr.get("n_params"), "Epochs": tr.get("epochs_run"), "Durée (s)": tr.get("train_seconds"),
                     "Contrôle": "oui" if m.quick else ""})
    return pd.DataFrame(rows)

with perf:
    for task in registry.TASK_DIRS:
        st.markdown(f"### {registry.TASK_LABELS[task]}")
        df = table(task)
        if df.empty:
            ui.empty_state("Pas de résultats disponibles", "Aucun modèle entraîné n'est installé pour cette tâche : aucun chiffre n'est affiché.")
            continue
        if len(df) and "Contrôle" in df and (df["Contrôle"] == "oui").any():
            ui.note("Résultats d'une exécution de contrôle : sans valeur scientifique.")
        st.dataframe(df, width="stretch", hide_index=True)
        metric = "F1 macro" if task == "sentiment" else "Perplexité"
        if metric in df:
            st.caption(f"{metric} sur le test " + ("(plus haut = mieux)" if task == "sentiment" else "(plus bas = mieux ; comparable seulement entre modèles de même vocabulaire)"))
            st.bar_chart(df.set_index("Modèle")[metric], color="#6A58E0")
