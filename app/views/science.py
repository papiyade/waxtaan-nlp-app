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
from services import registry

st.title("Démarche scientifique")
t_obj, t_sent, t_auto, t_arch, t_meth, t_res, t_lim = st.tabs(
    ["Objectifs", "Sentiments", "Autocomplétion", "Architectures", "Méthodologie", "Résultats", "Limites"])

with t_obj:
    st.markdown("""
Deux problématiques de traitement du langage sont traitées avec le **Deep Learning** :

1. **Analyse de sentiments** de tweets en français (classification binaire : négatif / positif).
2. **Autocomplétion de texte** : prédire le mot suivant puis générer une continuation, en **anglais, français et wolof**.

Les **six architectures** imposées sont entraînées, optimisées et comparées sur chaque tâche : SimpleRNN, Bidirectional SimpleRNN, LSTM, Bidirectional LSTM, GRU, Bidirectional GRU.
Le meilleur modèle de chaque tâche est déployé dans cette application.
""")
with t_sent:
    st.markdown("""
**Pipeline.** Tweet brut → nettoyage par **expressions régulières** (URL, mentions, hashtags, entités HTML, émoticônes, allongements, élisions) → jetons → identifiants (vocabulaire appris sur le train) → padding masqué → réseau récurrent → probabilité de la classe positive.

Le nettoyage conserve volontairement ce qui porte la polarité : **accents, négations, émoticônes, « ! » et « ? »**. Trois stratégies (minimal, standard, avec marquage des négations) sont comparées sur la validation.

**Évaluation.** Accuracy, précision, rappel, **F1 macro**, AUC, matrice de confusion, intervalles de confiance et test de McNemar pour dire si un écart entre modèles est réel.
""")
with t_auto:
    st.markdown("""
**Principe.** Le modèle reçoit les *L* derniers mots saisis et prédit une **distribution de probabilité sur le mot suivant**. La génération répète l'opération mot après mot.

**Contrôle de la répétition.** Le choix du mot le plus probable à chaque pas (argmax) boucle vite. L'application combine une **pénalité de répétition**, le **blocage des n-grammes** déjà produits et, en mode créatif, un **échantillonnage** (température, top-p).

**Wolof.** Normalisation Unicode NFC, caractères spécifiques (ë, ñ, ŋ, à, é, ó) préservés, variantes d'écriture **mesurées mais jamais fusionnées automatiquement**. Les méthodes de prétraitement anglaises ne sont pas appliquées aveuglément.

**Évaluation.** Perte, **perplexité**, **top-k accuracy**, comparées à un modèle n-grammes ; répétitions et diversité des générations.
""")
with t_arch:
    st.markdown("""
| Architecture | Idée clé |
|---|---|
| SimpleRNN | un seul état caché, mis à jour à chaque mot |
| LSTM | cellule mémoire + 3 portes (entrée, oubli, sortie) |
| GRU | 2 portes, plus légère que le LSTM |
| Bidirectional (×3) | deux couches de sens opposés, sorties concaténées |

Détails et performances : page **Laboratoire**.
""")
with t_meth:
    st.markdown("""
* **Aucune fuite de données** : déduplication avant découpage ; autocomplétion découpée par *document*, jamais par n-gramme ; vocabulaire construit sur le train seul.
* **Sélection sur la validation**, jamais sur le test (évalué une fois, à la fin).
* **Recherche d'hyperparamètres** aléatoire à graine fixe, par architecture, sur un sous-échantillon, journalisée essai par essai.
* **Pertes adaptées** : entropie croisée binaire (sentiment) et catégorielle *sparse* (langage).
* **Reproductibilité** : graine fixe, versions des bibliothèques enregistrées avec chaque modèle.
* **Honnêteté statistique** : un modèle n'est déclaré meilleur que si l'écart est démontré.
""")
with t_res:
    any_model = False
    for task, label in registry.TASK_LABELS.items():
        models = registry.discover(task)
        if not models:
            continue
        any_model = True
        best = next((m for m in models if m.is_best), models[0])
        hl = best.headline()
        st.markdown(f"**{label}** — modèle sélectionné : {best.label}" + (" · " + " · ".join(f"{k} {v:.3f}" for k, v in hl.items()) if hl else ""))
        if any(m.quick for m in models):
            ui.note("Modèle issu d'une exécution de contrôle : sans valeur scientifique.")
    if not any_model:
        ui.empty_state("Pas encore de résultats", "Les résultats apparaissent ici dès que les modèles entraînés sont installés ; aucun chiffre n'est affiché sans fichier de métriques.")
    else:
        st.caption("Tableaux et graphiques détaillés : page « Laboratoire des modèles ».")
with t_lim:
    st.markdown("""
* **Tweets** : les labels de sentiment ont une provenance non documentée et semblent bruités (probable traduction automatique) ; cela plafonne la performance. Le modèle est **binaire** : il ne sait pas dire « neutre ».
* **Vocabulaire fermé** : les mots absents du corpus d'entraînement sont traités comme inconnus.
* **Corpus d'autocomplétion limités** : l'anglais est minuscule ; le français et le wolof proviennent d'un corpus de **traduction**, pas de textes spontanés.
* **Wolof** : orthographe non uniforme et ressources restreintes ; les métriques automatiques ne disent pas si les phrases sont du wolof correct. Une **relecture par un locuteur** est indispensable.
* **Perplexité et top-k** ne mesurent ni la grammaticalité ni le sens ; un mot différent de la référence peut être parfaitement acceptable.
* Un seul tirage aléatoire (graine 42) et un budget d'optimisation limité : les écarts non démontrés ne sont pas des victoires.
""")
