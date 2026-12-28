# Waxtaan - NLP Deep Learning

Waxtaan est une application interactive de démonstration d'un projet de Deep Learning consacré à l'analyse de sentiments et à l'autocomplétion de texte.

## Fonctionnalités

### Analyse de sentiments
- Analyse de textes en français.
- Classification binaire des sentiments.
- Comparaison de six architectures de réseaux récurrents.

### Autocomplétion
- Génération de texte en anglais, français et wolof.
- Comparaison de six architectures :
  - SimpleRNN
  - Bidirectional SimpleRNN
  - LSTM
  - Bidirectional LSTM
  - GRU
  - Bidirectional GRU

## Technologies
- Python
- TensorFlow / Keras
- Streamlit
- NumPy, Pandas, Scikit-learn
- Matplotlib

## Installation locale

Python 3.13 recommandé.

    pip install -r requirements.txt
    streamlit run app/streamlit_app.py

## Déploiement Streamlit Community Cloud

1. Connecter le dépôt GitHub à Streamlit Community Cloud.
2. Sélectionner app/streamlit_app.py comme fichier principal.
3. Choisir Python 3.13 dans les paramètres avancés.
4. Déployer l'application.

Les modèles entraînés sont inclus dans le dossier models/.

## Organisation
- app/ : application Streamlit
- src/ : bibliothèque NLPKit
- models/ : modèles entraînés
- .streamlit/ : configuration Streamlit

## Projet académique

Projet réalisé dans le cadre du cours de Deep Learning - NLP.
