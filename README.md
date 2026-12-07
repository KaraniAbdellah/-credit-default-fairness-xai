# Prédiction du défaut de paiement

Ce projet utilise les données **Default of Credit Card Clients** de l’UCI pour prédire si un client risque de faire défaut sur le paiement de sa carte de crédit. Il compare deux modèles : la régression logistique et le Random Forest.

## Contenu du projet

- `notebooks/01_exploration.ipynb` : exploration du jeu de données.
- `notebooks/02_preprocessing.ipynb` : préparation des données (encodage et normalisation).
- `notebooks/03_evaluation.ipynb` : évaluation des modèles sur les données de test.
- `notebooks/04_visualisation_modeles.ipynb` : visualisation des coefficients et importances des variables.
- `src/load_split.py` : téléchargement des données et création des jeux d’entraînement, de validation et de test.
- `src/data/` : fonctions de chargement, de séparation et de prétraitement.
- `src/models/` : entraînement des modèles.
- `data/` : données utilisées et fichiers préparés.
- `models/` : modèles entraînés.

## Installation

Depuis la racine du projet, créez un environnement virtuel et installez les bibliothèques nécessaires :

```bash
python -m venv .venv
source .venv/bin/activate
pip install pandas numpy scikit-learn matplotlib joblib ucimlrepo jupyter
```

Sous Windows, activez l’environnement avec `.venv\Scripts\activate`.

## Exécution

1. Créez les jeux de données :

   ```bash
   python src/load_split.py
   ```

   Les fichiers sont enregistrés dans `data/processed/`. La séparation est stratifiée : 70 % pour l’entraînement, 15 % pour la validation et 15 % pour le test.

2. Exécutez `notebooks/02_preprocessing.ipynb` pour encoder les variables catégorielles, normaliser les variables numériques et enregistrer les données préparées dans `data/processed/model_ready/`.

3. Entraînez les deux modèles :

   ```bash
   python src/models/logistic_regression.py
   python src/models/random_forest.py
   ```

   Les modèles sont enregistrés dans `models/`.

4. Exécutez `notebooks/03_evaluation.ipynb` pour comparer les résultats sur le jeu de test. Utilisez `notebooks/04_visualisation_modeles.ipynb` pour afficher les principales variables des modèles.

Le notebook `01_exploration.ipynb` peut être exécuté à tout moment pour explorer les données.
