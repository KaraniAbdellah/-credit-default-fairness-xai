
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data" / "processed" / "model_ready"
MODEL_DIR = ROOT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "random_forest.joblib"

print("=" * 55)
print("CHARGEMENT DES DONNÉES")
print("=" * 55)

X_train = pd.read_csv(DATA_DIR / "X_train_processed.csv")
y_train = pd.read_csv(DATA_DIR / "y_train.csv")["Y"]

X_val = pd.read_csv(DATA_DIR / "X_val_processed.csv")
y_val = pd.read_csv(DATA_DIR / "y_val.csv")["Y"]

print("Données chargées avec succès.")

print("\nDimensions :")
print("X_train :", X_train.shape)
print("y_train :", y_train.shape)
print("X_val   :", X_val.shape)
print("y_val   :", y_val.shape)

print("\n" + "=" * 55)
print("VÉRIFICATION DES DONNÉES")
print("=" * 55)

if not X_train.columns.equals(X_val.columns):
    raise ValueError(
        "Erreur : les colonnes de Train et Validation sont différentes."
    )

if len(X_train) != len(y_train):
    raise ValueError("Erreur : dimensions incompatibles pour Train.")

if len(X_val) != len(y_val):
    raise ValueError("Erreur : dimensions incompatibles pour Validation.")

if X_train.isnull().sum().sum() > 0:
    raise ValueError("Train contient des valeurs manquantes.")

if X_val.isnull().sum().sum() > 0:
    raise ValueError("Validation contient des valeurs manquantes.")

print("Toutes les vérifications sont réussies.")

print("\n" + "=" * 55)
print("CRÉATION DU MODÈLE")
print("=" * 55)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

print("Modèle :", model)

print("\n" + "=" * 55)
print("ENTRAÎNEMENT")
print("=" * 55)

model.fit(X_train, y_train)

print("Entraînement terminé avec succès.")

print("\n" + "=" * 55)
print("PRÉDICTIONS SUR VALIDATION")
print("=" * 55)

y_val_pred = model.predict(X_val)

y_val_proba = model.predict_proba(X_val)[:, 1]

print("Prédictions terminées.")

print("\n" + "=" * 55)
print("RÉSULTATS SUR VALIDATION")
print("=" * 55)

accuracy = accuracy_score(y_val, y_val_pred)

precision = precision_score(
    y_val, y_val_pred, pos_label=1, zero_division=0
)

recall = recall_score(
    y_val, y_val_pred, pos_label=1, zero_division=0
)

f1 = f1_score(
    y_val, y_val_pred, pos_label=1, zero_division=0
)

roc_auc = roc_auc_score(y_val, y_val_proba)

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")

print("\n" + "=" * 55)
print("MATRICE DE CONFUSION")
print("=" * 55)

cm = confusion_matrix(y_val, y_val_pred, labels=[0, 1])

print(cm)

print("\nOrdre des classes : [0, 1]")
print("Lignes    : vraies valeurs")
print("Colonnes  : prédictions")

print("\n" + "=" * 55)
print("RAPPORT DE CLASSIFICATION")
print("=" * 55)

print(
    classification_report(
        y_val,
        y_val_pred,
        labels=[0, 1],
        target_names=["Pas de défaut", "Défaut"],
        zero_division=0
    )
)

joblib.dump(model, MODEL_PATH)

print("\nModèle sauvegardé ici :")
print(MODEL_PATH)

predictions = pd.DataFrame({
    "Y_true": y_val,
    "Y_pred": y_val_pred,
    "Y_probability": y_val_proba
})

predictions.to_csv(
    DATA_DIR / "random_forest_validation_predictions.csv",
    index=False
)

print("\nPrédictions de validation sauvegardées.")

print("\n" + "=" * 55)
print("FIN DU SCRIPT")
print("=" * 55)
