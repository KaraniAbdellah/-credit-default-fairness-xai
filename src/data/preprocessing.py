
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import joblib
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data" / "processed"
OUTPUT_DIR = DATA_DIR / "model_ready"
MODEL_DIR = ROOT_DIR / "models"

COLUMN_MAPPING = {
    "X1": "LIMIT_BAL",
    "X2": "SEX",
    "X3": "EDUCATION",
    "X4": "MARRIAGE",
    "X5": "AGE",
    "X6": "PAY_0",
    "X7": "PAY_2",
    "X8": "PAY_3",
    "X9": "PAY_4",
    "X10": "PAY_5",
    "X11": "PAY_6",
    "X12": "BILL_AMT1",
    "X13": "BILL_AMT2",
    "X14": "BILL_AMT3",
    "X15": "BILL_AMT4",
    "X16": "BILL_AMT5",
    "X17": "BILL_AMT6",
    "X18": "PAY_AMT1",
    "X19": "PAY_AMT2",
    "X20": "PAY_AMT3",
    "X21": "PAY_AMT4",
    "X22": "PAY_AMT5",
    "X23": "PAY_AMT6"
}

CATEGORICAL_COLUMNS = [
    "SEX",
    "EDUCATION",
    "MARRIAGE"
]

def load_splits():

    splits = {}

    for split in ["train", "val", "test"]:

        file_path = DATA_DIR / f"X_{split}.csv"

        if not file_path.exists():
            raise FileNotFoundError(
                f"File not found: {file_path}"
            )

        X = pd.read_csv(file_path)

        # Rename columns when technical names are used
        X = X.rename(
            columns={
                col: new_name
                for col, new_name in COLUMN_MAPPING.items()
                if col in X.columns and new_name not in X.columns
            }
        )

        splits[split] = X

    return splits

def build_preprocessor(X_train):

    # Identify numerical columns
    numerical_columns = [
        col for col in X_train.columns
        if col not in CATEGORICAL_COLUMNS
    ]

    # Numerical pipeline
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical pipeline
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine transformations
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_columns),
            ("cat", categorical_pipeline, CATEGORICAL_COLUMNS)
        ]
    )

    return preprocessor


def preprocess_splits():

    print("LOADING DATA")

    splits = load_splits()

    X_train = splits["train"]
    X_val = splits["val"]
    X_test = splits["test"]

    # Verify columns
    if not (
        X_train.columns.equals(X_val.columns)
        and X_train.columns.equals(X_test.columns)
    ):
        raise ValueError("Inconsistent feature columns.")

    # Verify categorical columns
    missing_columns = [
        col for col in CATEGORICAL_COLUMNS
        if col not in X_train.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing categorical columns: {missing_columns}"
        )

    print("Training features:", X_train.shape[1])
    print("Categorical columns:", CATEGORICAL_COLUMNS)

    # Build preprocessor
    preprocessor = build_preprocessor(X_train)

    # Fit ONLY on training data
    print("\nFITTING PREPROCESSOR")

    preprocessor.fit(X_train)

    processed_splits = {}

    for name, X in splits.items():

        transformed = preprocessor.transform(X)

        # Convert sparse matrix if necessary
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()

        feature_names = preprocessor.get_feature_names_out()

        processed_splits[name] = pd.DataFrame(
            transformed,
            columns=feature_names
        )

        print(
            f"X_{name}: {processed_splits[name].shape}"
        )

    # Save processed datasets
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, X in processed_splits.items():

        X.to_csv(
            OUTPUT_DIR / f"X_{name}_processed.csv",
            index=False
        )

    # Save fitted preprocessor
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        preprocessor,
        MODEL_DIR / "preprocessor.joblib"
    )

    print("\n========== PREPROCESSING COMPLETED ==========")
    print(f"Processed data saved in: {OUTPUT_DIR}")
    print(f"Preprocessor saved in: {MODEL_DIR}")

if __name__ == "__main__":
    preprocess_splits()
