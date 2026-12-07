
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def split_dataset(X, y, test_size=0.15, val_size=0.15, random_state=42):
    """
    Split the dataset into training, validation and test sets.

    Distribution:
        - 70% Training
        - 15% Validation
        - 15% Test

    Stratification preserves the target class distribution.
    """

    # Validate input
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")

    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise ValueError("y must contain exactly one target column.")
        y = y.iloc[:, 0]

    if not X.index.equals(y.index):
        raise ValueError("X and y must have matching indexes.")

    if test_size <= 0 or val_size <= 0:
        raise ValueError("Validation and test sizes must be positive.")

    if test_size + val_size >= 1:
        raise ValueError("Validation and test sizes must sum to less than 1.")

    # First split: training + validation / test
    X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

    # Second split: training / validation
    relative_val_size = val_size / (1 - test_size)

    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=relative_val_size, random_state=random_state, stratify=y_train_val)

    splits = {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test
    }

    # Display split information
    print("DATA SPLIT SUMMARY")

    for name, data in splits.items():
        print(f"{name}: {data.shape}")

    print("\nTARGET DISTRIBUTION")

    for name, target in [
        ("Train", y_train),
        ("Validation", y_val),
        ("Test", y_test)
    ]:
        print(f"\n{name}:")
        print(
            (target.value_counts(normalize=True) * 100)
            .sort_index()
            .round(2)
        )

    return splits


def save_splits(splits, output_dir=None):
    """
    Save the six dataset splits as CSV files.
    """

    if output_dir is None:
        output_path = Path(__file__).resolve().parents[2] / "data" / "processed"
    else:
        output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    for name, data in splits.items():

        if isinstance(data, pd.Series):
            data = data.to_frame()

        data.to_csv(
            output_path / f"{name}.csv",
            index=False
        )

    print(f"\nDataset splits saved in: {output_path}")
