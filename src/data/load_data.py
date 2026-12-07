
from ucimlrepo import fetch_ucirepo


def load_credit_card_default():
    """
    Load the Default of Credit Card Clients dataset from UCI.

    Returns:
        X: Features DataFrame
        y: Target DataFrame
    """

    try:
        dataset = fetch_ucirepo(id=350)

        X = dataset.data.features.copy()
        y = dataset.data.targets.copy()

        # Display metadata
        print("DATASET METADATA")
        print(dataset.metadata)

        # Display variable information
        print("\nDATASET VARIABLES")
        print(dataset.variables)

        # Display dataset dimensions
        print("\nDATASET DIMENSIONS")
        print(f"Features shape: {X.shape}")
        print(f"Target shape: {y.shape}")

        print("\nDataset successfully loaded!")

        return X, y

    except Exception as e:
        raise RuntimeError(
            f"Failed to load the UCI dataset: {e}"
        ) from e


if __name__ == "__main__":
    X, y = load_credit_card_default()
