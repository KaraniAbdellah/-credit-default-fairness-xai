from data.load_data import load_credit_card_default
from data.split_data import split_dataset, save_splits

# Load dataset
X, y = load_credit_card_default()

# Split dataset
splits = split_dataset(X, y)

# Save splits
save_splits(splits)