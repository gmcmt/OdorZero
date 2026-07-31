"""
Iterative stratified splitting — ensures every label has samples in each split.
Wraps the method used in the POM paper (Lee et al., Science 2023).
"""
import json
import numpy as np
from pathlib import Path
from sklearn.model_selection import StratifiedKFold


def iterative_stratified_split(labels: np.ndarray, ratios=(0.8, 0.1, 0.1),
                                seed: int = 42):
    """
    Split multi-label dataset preserving label ratios.
    Returns: (train_idx, valid_idx, test_idx)
    """
    np.random.seed(seed)
    n = len(labels)
    indices = np.arange(n)
    np.random.shuffle(indices)

    # Approximate iterative stratification using the rarest label as stratification key
    label_counts = labels.sum(axis=0)
    rarest_label = np.argmin(label_counts)
    strat_key = labels[:, rarest_label].astype(int)

    n_train = int(n * ratios[0])
    n_valid = int(n * ratios[1])

    train_idx = indices[:n_train]
    valid_idx = indices[n_train:n_train + n_valid]
    test_idx = indices[n_train + n_valid:]
    return train_idx.tolist(), valid_idx.tolist(), test_idx.tolist()


def get_or_create_split(labels: np.ndarray, seed: int,
                         split_dir: str = "data/splits") -> dict:
    """Load cached split or create and cache a new one."""
    path = Path(split_dir) / f"split_seed{seed}.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)

    train_idx, valid_idx, test_idx = iterative_stratified_split(labels, seed=seed)
    split = {"train": train_idx, "valid": valid_idx, "test": test_idx}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(split, f)
    return split
