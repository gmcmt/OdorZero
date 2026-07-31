"""
Script 02: Run Traditional Baselines
======================================
Runs 3 baseline experiments with 5 random seeds each:
  1. morgan_rf:   Morgan FP (2048d) + Random Forest
  2. morgan_xgb:  Morgan FP (2048d) + XGBoost
  3. rdkit_xgb:   RDKit descriptors (~200d) + XGBoost

REQUIRES: 01_prepare_data.py
OUTPUT:   results/baselines/{exp_name}.json
"""

import sys, json
import numpy as np
from pathlib import Path

sys.path.insert(0, ".")

from src.data.dataset import OdorDataset
from src.data.splitter import get_or_create_split
from src.models.traditional.sklearn_models import TraditionalBaseline
from src.evaluation.metrics import compute_metrics
from src.utils.seed import set_seed

SEEDS = [42, 123, 456, 789, 1024]

EXPERIMENTS = {
    "morgan_rf":       {"features": "morgan", "classifier": "rf",  "scale": False},
    "morgan_xgb":      {"features": "morgan", "classifier": "xgb", "scale": False},
    "rdkit_xgb":       {"features": "rdkit",  "classifier": "xgb", "scale": True},
}


def run_one(ds, features, cfg, seed):
    """Run a single experiment (one method + one seed)."""
    set_seed(seed)
    split = get_or_create_split(ds.labels, seed)

    X_train, y_train = features[split["train"]], ds.labels[split["train"]]
    X_test, y_test = features[split["test"]], ds.labels[split["test"]]

    model = TraditionalBaseline(cfg["classifier"], scale_features=cfg["scale"])
    model.fit(X_train, y_train)
    y_pred = model.predict_proba(X_test)

    return compute_metrics(y_test, y_pred)


def main():
    ds = OdorDataset()
    morgan = ds.get_morgan_fps()
    rdkit_d = ds.get_rdkit_descs()
    feature_map = {"morgan": morgan, "rdkit": rdkit_d}

    out_dir = Path("results/baselines")
    out_dir.mkdir(parents=True, exist_ok=True)

    for exp_name, cfg in EXPERIMENTS.items():
        print(f"\n{'='*60}\n{exp_name}\n{'='*60}")

        results = []
        for seed in SEEDS:
            m = run_one(ds, feature_map[cfg["features"]], cfg, seed)
            results.append(m)
            print(f"  seed={seed}  macro-AUROC={m['macro_auroc']:.4f}")

        aurocs = [r["macro_auroc"] for r in results]
        print(f"  MEAN: {np.mean(aurocs):.4f} +/- {np.std(aurocs):.4f}")

        with open(out_dir / f"{exp_name}.json", "w") as f:
            json.dump({"config": cfg, "results": results}, f, indent=2)

    print("\nAll baselines complete.")


if __name__ == "__main__":
    main()
