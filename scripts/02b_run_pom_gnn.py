"""
Script 02b: Run POM-GNN Baseline (PyG version, no DGL dependency)
"""
import sys, json, pickle
import numpy as np
from pathlib import Path

sys.path.insert(0, ".")

import torch
from torch_geometric.loader import DataLoader

from src.data.dataset import OdorDataset
from src.data.splitter import get_or_create_split
from src.models.gnn.pom_gnn_pyg import POMPNN, featurize_dataset, evaluate, train_one_epoch
from src.evaluation.metrics import compute_metrics
from src.utils.seed import set_seed

SEEDS = [42, 123, 456, 789, 1024]
EPOCHS = 80
BATCH_SIZE = 128
LEARNING_RATE = 0.0001
PATIENCE = 15
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def get_pyg_data(ds, cache_path="data/processed/pyg_data.pkl"):
    if Path(cache_path).exists():
        print("  Loading cached PyG data...")
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    print(f"  Featurizing {ds.n_molecules} molecules to PyG graphs...")
    data_list = featurize_dataset(ds.smiles, ds.labels)
    print(f"  Successfully featurized: {len(data_list)} molecules")
    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(data_list, f)
    return data_list


def run_one_seed(data_list, ds, seed):
    set_seed(seed)
    split = get_or_create_split(ds.labels, seed)

    n_data = len(data_list)
    train_idx = [i for i in split["train"] if i < n_data]
    valid_idx = [i for i in split["valid"] if i < n_data]
    test_idx = [i for i in split["test"] if i < n_data]

    train_loader = DataLoader([data_list[i] for i in train_idx],
                              batch_size=BATCH_SIZE, shuffle=True)
    valid_loader = DataLoader([data_list[i] for i in valid_idx],
                              batch_size=BATCH_SIZE)
    test_loader = DataLoader([data_list[i] for i in test_idx],
                             batch_size=BATCH_SIZE)

    print(f"  Train: {len(train_idx)}, Valid: {len(valid_idx)}, Test: {len(test_idx)}")
    print(f"  Device: {DEVICE}")

    model = POMPNN(
        node_out_feats=320,
        edge_hidden_feats=320,
        num_step_message_passing=4,
        num_step_set2set=2,
        n_tasks=ds.n_labels,
        dropout=0.1,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model parameters: {n_params:,}")

    best_auroc = 0
    patience_counter = 0
    best_state = None

    for epoch in range(EPOCHS):
        loss = train_one_epoch(model, train_loader, optimizer, DEVICE)

        if (epoch + 1) % 5 == 0:
            val_pred, val_true = evaluate(model, valid_loader, DEVICE)
            try:
                val_m = compute_metrics(val_true, val_pred)
                val_auroc = val_m["macro_auroc"]

                if val_auroc > best_auroc:
                    best_auroc = val_auroc
                    patience_counter = 0
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                else:
                    patience_counter += 1

                if (epoch + 1) % 10 == 0:
                    print(f"    Epoch {epoch+1}: loss={loss:.4f}  val_AUROC={val_auroc:.4f}  best={best_auroc:.4f}")

                if patience_counter >= PATIENCE // 5:
                    print(f"    Early stopping at epoch {epoch+1}")
                    break
            except Exception as e:
                if (epoch + 1) % 10 == 0:
                    print(f"    Epoch {epoch+1}: loss={loss:.4f}  val error: {e}")

    if best_state is not None:
        model.load_state_dict(best_state)
    test_pred, test_true = evaluate(model, test_loader, DEVICE)
    return compute_metrics(test_true, test_pred)


def main():
    print("=" * 60)
    print("POM-GNN Baseline (PyG, no DGL)")
    print("=" * 60)

    ds = OdorDataset()
    data_list = get_pyg_data(ds)

    out_dir = Path("results/baselines")
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for seed in SEEDS:
        print(f"\n--- Seed {seed} ---")
        try:
            m = run_one_seed(data_list, ds, seed)
            results.append(m)
            print(f"  macro-AUROC = {m['macro_auroc']:.4f}")
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()

    if results:
        aurocs = [r["macro_auroc"] for r in results]
        print(f"\n{'='*60}")
        print(f"POM-GNN (PyG) MEAN: {np.mean(aurocs):.4f} +/- {np.std(aurocs):.4f}")
        print(f"{'='*60}")

        with open(out_dir / "pom_gnn.json", "w") as f:
            json.dump({"results": results}, f, indent=2)
        print("Saved to results/baselines/pom_gnn.json")
    else:
        print("No results. Check errors above.")


if __name__ == "__main__":
    main()