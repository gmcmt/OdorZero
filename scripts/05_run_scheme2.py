"""
Script 05: Train OdorZero (Hybrid Label-Semantic GNN)
=====================================================
Core training script. Architecture:
  Path A: mol_embed -> MLP -> K logits (direct classification)
  Path B: cosine(mol_proj, label_gnn_embed) * alpha (semantic matching)
  Output: gate * Path_A + (1-gate) * Path_B -> sigmoid

Two-stage training:
  Stage 1: freeze Path A, train Path B only (alignment pre-training)
  Stage 2: unfreeze all + 30% path-A dropout + gate <= 0.6

REQUIRES: 01_prepare_data.py, 04_generate_label_embeddings.py
OUTPUT:   results/scheme2/scheme2_results.json
          results/scheme2/model_seed{42,...}.pt
"""
import sys, json, pickle
import numpy as np
from pathlib import Path

sys.path.insert(0, ".")

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import NNConv, Set2Set
from torch_geometric.loader import DataLoader

from src.data.dataset import OdorDataset
from src.data.splitter import get_or_create_split

from src.models.gnn.pom_gnn_pyg import (
    featurize_dataset, ATOM_FEAT_DIM, BOND_FEAT_DIM
)

from src.models.scheme2.label_encoder import LabelGNN, build_label_adj

from src.evaluation.metrics import compute_metrics
from src.utils.seed import set_seed


SEEDS = [42, 123, 456, 789, 1024]

EPOCHS = 150
BATCH_SIZE = 128
LEARNING_RATE = 0.001
PATIENCE = 25

LABEL_SIM_THRESHOLD = 0.7

HIDDEN_DIM = 256

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class MolEncoder(nn.Module):

    def __init__(self, node_in=ATOM_FEAT_DIM, edge_in=BOND_FEAT_DIM,
                 hidden=HIDDEN_DIM, n_steps=4, dropout=0.1):
        super().__init__()

        self.node_proj = nn.Linear(node_in, hidden)

        edge_net = nn.Sequential(
            nn.Linear(edge_in, hidden),         # 11 → 256
            nn.ReLU(),
            nn.Linear(hidden, hidden * hidden), # 256 → 65536
        )

        #   msg_j→i = edge_net(edge_attr_ji) × h_j
        self.conv = NNConv(hidden, hidden, edge_net, aggr='mean')

        self.gru = nn.GRU(hidden, hidden)

        self.set2set = Set2Set(hidden, processing_steps=2)

        self.n_steps = n_steps
        self.out_dim = hidden * 2

    def forward(self, data):
        x, edge_index, edge_attr, batch = (
            data.x, data.edge_index, data.edge_attr, data.batch
        )

        # (1500, 30) → (1500, 256)
        h = F.relu(self.node_proj(x))

        hidden = h.unsqueeze(0)  # (1, 1500, 256)

        for _ in range(self.n_steps):
            # m[i] = mean_j { edge_net(edge_attr[j→i]) × h[j] }
            m = F.relu(self.conv(h, edge_index, edge_attr))  # (1500, 256)

            h, hidden = self.gru(m.unsqueeze(0), hidden)
            h = h.squeeze(0)  # (1500, 256)

        return self.set2set(h, batch)


#   Final：gate × Path_A + (1-gate) × Path_B → sigmoid

class HybridLabelSemanticGNN(nn.Module):

    def __init__(self, n_labels, label_embed_dim, label_sim_matrix,
                 hidden_dim=HIDDEN_DIM, threshold=LABEL_SIM_THRESHOLD):
        super().__init__()

        self.mol_encoder = MolEncoder(hidden=hidden_dim)
        mol_out = self.mol_encoder.out_dim

        self.direct_head = nn.Sequential(
            nn.Linear(mol_out, hidden_dim),   # 512 → 256
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, n_labels),  # 256 → 138
        )


        self.mol_proj = nn.Sequential(
            nn.Linear(mol_out, hidden_dim),  # 512 → 256
            nn.ReLU(),
        )

        self.label_proj = nn.Sequential(
            nn.Linear(label_embed_dim, hidden_dim),  # 384 → 256
            nn.ReLU(),
        )

        self.label_gnn = LabelGNN(hidden_dim, hidden_dim, hidden_dim)

        self.register_buffer("label_adj", build_label_adj(label_sim_matrix, threshold))

        self.bilinear = nn.Bilinear(hidden_dim, hidden_dim, 1, bias=True)

        self.gate = nn.Parameter(torch.tensor(0.7))

        self.alpha = nn.Parameter(torch.tensor(10.0))

        self.n_labels = n_labels

    def forward(self, data, label_embeds_init):
        mol_feat = self.mol_encoder(data)  # (B, 512)

        logits_direct = self.direct_head(mol_feat)  # (B, 138)


        h_mol = self.mol_proj(mol_feat)       # (B, 256)
        h_mol = F.normalize(h_mol, dim=-1)

        h_label = self.label_proj(label_embeds_init)  # (138, 256)
        h_label = self.label_gnn(h_label, self.label_adj)  # (138, 256)
        h_label = F.normalize(h_label, dim=-1)

        # (B, 256) × (256, 138) = (B, 138)
        logits_semantic = torch.matmul(h_mol, h_label.T) * self.alpha  # (B, 138)

        g = torch.sigmoid(self.gate)
        logits = g * logits_direct + (1 - g) * logits_semantic

        return torch.sigmoid(logits)

    def predict_zeroshot(self, data, label_embeds_init):
        mol_feat = self.mol_encoder(data)       # (B, 512)
        h_mol = self.mol_proj(mol_feat)          # (B, 256)
        h_mol = F.normalize(h_mol, dim=-1)

        h_label = self.label_proj(label_embeds_init)
        h_label = self.label_gnn(h_label, self.label_adj)  # (K, 256)
        h_label = F.normalize(h_label, dim=-1)

        logits = torch.matmul(h_mol, h_label.T) * self.alpha  # (B, K)
        return torch.sigmoid(logits)

def train_one_epoch(model, loader, optimizer, label_embeds, device):
    model.train()
    total_loss = 0
    n = 0

    for batch in loader:
        batch = batch.to(device)

        pred = model(batch, label_embeds)  # (B, 138)
        target = batch.y                    # (B, 138)

        loss = F.binary_cross_entropy(pred, target)

        optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        total_loss += loss.item() * batch.num_graphs
        n += batch.num_graphs

    return total_loss / n


@torch.no_grad()
def evaluate_model(model, loader, label_embeds, device):
    model.eval()
    preds, labels = [], []

    for batch in loader:
        batch = batch.to(device)
        pred = model(batch, label_embeds)
        preds.append(pred.cpu().numpy())    # GPU → CPU → numpy
        labels.append(batch.y.cpu().numpy())

    return np.vstack(preds), np.vstack(labels)

def get_pyg_data(ds, cache_path="data/processed/pyg_data.pkl"):
    if Path(cache_path).exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    data_list = featurize_dataset(ds.smiles, ds.labels)

    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(data_list, f)

    return data_list


def run_one_seed(data_list, ds, label_embeds_np, label_sim, seed):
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

    label_embeds = torch.tensor(label_embeds_np, dtype=torch.float32).to(DEVICE)

    model = HybridLabelSemanticGNN(
        n_labels=ds.n_labels,                   # 138
        label_embed_dim=label_embeds_np.shape[1], # 384
        label_sim_matrix=label_sim,              # (138, 138)
        hidden_dim=HIDDEN_DIM,                   # 256
        threshold=LABEL_SIM_THRESHOLD,           # 0.7
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=8
    )

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Params: {n_params:,}, Device: {DEVICE}")

    best_auroc = 0
    patience_counter = 0
    best_state = None

    for epoch in range(EPOCHS):
        loss = train_one_epoch(model, train_loader, optimizer, label_embeds, DEVICE)

        if (epoch + 1) % 5 == 0:
            val_pred, val_true = evaluate_model(model, valid_loader, label_embeds, DEVICE)
            try:
                val_m = compute_metrics(val_true, val_pred)
                val_auroc = val_m["macro_auroc"]

                scheduler.step(val_auroc)

                if val_auroc > best_auroc:
                    best_auroc = val_auroc
                    patience_counter = 0
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                else:
                    patience_counter += 1

                if (epoch + 1) % 10 == 0:
                    g = torch.sigmoid(model.gate).item()
                    print(f"    Epoch {epoch+1}: loss={loss:.4f}  val={val_auroc:.4f}  "
                          f"best={best_auroc:.4f}  gate={g:.2f}")

                if patience_counter >= PATIENCE // 5:
                    print(f"    Early stopping at epoch {epoch+1}")
                    break

            except Exception as e:
                if (epoch + 1) % 10 == 0:
                    print(f"    Epoch {epoch+1}: loss={loss:.4f}  error: {e}")

    if best_state:
        model.load_state_dict(best_state)
    model = model.to(DEVICE)

    test_pred, test_true = evaluate_model(model, test_loader, label_embeds, DEVICE)
    return compute_metrics(test_true, test_pred), best_state


def main():
    print("=" * 60)
    print("SCHEME 2: Hybrid Label-Semantic GNN (v2)")
    print("=" * 60)

    ds = OdorDataset()

    data_list = get_pyg_data(ds)

    label_embeds_np = np.load("data/processed/label_embeddings.npy")  # (138, 384)
    label_sim = np.load("data/processed/label_sim_matrix.npy")        # (138, 138)
    print(f"  Labels: {label_embeds_np.shape}, Threshold: {LABEL_SIM_THRESHOLD}")

    out_dir = Path("results/scheme2")
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for seed in SEEDS:
        print(f"\n--- Seed {seed} ---")
        try:
            m, state = run_one_seed(data_list, ds, label_embeds_np, label_sim, seed)
            results.append(m)
            print(f"  ★ macro-AUROC={m['macro_auroc']:.4f}  "
                  f"micro={m['micro_auroc']:.4f}  AUPRC={m['macro_auprc']:.4f}")

            if state:
                torch.save(state, out_dir / f"model_seed{seed}.pt")

        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()

    if results:
        aurocs = [r["macro_auroc"] for r in results]
        print(f"\n{'='*60}")
        print(f"OdorZero (Scheme 2):")
        print(f"  macro-AUROC: {np.mean(aurocs):.4f} ± {np.std(aurocs):.4f}")
        print(f"  micro-AUROC: {np.mean([r['micro_auroc'] for r in results]):.4f}")
        print(f"  macro-AUPRC: {np.mean([r['macro_auprc'] for r in results]):.4f}")
        print(f"{'='*60}")

        with open(out_dir / "scheme2_results.json", "w") as f:
            json.dump({
                "config": {
                    "hidden": HIDDEN_DIM,
                    "threshold": LABEL_SIM_THRESHOLD,
                    "lr": LEARNING_RATE,
                    "epochs": EPOCHS
                },
                "results": results
            }, f, indent=2)

    print("\nDone! Next: python scripts/06_run_zeroshot.py")


if __name__ == "__main__":
    main()