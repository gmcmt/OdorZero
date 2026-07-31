"""
Script 06v4: TRUE Zero-Shot with Configurable Label GNN
========================================================
Usage:
  python scripts/06v4_true_zeroshot_gat.py --gnn gcn
  python scripts/06v4_true_zeroshot_gat.py --gnn gat
  python scripts/06v4_true_zeroshot_gat.py --gnn gatv2
  python scripts/06v4_true_zeroshot_gat.py --gnn sage
  python scripts/06v4_true_zeroshot_gat.py --gnn gin
  python scripts/06v4_true_zeroshot_gat.py --gnn all    # run all types
  python scripts/06v4_true_zeroshot_gat.py --summary    # print saved results

Extra options:
  --topk 3          Top-K neighbors for unseen labels (default: 3)
  --splits 5        Number of zero-shot splits (default: 5)
  --heads 4         GAT attention heads (default: 4)
  --layers 2        GNN layers (default: 2)
"""
import sys, json, pickle, random, argparse
import numpy as np
from pathlib import Path

sys.path.insert(0, ".")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    NNConv, Set2Set, GATConv, GCNConv, SAGEConv, GINConv
)
from torch_geometric.loader import DataLoader
from torch_geometric.utils import dense_to_sparse
from sklearn.metrics import roc_auc_score

from src.data.dataset import OdorDataset
from src.data.splitter import get_or_create_split
from src.models.gnn.pom_gnn_pyg import ATOM_FEAT_DIM, BOND_FEAT_DIM
from src.models.scheme2.label_encoder import build_label_adj
from src.evaluation.metrics import compute_metrics
from src.utils.seed import set_seed

HIDDEN_DIM = 256
BATCH_SIZE = 128
STAGE1_EPOCHS = 60
STAGE2_EPOCHS = 100
DROP_PROB = 0.3
GATE_MAX = 0.6
N_SEEN = 100
TRAIN_THRESHOLD = 0.7
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# Label GNN Registry — add new types here
# ============================================================

class LabelGCN(nn.Module):
    """GCN: equal-weight neighbor aggregation."""
    def __init__(self, in_dim, hidden_dim, out_dim, n_layers=2, **kwargs):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(GCNConv(in_dim, hidden_dim))
        for _ in range(n_layers - 2):
            self.layers.append(GCNConv(hidden_dim, hidden_dim))
        self.layers.append(GCNConv(hidden_dim, out_dim))

    def forward(self, x, adj_dense):
        edge_index, _ = dense_to_sparse(adj_dense)
        for layer in self.layers[:-1]:
            x = F.relu(layer(x, edge_index))
        return self.layers[-1](x, edge_index)


class LabelGAT(nn.Module):
    """GAT: learned attention weights per neighbor."""
    def __init__(self, in_dim, hidden_dim, out_dim, n_layers=2, heads=4, **kwargs):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(GATConv(in_dim, hidden_dim // heads, heads=heads, concat=True))
        for _ in range(n_layers - 2):
            self.layers.append(GATConv(hidden_dim, hidden_dim // heads, heads=heads, concat=True))
        self.layers.append(GATConv(hidden_dim, out_dim, heads=1, concat=False))

    def forward(self, x, adj_dense):
        edge_index, _ = dense_to_sparse(adj_dense)
        for layer in self.layers[:-1]:
            x = F.relu(layer(x, edge_index))
            x = F.dropout(x, p=0.1, training=self.training)
        return self.layers[-1](x, edge_index)


class LabelGATv2(nn.Module):
    """GAT + residual + LayerNorm for stable training."""
    def __init__(self, in_dim, hidden_dim, out_dim, n_layers=2, heads=4, **kwargs):
        super().__init__()
        self.proj_in = nn.Linear(in_dim, hidden_dim)
        self.gat_layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(n_layers):
            self.gat_layers.append(GATConv(hidden_dim, hidden_dim // heads, heads=heads, concat=True))
            self.norms.append(nn.LayerNorm(hidden_dim))
        self.proj_out = nn.Linear(hidden_dim, out_dim)

    def forward(self, x, adj_dense):
        edge_index, _ = dense_to_sparse(adj_dense)
        h = F.relu(self.proj_in(x))
        for gat, norm in zip(self.gat_layers, self.norms):
            h_new = F.relu(gat(h, edge_index))
            h = norm(h + h_new)  # residual
        return self.proj_out(h)


class LabelSAGE(nn.Module):
    """GraphSAGE: sample-and-aggregate with learnable aggregator."""
    def __init__(self, in_dim, hidden_dim, out_dim, n_layers=2, **kwargs):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(SAGEConv(in_dim, hidden_dim))
        for _ in range(n_layers - 2):
            self.layers.append(SAGEConv(hidden_dim, hidden_dim))
        self.layers.append(SAGEConv(hidden_dim, out_dim))

    def forward(self, x, adj_dense):
        edge_index, _ = dense_to_sparse(adj_dense)
        for layer in self.layers[:-1]:
            x = F.relu(layer(x, edge_index))
        return self.layers[-1](x, edge_index)


class LabelGIN(nn.Module):
    """GIN: maximally expressive message passing."""
    def __init__(self, in_dim, hidden_dim, out_dim, n_layers=2, **kwargs):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(GINConv(nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))))
        for _ in range(n_layers - 2):
            self.layers.append(GINConv(nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))))
        self.layers.append(GINConv(nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, out_dim))))

    def forward(self, x, adj_dense):
        edge_index, _ = dense_to_sparse(adj_dense)
        for layer in self.layers[:-1]:
            x = F.relu(layer(x, edge_index))
        return self.layers[-1](x, edge_index)


GNN_REGISTRY = {
    "gcn": LabelGCN,
    "gat": LabelGAT,
    "gatv2": LabelGATv2,
    "sage": LabelSAGE,
    "gin": LabelGIN,
}


# ============================================================
# Molecule Encoder
# ============================================================

class MolEncoder(nn.Module):
    def __init__(self, hidden=HIDDEN_DIM):
        super().__init__()
        self.node_proj = nn.Linear(ATOM_FEAT_DIM, hidden)
        edge_net = nn.Sequential(nn.Linear(BOND_FEAT_DIM, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden * hidden))
        self.conv = NNConv(hidden, hidden, edge_net, aggr='mean')
        self.gru = nn.GRU(hidden, hidden)
        self.set2set = Set2Set(hidden, processing_steps=2)
        self.out_dim = hidden * 2

    def forward(self, data):
        x, ei, ea, batch = data.x, data.edge_index, data.edge_attr, data.batch
        h = F.relu(self.node_proj(x))
        hid = h.unsqueeze(0)
        for _ in range(4):
            m = F.relu(self.conv(h, ei, ea))
            h, hid = self.gru(m.unsqueeze(0), hid)
            h = h.squeeze(0)
        return self.set2set(h, batch)


# ============================================================
# Zero-Shot Model
# ============================================================

class ZeroShotModel(nn.Module):
    def __init__(self, n_seen, label_embed_dim, label_sim_seen,
                 gnn_type="gcn", gnn_kwargs=None, threshold=TRAIN_THRESHOLD):
        super().__init__()
        self.mol_encoder = MolEncoder()
        mol_out = self.mol_encoder.out_dim

        self.direct_head = nn.Sequential(
            nn.Linear(mol_out, HIDDEN_DIM), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(HIDDEN_DIM, n_seen))

        self.mol_proj = nn.Sequential(nn.Linear(mol_out, HIDDEN_DIM), nn.ReLU())
        self.label_proj = nn.Sequential(nn.Linear(label_embed_dim, HIDDEN_DIM), nn.ReLU())

        gnn_cls = GNN_REGISTRY[gnn_type]
        kw = gnn_kwargs or {}
        self.label_gnn = gnn_cls(HIDDEN_DIM, HIDDEN_DIM, HIDDEN_DIM, **kw)

        self.register_buffer("label_adj_seen", build_label_adj(label_sim_seen, threshold))
        self.gate = nn.Parameter(torch.tensor(0.5))
        self.alpha = nn.Parameter(torch.tensor(10.0))
        self.n_seen = n_seen

    def _semantic_logits_train(self, mol_feat, seen_embeds):
        h_mol = F.normalize(self.mol_proj(mol_feat), dim=-1)
        h_lab = self.label_proj(seen_embeds)
        h_lab = self.label_gnn(h_lab, self.label_adj_seen)
        h_lab = F.normalize(h_lab, dim=-1)
        return torch.matmul(h_mol, h_lab.T) * self.alpha

    def forward_semantic_only(self, data, seen_embeds):
        mol_feat = self.mol_encoder(data)
        return torch.sigmoid(self._semantic_logits_train(mol_feat, seen_embeds))

    def forward_train(self, data, seen_embeds, drop_a=False):
        mol_feat = self.mol_encoder(data)
        logits_s = self._semantic_logits_train(mol_feat, seen_embeds)
        if drop_a:
            return torch.sigmoid(logits_s)
        logits_d = self.direct_head(mol_feat)
        g = torch.sigmoid(self.gate)
        return torch.sigmoid(g * logits_d + (1 - g) * logits_s)

    def forward_zeroshot(self, data, all_embeds, n_seen, full_sim_matrix, topk=3):
        mol_feat = self.mol_encoder(data)
        h_lab_all = self.label_proj(all_embeds)
        n_total = h_lab_all.shape[0]

        extended_adj = torch.zeros(n_total, n_total, device=h_lab_all.device)
        extended_adj[:n_seen, :n_seen] = self.label_adj_seen

        sim_tensor = torch.tensor(full_sim_matrix, dtype=torch.float32, device=h_lab_all.device)
        for i in range(n_seen, n_total):
            sims_to_seen = sim_tensor[i, :n_seen]
            topk_idx = torch.topk(sims_to_seen, min(topk, n_seen)).indices
            for j in topk_idx:
                extended_adj[i, j] = 1.0
                extended_adj[j, i] = 1.0

        h_lab_all = self.label_gnn(h_lab_all, extended_adj)
        h_lab_all = F.normalize(h_lab_all, dim=-1)

        h_mol = F.normalize(self.mol_proj(mol_feat), dim=-1)
        logits_all = torch.matmul(h_mol, h_lab_all.T) * self.alpha

        logits_d = self.direct_head(mol_feat)
        g = torch.sigmoid(self.gate)
        pred_seen = torch.sigmoid(g * logits_d + (1 - g) * logits_all[:, :n_seen])
        pred_unseen = torch.sigmoid(logits_all[:, n_seen:])
        return pred_seen, pred_unseen


# ============================================================
# Training & Evaluation
# ============================================================

def create_label_split(n_labels, seed, n_seen=N_SEEN):
    random.seed(seed)
    all_labels = list(range(n_labels))
    random.shuffle(all_labels)
    return sorted(all_labels[:n_seen]), sorted(all_labels[n_seen:])


def train_model(ds, data_list, label_embeds_np, label_sim,
                seen_labels, gnn_type, gnn_kwargs=None, data_seed=42):
    set_seed(data_seed)
    split = get_or_create_split(ds.labels, data_seed)
    n = len(data_list)
    train_ld = DataLoader([data_list[i] for i in split["train"] if i < n],
                          batch_size=BATCH_SIZE, shuffle=True)
    valid_ld = DataLoader([data_list[i] for i in split["valid"] if i < n],
                          batch_size=BATCH_SIZE)

    seen_embeds = label_embeds_np[seen_labels]
    seen_sim = label_sim[np.ix_(seen_labels, seen_labels)]
    seen_embeds_t = torch.tensor(seen_embeds, dtype=torch.float32).to(DEVICE)
    seen_cols = seen_labels

    model = ZeroShotModel(
        n_seen=len(seen_labels),
        label_embed_dim=label_embeds_np.shape[1],
        label_sim_seen=seen_sim,
        gnn_type=gnn_type,
        gnn_kwargs=gnn_kwargs,
    ).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"    Params: {n_params:,}")

    # Stage 1
    for p in model.direct_head.parameters():
        p.requires_grad = False
    model.gate.requires_grad = False
    opt1 = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=0.001, weight_decay=1e-5)

    best1, state1 = 0, None
    for epoch in range(STAGE1_EPOCHS):
        model.train()
        for batch in train_ld:
            batch = batch.to(DEVICE)
            pred = model.forward_semantic_only(batch, seen_embeds_t)
            loss = F.binary_cross_entropy(pred, batch.y[:, seen_cols])
            opt1.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt1.step()
        if (epoch + 1) % 20 == 0:
            model.eval()
            ps, ls_ = [], []
            with torch.no_grad():
                for b in valid_ld:
                    b = b.to(DEVICE)
                    ps.append(model.forward_semantic_only(b, seen_embeds_t).cpu().numpy())
                    ls_.append(b.y[:, seen_cols].cpu().numpy())
            va = compute_metrics(np.vstack(ls_), np.vstack(ps))["macro_auroc"]
            if va > best1:
                best1 = va
                state1 = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            print(f"    S1 Epoch {epoch+1}: val={va:.4f}")

    if state1:
        model.load_state_dict(state1)
    for p in model.parameters():
        p.requires_grad = True

    # Stage 2
    opt2 = torch.optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-5)
    sch2 = torch.optim.lr_scheduler.ReduceLROnPlateau(opt2, mode='max', factor=0.5, patience=8)
    best2, pat, state2 = 0, 0, None
    for epoch in range(STAGE2_EPOCHS):
        model.train()
        for batch in train_ld:
            batch = batch.to(DEVICE)
            do_drop = torch.rand(1).item() < DROP_PROB
            pred = model.forward_train(batch, seen_embeds_t, drop_a=do_drop)
            bce = F.binary_cross_entropy(pred, batch.y[:, seen_cols])
            g = torch.sigmoid(model.gate)
            loss = bce + 1.0 * F.relu(g - GATE_MAX)
            opt2.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt2.step()
        if (epoch + 1) % 5 == 0:
            model.eval()
            ps, ls_ = [], []
            with torch.no_grad():
                for b in valid_ld:
                    b = b.to(DEVICE)
                    ps.append(model.forward_train(b, seen_embeds_t).cpu().numpy())
                    ls_.append(b.y[:, seen_cols].cpu().numpy())
            try:
                va = compute_metrics(np.vstack(ls_), np.vstack(ps))["macro_auroc"]
                sch2.step(va)
                if va > best2:
                    best2 = va; pat = 0
                    state2 = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                else:
                    pat += 1
                if (epoch + 1) % 20 == 0:
                    g_val = torch.sigmoid(model.gate).item()
                    print(f"    S2 Epoch {epoch+1}: val={va:.4f} gate={g_val:.2f}")
                if pat >= 5:
                    print(f"    Early stop at {epoch+1}"); break
            except:
                pass

    if state2:
        model.load_state_dict(state2)
    return model


def evaluate_zeroshot(model, ds, data_list, label_embeds_np, label_sim,
                      seen_labels, unseen_labels, topk=3, data_seed=42):
    split = get_or_create_split(ds.labels, data_seed)
    n = len(data_list)
    test_idx = [i for i in split["test"] if i < n]
    test_ld = DataLoader([data_list[i] for i in test_idx], batch_size=BATCH_SIZE)

    reorder = seen_labels + unseen_labels
    reordered_embeds = torch.tensor(
        label_embeds_np[reorder], dtype=torch.float32).to(DEVICE)
    reordered_sim = label_sim[np.ix_(reorder, reorder)]

    model.eval()
    all_ps, all_pu, all_lb = [], [], []
    with torch.no_grad():
        for batch in test_ld:
            batch = batch.to(DEVICE)
            ps, pu = model.forward_zeroshot(
                batch, reordered_embeds, len(seen_labels), reordered_sim, topk=topk)
            all_ps.append(ps.cpu().numpy())
            all_pu.append(pu.cpu().numpy())
            all_lb.append(batch.y.cpu().numpy())

    pred_seen = np.vstack(all_ps)
    pred_unseen = np.vstack(all_pu)
    labels_all = np.vstack(all_lb)

    sa, ua = [], []
    for i, idx in enumerate(seen_labels):
        y = labels_all[:, idx]
        if y.sum() > 0 and y.sum() < len(y):
            sa.append(roc_auc_score(y, pred_seen[:, i]))
    for i, idx in enumerate(unseen_labels):
        y = labels_all[:, idx]
        if y.sum() > 0 and y.sum() < len(y):
            ua.append(roc_auc_score(y, pred_unseen[:, i]))

    s = np.mean(sa) if sa else 0
    u = np.mean(ua) if ua else 0
    h = 2*s*u/(s+u) if (s+u) > 0 else 0
    return {"seen_auroc": s, "unseen_auroc": u, "harmonic_mean": h,
            "n_seen_valid": len(sa), "n_unseen_valid": len(ua)}


def run_gnn_type(gnn_type, ds, data_list, label_embeds_np, label_sim,
                 topk, n_splits, gnn_kwargs=None):
    print(f"\n{'#'*60}")
    print(f"# Label GNN: {gnn_type.upper()}, Top-K={topk}")
    print(f"{'#'*60}")

    type_results = []
    for zs_seed in range(n_splits):
        seen, unseen = create_label_split(ds.n_labels, seed=zs_seed * 100 + 7)
        print(f"\n  Split {zs_seed} (seen={len(seen)}, unseen={len(unseen)})")

        model = train_model(ds, data_list, label_embeds_np, label_sim,
                            seen, gnn_type=gnn_type, gnn_kwargs=gnn_kwargs)
        result = evaluate_zeroshot(
            model, ds, data_list, label_embeds_np, label_sim, seen, unseen, topk=topk)
        type_results.append(result)
        print(f"  ★ Seen={result['seen_auroc']:.4f}  "
              f"Unseen={result['unseen_auroc']:.4f}  "
              f"HM={result['harmonic_mean']:.4f}")

    s = np.mean([r["seen_auroc"] for r in type_results])
    u = np.mean([r["unseen_auroc"] for r in type_results])
    h = np.mean([r["harmonic_mean"] for r in type_results])
    print(f"\n  {gnn_type.upper()} MEAN: seen={s:.4f}  unseen={u:.4f}  HM={h:.4f}")
    return type_results


def print_summary():
    res_path = Path("results/zeroshot/true_zeroshot_gnn_comparison.json")
    if not res_path.exists():
        print("No results found. Run experiments first.")
        return
    with open(res_path) as f:
        all_results = json.load(f)

    print(f"\n{'='*60}")
    print(f"{'ZERO-SHOT GNN COMPARISON':^60}")
    print(f"{'='*60}")
    print(f"{'GNN Type':<15} {'Seen':<14} {'Unseen':<14} {'HM':<10}")
    print("-" * 53)
    for gnn_type, res in all_results.items():
        s = np.mean([r["seen_auroc"] for r in res])
        u = np.mean([r["unseen_auroc"] for r in res])
        h = np.mean([r["harmonic_mean"] for r in res])
        u_std = np.std([r["unseen_auroc"] for r in res])
        print(f"{gnn_type:<15} {s:.4f}        {u:.4f}±{u_std:.3f}  {h:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gnn", type=str, default="all",
                        help=f"GNN type: {list(GNN_REGISTRY.keys())} or 'all'")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--heads", type=int, default=4, help="GAT attention heads")
    parser.add_argument("--layers", type=int, default=2, help="GNN layers")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()

    if args.summary:
        print_summary()
        return

    print("=" * 60)
    print(f"TRUE ZERO-SHOT — GNN={args.gnn}, Top-K={args.topk}")
    print(f"Available GNN types: {list(GNN_REGISTRY.keys())}")
    print("=" * 60)

    ds = OdorDataset()
    with open("data/processed/pyg_data.pkl", "rb") as f:
        data_list = pickle.load(f)
    label_embeds_np = np.load("data/processed/label_embeddings.npy")
    label_sim = np.load("data/processed/label_sim_matrix.npy")

    out_dir = Path("results/zeroshot")
    out_dir.mkdir(parents=True, exist_ok=True)

    gnn_kwargs = {"heads": args.heads, "n_layers": args.layers}

    # Load existing results if any
    res_path = out_dir / "true_zeroshot_gnn_comparison.json"
    if res_path.exists():
        with open(res_path) as f:
            all_results = json.load(f)
    else:
        all_results = {}

    # Determine which types to run
    if args.gnn == "all":
        types_to_run = list(GNN_REGISTRY.keys())
    else:
        if args.gnn not in GNN_REGISTRY:
            print(f"Unknown GNN type: {args.gnn}")
            print(f"Available: {list(GNN_REGISTRY.keys())}")
            return
        types_to_run = [args.gnn]

    for gnn_type in types_to_run:
        key = f"{gnn_type}_k{args.topk}_l{args.layers}"
        type_results = run_gnn_type(
            gnn_type, ds, data_list, label_embeds_np, label_sim,
            topk=args.topk, n_splits=args.splits, gnn_kwargs=gnn_kwargs)
        all_results[key] = type_results

    # Save
    with open(res_path, "w") as f:
        json.dump(all_results, f, indent=2)

    # Print summary
    print(f"\n{'='*60}")
    print(f"{'SUMMARY':^60}")
    print(f"{'='*60}")
    print(f"{'Config':<25} {'Seen':<12} {'Unseen':<12} {'HM':<10}")
    print("-" * 59)
    for key, res in all_results.items():
        s = np.mean([r["seen_auroc"] for r in res])
        u = np.mean([r["unseen_auroc"] for r in res])
        h = np.mean([r["harmonic_mean"] for r in res])
        u_std = np.std([r["unseen_auroc"] for r in res])
        print(f"{key:<25} {s:.4f}       {u:.4f}±{u_std:.3f} {h:.4f}")


if __name__ == "__main__":
    main()