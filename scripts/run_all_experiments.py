"""
Consolidated Experiment Runner
================================
Runs all supplementary experiments:

1. Zero-shot training strategy ablation
   - Full model (GATv2, K=3)
   - w/o Two-Stage (no alignment pre-training)
   - w/o Path Masking (DROP_PROB=0)
   - w/o Gate Reg (lambda_cap=0)

2. Pyrfume dataset standard prediction
   - Download and process Pyrfume
   - Run OdorZero + baselines on Pyrfume

3. AROMMA comparison framework
   - Placeholder for AROMMA predictions
   - Consistent evaluation metrics

Usage:
  python run_all_experiments.py --task all          # run everything
  python run_all_experiments.py --task zs_ablation  # ablation only
  python run_all_experiments.py --task pyrfume       # Pyrfume only
  python run_all_experiments.py --task aromma        # AROMMA eval only
"""

import sys, os, json, pickle, random, argparse, time
from pathlib import Path
import numpy as np

sys.path.insert(0, ".")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import NNConv, Set2Set, GATConv
from torch_geometric.loader import DataLoader
from torch_geometric.utils import dense_to_sparse

from src.data.dataset import OdorDataset
from src.data.splitter import get_or_create_split
from src.models.gnn.pom_gnn_pyg import ATOM_FEAT_DIM, BOND_FEAT_DIM
from src.models.scheme2.label_encoder import build_label_adj
from src.evaluation.metrics import compute_metrics
from src.utils.seed import set_seed

HIDDEN_DIM = 256
BATCH_SIZE = 128
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================
# Model Definition (same as 06v4)
# ============================================================

class LabelGATv2(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, n_layers=2, heads=4):
        super().__init__()
        self.proj_in = nn.Linear(in_dim, hidden_dim)
        self.gat_layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(n_layers):
            self.gat_layers.append(GATConv(hidden_dim, hidden_dim // heads,
                                           heads=heads, concat=True))
            self.norms.append(nn.LayerNorm(hidden_dim))
        self.proj_out = nn.Linear(hidden_dim, out_dim)

    def forward(self, x, adj_dense):
        edge_index, _ = dense_to_sparse(adj_dense)
        h = F.relu(self.proj_in(x))
        for gat, norm in zip(self.gat_layers, self.norms):
            h_new = F.relu(gat(h, edge_index))
            h = norm(h + h_new)
        return self.proj_out(h)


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


class ZeroShotModel(nn.Module):
    def __init__(self, n_seen, label_embed_dim, label_sim_seen,
                 threshold=0.7, use_semantic=True):
        super().__init__()
        self.mol_encoder = MolEncoder()
        mol_out = self.mol_encoder.out_dim
        self.direct_head = nn.Sequential(
            nn.Linear(mol_out, HIDDEN_DIM), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(HIDDEN_DIM, n_seen))
        self.mol_proj = nn.Sequential(nn.Linear(mol_out, HIDDEN_DIM), nn.ReLU())
        self.label_proj = nn.Sequential(nn.Linear(label_embed_dim, HIDDEN_DIM), nn.ReLU())
        self.label_gnn = LabelGATv2(HIDDEN_DIM, HIDDEN_DIM, HIDDEN_DIM)
        self.register_buffer("label_adj_seen", build_label_adj(label_sim_seen, threshold))
        self.gate = nn.Parameter(torch.tensor(0.5))
        self.alpha = nn.Parameter(torch.tensor(10.0))
        self.n_seen = n_seen
        self.use_semantic = use_semantic

    def _semantic_logits(self, mol_feat, seen_embeds):
        h_mol = F.normalize(self.mol_proj(mol_feat), dim=-1)
        h_lab = self.label_proj(seen_embeds)
        h_lab = self.label_gnn(h_lab, self.label_adj_seen)
        h_lab = F.normalize(h_lab, dim=-1)
        return torch.matmul(h_mol, h_lab.T) * self.alpha

    def forward_semantic_only(self, data, seen_embeds):
        mol_feat = self.mol_encoder(data)
        return torch.sigmoid(self._semantic_logits(mol_feat, seen_embeds))

    def forward_train(self, data, seen_embeds, drop_a=False):
        mol_feat = self.mol_encoder(data)
        if not self.use_semantic:
            return torch.sigmoid(self.direct_head(mol_feat))
        logits_s = self._semantic_logits(mol_feat, seen_embeds)
        if drop_a:
            return torch.sigmoid(logits_s)
        logits_d = self.direct_head(mol_feat)
        g = torch.sigmoid(self.gate)
        return torch.sigmoid(g * logits_d + (1 - g) * logits_s)

    def forward_zeroshot(self, data, seen_embeds, unseen_embeds, topk=3):
        mol_feat = self.mol_encoder(data)
        h_mol = F.normalize(self.mol_proj(mol_feat), dim=-1)

        # Seen labels through GNN
        h_seen = self.label_proj(seen_embeds)
        h_seen = self.label_gnn(h_seen, self.label_adj_seen)
        h_seen = F.normalize(h_seen, dim=-1)

        # Unseen labels: connect to Top-K seen, propagate
        n_seen = seen_embeds.shape[0]
        n_unseen = unseen_embeds.shape[0]
        n_total = n_seen + n_unseen

        all_embeds = torch.cat([seen_embeds, unseen_embeds], dim=0)
        h_all = self.label_proj(all_embeds)

        extended_adj = torch.zeros(n_total, n_total, device=h_all.device)
        extended_adj[:n_seen, :n_seen] = self.label_adj_seen

        h_s = h_all[:n_seen].detach()
        h_u = h_all[n_seen:].detach()
        sim = torch.matmul(F.normalize(h_u, dim=-1), F.normalize(h_s, dim=-1).T)
        for i in range(n_unseen):
            topk_idx = torch.topk(sim[i], min(topk, n_seen)).indices
            for j in topk_idx:
                extended_adj[n_seen + i, j] = 1.0
                extended_adj[j, n_seen + i] = 1.0

        h_all = self.label_gnn(h_all, extended_adj)
        h_all = F.normalize(h_all, dim=-1)

        logits_seen = torch.matmul(h_mol, h_all[:n_seen].T) * self.alpha
        logits_unseen = torch.matmul(h_mol, h_all[n_seen:].T) * self.alpha

        return torch.sigmoid(logits_seen), torch.sigmoid(logits_unseen)


# ============================================================
# Training Function with configurable ablation
# ============================================================

def train_model(ds, data_list, label_embeds_np, label_sim, seen_labels,
                data_seed=42,
                use_two_stage=True,
                use_path_masking=True,
                use_gate_reg=True,
                use_semantic=True,
                stage1_epochs=60,
                stage2_epochs=100,
                gate_max=0.6,
                drop_prob=0.3):
    """Train model with configurable ablation flags."""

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
        use_semantic=use_semantic,
    ).to(DEVICE)

    if not use_semantic:
        # No semantic path: just train direct head
        opt = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
        best, state = 0, None
        for epoch in range(stage1_epochs + stage2_epochs):
            model.train()
            for batch in train_ld:
                batch = batch.to(DEVICE)
                pred = model.forward_train(batch, seen_embeds_t)
                loss = F.binary_cross_entropy(pred, batch.y[:, seen_cols])
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            if (epoch + 1) % 10 == 0:
                model.eval()
                ps, ls_ = [], []
                with torch.no_grad():
                    for b in valid_ld:
                        b = b.to(DEVICE)
                        ps.append(model.forward_train(b, seen_embeds_t).cpu().numpy())
                        ls_.append(b.y[:, seen_cols].cpu().numpy())
                va = compute_metrics(np.vstack(ls_), np.vstack(ps))["macro_auroc"]
                if va > best:
                    best = va
                    state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if state:
            model.load_state_dict(state)
        return model

    # ---- Stage 1: Alignment pre-training ----
    if use_two_stage:
        for p in model.direct_head.parameters():
            p.requires_grad = False
        model.gate.requires_grad = False
        opt1 = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                                lr=0.001, weight_decay=1e-5)
        best1, state1 = 0, None
        for epoch in range(stage1_epochs):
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
        if state1:
            model.load_state_dict(state1)
        for p in model.parameters():
            p.requires_grad = True

    # ---- Stage 2: Joint training ----
    opt2 = torch.optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-5)
    best2, pat, state2 = 0, 0, None

    actual_drop = drop_prob if use_path_masking else 0.0
    actual_lambda = 1.0 if use_gate_reg else 0.0

    for epoch in range(stage2_epochs):
        model.train()
        for batch in train_ld:
            batch = batch.to(DEVICE)
            do_drop = torch.rand(1).item() < actual_drop
            pred = model.forward_train(batch, seen_embeds_t, drop_a=do_drop)
            bce = F.binary_cross_entropy(pred, batch.y[:, seen_cols])
            g = torch.sigmoid(model.gate)
            loss = bce + actual_lambda * F.relu(g - gate_max)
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
                if va > best2:
                    best2 = va; pat = 0
                    state2 = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                else:
                    pat += 1
                if pat >= 5:
                    break
            except:
                pass
    if state2:
        model.load_state_dict(state2)
    return model


# ============================================================
# Evaluation
# ============================================================

def evaluate_zeroshot(model, ds, data_list, label_embeds_np, seen_labels, unseen_labels,
                      data_seed=42):
    """Evaluate on both seen and unseen labels."""
    set_seed(data_seed)
    split = get_or_create_split(ds.labels, data_seed)
    n = len(data_list)
    test_ld = DataLoader([data_list[i] for i in split["test"] if i < n],
                         batch_size=BATCH_SIZE)

    seen_embeds_t = torch.tensor(label_embeds_np[seen_labels], dtype=torch.float32).to(DEVICE)
    unseen_embeds_t = torch.tensor(label_embeds_np[unseen_labels], dtype=torch.float32).to(DEVICE)

    model.eval()
    all_pred_seen, all_pred_unseen, all_y_seen, all_y_unseen = [], [], [], []

    with torch.no_grad():
        for batch in test_ld:
            batch = batch.to(DEVICE)
            if model.use_semantic:
                pred_s, pred_u = model.forward_zeroshot(batch, seen_embeds_t, unseen_embeds_t)
                all_pred_seen.append(pred_s.cpu().numpy())
                all_pred_unseen.append(pred_u.cpu().numpy())
            else:
                pred_s = model.forward_train(batch, seen_embeds_t)
                all_pred_seen.append(pred_s.cpu().numpy())
            all_y_seen.append(batch.y[:, seen_labels].cpu().numpy())
            all_y_unseen.append(batch.y[:, unseen_labels].cpu().numpy())

    y_seen = np.vstack(all_y_seen)
    p_seen = np.vstack(all_pred_seen)
    seen_auroc = compute_metrics(y_seen, p_seen)["macro_auroc"]

    if model.use_semantic and len(all_pred_unseen) > 0:
        y_unseen = np.vstack(all_y_unseen)
        p_unseen = np.vstack(all_pred_unseen)
        unseen_auroc = compute_metrics(y_unseen, p_unseen)["macro_auroc"]
    else:
        unseen_auroc = None

    return seen_auroc, unseen_auroc


def create_label_split(n_labels, seed, n_seen=100):
    random.seed(seed)
    idx = list(range(n_labels))
    random.shuffle(idx)
    return sorted(idx[:n_seen]), sorted(idx[n_seen:])


# ============================================================
# Task 1: Zero-Shot Training Strategy Ablation (Zero-shot ablation)
# ============================================================

def run_zs_ablation():
    print("=" * 70)
    print("TASK 1: Zero-Shot Training Strategy Ablation (Zero-shot ablation)")
    print("=" * 70)

    ds = OdorDataset()
    with open("data/processed/pyg_data.pkl", "rb") as f:
        data_list = pickle.load(f)
    label_embeds_np = np.load("data/processed/label_embeddings.npy")
    label_sim = np.load("data/processed/label_sim_matrix.npy")

    # Ablation configurations
    configs = {
        "Full model": dict(use_two_stage=True, use_path_masking=True,
                           use_gate_reg=True, use_semantic=True),
        "w/o Two-Stage": dict(use_two_stage=False, use_path_masking=True,
                              use_gate_reg=True, use_semantic=True),
        "w/o Path Masking": dict(use_two_stage=True, use_path_masking=False,
                                 use_gate_reg=True, use_semantic=True),
        "w/o Gate Reg": dict(use_two_stage=True, use_path_masking=True,
                             use_gate_reg=False, use_semantic=True),
        "w/o Semantic Path": dict(use_two_stage=True, use_path_masking=True,
                                  use_gate_reg=True, use_semantic=False),
    }

    label_seeds = [7, 13, 42, 99, 256]
    results = {}

    for config_name, kwargs in configs.items():
        print(f"\n{'='*50}")
        print(f"  Config: {config_name}")
        print(f"{'='*50}")

        seen_scores, unseen_scores = [], []

        for ls in label_seeds:
            seen_labels, unseen_labels = create_label_split(ds.n_labels, ls)
            print(f"  Label seed {ls}: seen={len(seen_labels)}, unseen={len(unseen_labels)}")

            model = train_model(ds, data_list, label_embeds_np, label_sim,
                                seen_labels, data_seed=42, **kwargs)

            seen_auc, unseen_auc = evaluate_zeroshot(
                model, ds, data_list, label_embeds_np, seen_labels, unseen_labels)

            seen_scores.append(seen_auc)
            if unseen_auc is not None:
                unseen_scores.append(unseen_auc)

            print(f"    Seen={seen_auc:.4f}  Unseen={unseen_auc if unseen_auc else 'N/A'}")

        seen_mean = np.mean(seen_scores)
        seen_std = np.std(seen_scores)

        if unseen_scores:
            unseen_mean = np.mean(unseen_scores)
            unseen_std = np.std(unseen_scores)
            hm = 2 * seen_mean * unseen_mean / (seen_mean + unseen_mean)
        else:
            unseen_mean, unseen_std, hm = None, None, None

        results[config_name] = {
            "seen_mean": seen_mean, "seen_std": seen_std,
            "unseen_mean": unseen_mean, "unseen_std": unseen_std,
            "hm": hm,
        }

        print(f"\n  >> {config_name}: Seen={seen_mean:.3f}±{seen_std:.3f}  "
              f"Unseen={f'{unseen_mean:.3f}±{unseen_std:.3f}' if unseen_mean else 'N/A'}  "
              f"HM={f'{hm:.3f}' if hm else 'N/A'}")

    # Print LaTeX table
    print(f"\n{'='*70}")
    print("TABLE 9 (LaTeX):")
    print("="*70)
    print(r"\begin{table}[t]")
    print(r"\centering")
    print(r"\caption{Training strategy ablation under zero-shot evaluation.}")
    print(r"\label{tab:zs_ablation}")
    print(r"\small")
    print(r"\begin{tabular}{@{}lccc@{}}")
    print(r"\toprule")
    print(r"\textbf{Variant} & \textbf{Seen} & \textbf{Unseen} & \textbf{HM} \\")
    print(r"\midrule")
    for name, r in results.items():
        seen_str = f".{int(r['seen_mean']*1000):03d}"
        if r['unseen_mean'] is not None:
            unseen_str = f".{int(r['unseen_mean']*1000):03d}"
            hm_str = f".{int(r['hm']*1000):03d}"
        else:
            unseen_str = "N/A"
            hm_str = "N/A"
        bold = r"\textbf" if name == "Full model" else ""
        if bold:
            print(f"\\textbf{{{name}}} & \\textbf{{{seen_str}}} & \\textbf{{{unseen_str}}} & \\textbf{{{hm_str}}} \\\\")
        else:
            print(f"{name} & {seen_str} & {unseen_str} & {hm_str} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")

    # Save results
    out = Path("results/ablation")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "zs_training_ablation.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved to {out / 'zs_training_ablation.json'}")

    return results


# ============================================================
# Task 2: Pyrfume Dataset Validation
# ============================================================

def run_pyrfume():
    print("\n" + "=" * 70)
    print("TASK 2: Pyrfume Dataset Validation")
    print("=" * 70)

    # Step 1: Try to load Pyrfume
    try:
        import pyrfume
        print("  pyrfume package found.")
    except ImportError:
        print("  Installing pyrfume...")
        os.system("pip install pyrfume --break-system-packages -q")
        import pyrfume

    # Step 2: Load and process Pyrfume data
    print("  Loading Pyrfume data...")
    try:
        # Pyrfume provides multiple datasets; use the GoodScents + Leffingwell merge
        # which is the larger version of GS-LF
        from pyrfume import load_data
        behavior = pyrfume.load_data("leffingwell/behavior.csv")
        molecules = pyrfume.load_data("leffingwell/molecules.csv")
    except Exception as e:
        print(f"  WARNING: Could not load Pyrfume Leffingwell data: {e}")
        print("  Trying alternative: loading from Pyrfume archive...")
        try:
            behavior = pyrfume.load_data("goodscents/behavior.csv")
            molecules = pyrfume.load_data("goodscents/molecules.csv")
        except Exception as e2:
            print(f"  ERROR: Could not load any Pyrfume data: {e2}")
            print("  Manual download required:")
            print("    1. Visit https://pyrfume.org/")
            print("    2. Download the GoodScents or Leffingwell behavior+molecules CSVs")
            print("    3. Place them in data/pyrfume/")
            print("    4. Re-run with --task pyrfume")

            # Try loading from local files
            pyrfume_dir = Path("data/pyrfume")
            if not pyrfume_dir.exists():
                pyrfume_dir.mkdir(parents=True, exist_ok=True)
                print(f"\n  Created {pyrfume_dir}/ — place CSV files here and re-run.")
                return None

            import pandas as pd
            try:
                behavior = pd.read_csv(pyrfume_dir / "behavior.csv", index_col=0)
                molecules = pd.read_csv(pyrfume_dir / "molecules.csv", index_col=0)
            except:
                print("  No local Pyrfume files found. Skipping.")
                return None

    print(f"  Behavior shape: {behavior.shape}")
    print(f"  Molecules shape: {molecules.shape}")

    # Step 3: Process into SMILES + binary label matrix
    import pandas as pd
    from rdkit import Chem

    # Merge and get SMILES
    if 'IsomericSMILES' in molecules.columns:
        smiles_col = 'IsomericSMILES'
    elif 'SMILES' in molecules.columns:
        smiles_col = 'SMILES'
    else:
        smiles_col = molecules.columns[0]
        print(f"  Using column '{smiles_col}' for SMILES")

    # Get valid SMILES
    valid_smiles = []
    valid_labels = []
    label_cols = [c for c in behavior.columns if behavior[c].dtype in ['int64', 'float64', 'bool']]

    if len(label_cols) == 0:
        # Try to parse behavior as text labels
        print("  Behavior data appears to be text-based. Processing...")
        # This depends on the exact format
        print("  WARNING: Pyrfume behavior format varies. Manual processing may be needed.")
        return None

    print(f"  Found {len(label_cols)} label columns")

    # Convert to binary matrix
    label_matrix = behavior[label_cols].fillna(0)
    if label_matrix.max().max() > 1:
        label_matrix = (label_matrix > 0).astype(int)

    # Filter: keep labels with >= 10 positive examples
    label_counts = label_matrix.sum()
    good_labels = label_counts[label_counts >= 10].index.tolist()
    label_matrix = label_matrix[good_labels]
    print(f"  After filtering: {label_matrix.shape[0]} molecules, {label_matrix.shape[1]} labels")

    # Get SMILES for each molecule
    common_idx = label_matrix.index.intersection(molecules.index)
    label_matrix = label_matrix.loc[common_idx]
    smiles_list = molecules.loc[common_idx, smiles_col].tolist()

    # Validate SMILES
    valid_idx = []
    for i, smi in enumerate(smiles_list):
        try:
            mol = Chem.MolFromSmiles(str(smi))
            if mol is not None:
                valid_idx.append(i)
        except:
            pass

    smiles_list = [smiles_list[i] for i in valid_idx]
    label_matrix = label_matrix.iloc[valid_idx]
    labels_np = label_matrix.values.astype(np.float32)
    label_names = list(label_matrix.columns)

    print(f"  Final: {len(smiles_list)} valid molecules, {len(label_names)} labels")
    print(f"  Avg labels per molecule: {labels_np.sum(axis=1).mean():.1f}")
    print(f"  Label frequency range: {int(labels_np.sum(axis=0).min())} - {int(labels_np.sum(axis=0).max())}")

    # Step 4: Create PyG data
    print("  Creating PyG data for Pyrfume...")
    from src.data.featurizer import mol_to_pyg_data

    pyrfume_data_list = []
    valid_final = []
    for i, smi in enumerate(smiles_list):
        try:
            data = mol_to_pyg_data(smi)
            if data is not None:
                data.y = torch.tensor(labels_np[i], dtype=torch.float32).unsqueeze(0)
                pyrfume_data_list.append(data)
                valid_final.append(i)
        except:
            pass

    labels_np = labels_np[valid_final]
    smiles_list = [smiles_list[i] for i in valid_final]
    print(f"  PyG conversion: {len(pyrfume_data_list)} molecules processed")

    # Step 5: Generate label embeddings for Pyrfume labels
    print("  Generating label embeddings...")
    from sentence_transformers import SentenceTransformer
    st_model = SentenceTransformer('all-MiniLM-L6-v2')

    pyrfume_label_embeds = []
    for label in label_names:
        sensory = f"{label} odor sensory: {label}"
        chem = f"{label} odor chemistry: {label}"
        contrast = f"{label} odor identity: {label}"
        vecs = st_model.encode([sensory, chem, contrast])
        avg = vecs.mean(axis=0)
        avg = avg / np.linalg.norm(avg)
        pyrfume_label_embeds.append(avg)
    pyrfume_label_embeds = np.stack(pyrfume_label_embeds).astype(np.float32)

    # Step 6: Compute label similarity matrix
    from sklearn.metrics.pairwise import cosine_similarity
    pyrfume_label_sim = cosine_similarity(pyrfume_label_embeds)

    # Step 7: Train and evaluate (standard prediction, all labels seen)
    print("\n  Training OdorZero on Pyrfume (standard prediction)...")

    n_labels = len(label_names)
    n_mols = len(pyrfume_data_list)

    # Simple 80/10/10 split
    indices = list(range(n_mols))
    random.seed(42)
    random.shuffle(indices)
    n_train = int(0.8 * n_mols)
    n_valid = int(0.1 * n_mols)
    train_idx = indices[:n_train]
    valid_idx = indices[n_train:n_train+n_valid]
    test_idx = indices[n_train+n_valid:]

    train_ld = DataLoader([pyrfume_data_list[i] for i in train_idx],
                          batch_size=BATCH_SIZE, shuffle=True)
    valid_ld = DataLoader([pyrfume_data_list[i] for i in valid_idx],
                          batch_size=BATCH_SIZE)
    test_ld = DataLoader([pyrfume_data_list[i] for i in test_idx],
                         batch_size=BATCH_SIZE)

    all_labels = list(range(n_labels))
    seen_embeds_t = torch.tensor(pyrfume_label_embeds, dtype=torch.float32).to(DEVICE)

    model = ZeroShotModel(
        n_seen=n_labels,
        label_embed_dim=pyrfume_label_embeds.shape[1],
        label_sim_seen=pyrfume_label_sim,
    ).to(DEVICE)

    # Stage 1
    for p in model.direct_head.parameters():
        p.requires_grad = False
    model.gate.requires_grad = False
    opt1 = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                            lr=0.001, weight_decay=1e-5)
    for epoch in range(60):
        model.train()
        for batch in train_ld:
            batch = batch.to(DEVICE)
            pred = model.forward_semantic_only(batch, seen_embeds_t)
            loss = F.binary_cross_entropy(pred, batch.y.squeeze(1) if batch.y.dim() > 1 else batch.y)
            opt1.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt1.step()
        if (epoch + 1) % 20 == 0:
            print(f"    S1 Epoch {epoch+1}")

    for p in model.parameters():
        p.requires_grad = True

    # Stage 2
    opt2 = torch.optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-5)
    best, state = 0, None
    for epoch in range(100):
        model.train()
        for batch in train_ld:
            batch = batch.to(DEVICE)
            do_drop = torch.rand(1).item() < 0.3
            pred = model.forward_train(batch, seen_embeds_t, drop_a=do_drop)
            target = batch.y.squeeze(1) if batch.y.dim() > 1 else batch.y
            bce = F.binary_cross_entropy(pred, target)
            g = torch.sigmoid(model.gate)
            loss = bce + 1.0 * F.relu(g - 0.6)
            opt2.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt2.step()
        if (epoch + 1) % 10 == 0:
            model.eval()
            ps, ls_ = [], []
            with torch.no_grad():
                for b in valid_ld:
                    b = b.to(DEVICE)
                    pred = model.forward_train(b, seen_embeds_t)
                    target = b.y.squeeze(1) if b.y.dim() > 1 else b.y
                    ps.append(pred.cpu().numpy())
                    ls_.append(target.cpu().numpy())
            try:
                va = compute_metrics(np.vstack(ls_), np.vstack(ps))["macro_auroc"]
                if va > best:
                    best = va
                    state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                if (epoch + 1) % 20 == 0:
                    print(f"    S2 Epoch {epoch+1}: val={va:.4f}")
            except:
                pass

    if state:
        model.load_state_dict(state)

    # Evaluate on test set
    model.eval()
    ps, ls_ = [], []
    with torch.no_grad():
        for b in test_ld:
            b = b.to(DEVICE)
            pred = model.forward_train(b, seen_embeds_t)
            target = b.y.squeeze(1) if b.y.dim() > 1 else b.y
            ps.append(pred.cpu().numpy())
            ls_.append(target.cpu().numpy())

    preds = np.vstack(ps)
    labels_test = np.vstack(ls_)
    metrics = compute_metrics(labels_test, preds)

    print(f"\n  Pyrfume Results:")
    print(f"    Molecules: {n_mols}, Labels: {n_labels}")
    print(f"    macro-AUROC: {metrics['macro_auroc']:.4f}")
    print(f"    micro-AUROC: {metrics.get('micro_auroc', 'N/A')}")

    # Save
    out = Path("results/pyrfume")
    out.mkdir(parents=True, exist_ok=True)
    pyrfume_results = {
        "n_molecules": n_mols,
        "n_labels": n_labels,
        "macro_auroc": float(metrics['macro_auroc']),
        "micro_auroc": float(metrics.get('micro_auroc', 0)),
    }
    with open(out / "pyrfume_results.json", "w") as f:
        json.dump(pyrfume_results, f, indent=2)
    print(f"  Saved to {out / 'pyrfume_results.json'}")

    return pyrfume_results


# ============================================================
# Task 3: AROMMA Comparison Framework
# ============================================================

def run_aromma_eval():
    print("\n" + "=" * 70)
    print("TASK 3: AROMMA Comparison Framework")
    print("=" * 70)
    print("  This task provides a consistent evaluation framework.")
    print("  You need to provide AROMMA predictions as a numpy array.")

    ds = OdorDataset()

    # Check if AROMMA predictions exist
    aromma_pred_file = Path("results/aromma/aromma_predictions.npy")
    aromma_label_file = Path("results/aromma/aromma_labels.npy")

    if not aromma_pred_file.exists():
        print(f"\n  AROMMA predictions not found at {aromma_pred_file}")
        print("  To use this evaluation:")
        print("  1. Reproduce AROMMA and generate predictions on GS-LF test set")
        print("  2. Save predictions as numpy array: shape (n_test, 138)")
        print(f"     np.save('{aromma_pred_file}', predictions)")
        print(f"     np.save('{aromma_label_file}', ground_truth)")
        print("  3. Re-run: python run_all_experiments.py --task aromma")

        # Create directory and template
        aromma_pred_file.parent.mkdir(parents=True, exist_ok=True)

        # Save our predictions for comparison
        print("\n  Saving OdorZero predictions for comparison...")
        with open("data/processed/pyg_data.pkl", "rb") as f:
            data_list = pickle.load(f)
        label_embeds_np = np.load("data/processed/label_embeddings.npy")
        label_sim = np.load("data/processed/label_sim_matrix.npy")

        set_seed(42)
        split = get_or_create_split(ds.labels, 42)
        n = len(data_list)
        test_ld = DataLoader([data_list[i] for i in split["test"] if i < n],
                             batch_size=BATCH_SIZE)

        all_labels = list(range(ds.n_labels))
        model = train_model(ds, data_list, label_embeds_np, label_sim,
                            all_labels, data_seed=42)

        seen_embeds_t = torch.tensor(label_embeds_np, dtype=torch.float32).to(DEVICE)
        model.eval()
        ps, ls_ = [], []
        with torch.no_grad():
            for b in test_ld:
                b = b.to(DEVICE)
                ps.append(model.forward_train(b, seen_embeds_t).cpu().numpy())
                ls_.append(b.y.cpu().numpy())

        our_preds = np.vstack(ps)
        test_labels = np.vstack(ls_)

        np.save(aromma_pred_file.parent / "odorzero_predictions.npy", our_preds)
        np.save(aromma_label_file, test_labels)

        our_metrics = compute_metrics(test_labels, our_preds)
        print(f"  OdorZero: macro-AUROC={our_metrics['macro_auroc']:.4f}")

        return {"odorzero": our_metrics}

    else:
        print("  Loading AROMMA predictions...")
        aromma_preds = np.load(aromma_pred_file)
        test_labels = np.load(aromma_label_file)
        our_preds = np.load(aromma_pred_file.parent / "odorzero_predictions.npy")

        print(f"  AROMMA predictions shape: {aromma_preds.shape}")
        print(f"  Test labels shape: {test_labels.shape}")

        aromma_metrics = compute_metrics(test_labels, aromma_preds)
        our_metrics = compute_metrics(test_labels, our_preds)

        print(f"\n  COMPARISON (same test set, same splits):")
        print(f"  {'Method':<20} {'macro-AUROC':<15} {'micro-AUROC':<15} {'macro-AP'}")
        print(f"  {'-'*65}")
        print(f"  {'AROMMA':<20} {aromma_metrics['macro_auroc']:<15.4f} "
              f"{aromma_metrics.get('micro_auroc', 0):<15.4f} "
              f"{aromma_metrics.get('macro_ap', 0):.4f}")
        print(f"  {'OdorZero (Proposed)':<20} {our_metrics['macro_auroc']:<15.4f} "
              f"{our_metrics.get('micro_auroc', 0):<15.4f} "
              f"{our_metrics.get('macro_ap', 0):.4f}")

        results = {
            "aromma": {k: float(v) for k, v in aromma_metrics.items()},
            "odorzero": {k: float(v) for k, v in our_metrics.items()},
        }

        with open(aromma_pred_file.parent / "comparison_results.json", "w") as f:
            json.dump(results, f, indent=2)
        print(f"\n  Saved to {aromma_pred_file.parent / 'comparison_results.json'}")

        return results


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="all",
                        choices=["all", "zs_ablation", "pyrfume", "aromma"],
                        help="Which experiment to run")
    args = parser.parse_args()

    start = time.time()

    if args.task in ("all", "zs_ablation"):
        zs_results = run_zs_ablation()

    if args.task in ("all", "pyrfume"):
        pyrfume_results = run_pyrfume()

    if args.task in ("all", "aromma"):
        aromma_results = run_aromma_eval()

    elapsed = time.time() - start
    print(f"\n{'='*70}")
    print(f"All tasks completed in {elapsed/60:.1f} minutes.")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()