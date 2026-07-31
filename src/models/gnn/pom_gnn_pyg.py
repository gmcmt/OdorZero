"""
POM-GNN re-implemented with PyTorch Geometric (no DGL dependency).

Architecture follows Lee et al., Science 2023:
  - MPNN-style message passing on molecular graphs
  - Set2Set readout for graph-level representation
  - Multi-label sigmoid output for 138 odor descriptors
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import NNConv, Set2Set, global_mean_pool
from torch_geometric.data import Data, Batch
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors


# ============================================================
# Molecule Graph Featurizer (SMILES → PyG Data)
# ============================================================

ATOM_FEATURES = {
    'atomic_num': list(range(1, 119)),
    'degree': [0, 1, 2, 3, 4, 5],
    'formal_charge': [-2, -1, 0, 1, 2],
    'num_Hs': [0, 1, 2, 3, 4],
    'hybridization': [
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2,
    ],
}

BOND_FEATURES = {
    'bond_type': [
        Chem.rdchem.BondType.SINGLE,
        Chem.rdchem.BondType.DOUBLE,
        Chem.rdchem.BondType.TRIPLE,
        Chem.rdchem.BondType.AROMATIC,
    ],
}


def one_hot(value, choices):
    encoding = [0] * (len(choices) + 1)
    try:
        idx = choices.index(value)
        encoding[idx] = 1
    except ValueError:
        encoding[-1] = 1
    return encoding


def atom_features(atom):
    features = []
    features += one_hot(atom.GetAtomicNum(), ATOM_FEATURES['atomic_num'])
    features += one_hot(atom.GetTotalDegree(), ATOM_FEATURES['degree'])
    features += one_hot(atom.GetFormalCharge(), ATOM_FEATURES['formal_charge'])
    features += one_hot(atom.GetTotalNumHs(), ATOM_FEATURES['num_Hs'])
    features += one_hot(atom.GetHybridization(), ATOM_FEATURES['hybridization'])
    features += [int(atom.GetIsAromatic())]
    return features


def bond_features(bond):
    features = []
    features += one_hot(bond.GetBondType(), BOND_FEATURES['bond_type'])
    features += [int(bond.GetIsConjugated())]
    features += [int(bond.IsInRing())]
    return features


ATOM_FEAT_DIM = (len(ATOM_FEATURES['atomic_num']) + 1 +
                 len(ATOM_FEATURES['degree']) + 1 +
                 len(ATOM_FEATURES['formal_charge']) + 1 +
                 len(ATOM_FEATURES['num_Hs']) + 1 +
                 len(ATOM_FEATURES['hybridization']) + 1 +
                 1)

BOND_FEAT_DIM = (len(BOND_FEATURES['bond_type']) + 1 +
                 1 + 1)


def smiles_to_pyg(smiles: str, y: np.ndarray = None) -> Data:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    x = []
    for atom in mol.GetAtoms():
        x.append(atom_features(atom))
    x = torch.tensor(x, dtype=torch.float32)

    edge_index = []
    edge_attr = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bf = bond_features(bond)
        edge_index += [[i, j], [j, i]]
        edge_attr += [bf, bf]

    if len(edge_index) == 0:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, BOND_FEAT_DIM), dtype=torch.float32)
    else:
        edge_index = torch.tensor(edge_index, dtype=torch.long).T
        edge_attr = torch.tensor(edge_attr, dtype=torch.float32)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    if y is not None:
        data.y = torch.tensor(y, dtype=torch.float32).unsqueeze(0)
    return data


def featurize_dataset(smiles_list, labels=None):
    data_list = []
    failed = 0
    for i, smi in enumerate(smiles_list):
        y = labels[i] if labels is not None else None
        d = smiles_to_pyg(smi, y)
        if d is not None:
            data_list.append(d)
        else:
            failed += 1
    if failed > 0:
        print(f"  Warning: {failed}/{len(smiles_list)} molecules failed featurization")
    return data_list


# ============================================================
# POM-GNN Model (PyG version)
# ============================================================

class POMPNN(nn.Module):
    def __init__(self, node_in_feats=ATOM_FEAT_DIM, edge_in_feats=BOND_FEAT_DIM,
                 node_out_feats=320, edge_hidden_feats=320,
                 num_step_message_passing=4, num_step_set2set=2,
                 n_tasks=138, dropout=0.1):
        super().__init__()
        self.n_tasks = n_tasks
        self.node_out_feats = node_out_feats

        self.node_proj = nn.Linear(node_in_feats, node_out_feats)

        edge_net = nn.Sequential(
            nn.Linear(edge_in_feats, edge_hidden_feats),
            nn.ReLU(),
            nn.Linear(edge_hidden_feats, node_out_feats * node_out_feats),
        )
        self.conv = NNConv(node_out_feats, node_out_feats, edge_net, aggr='mean')
        self.gru = nn.GRU(node_out_feats, node_out_feats)
        self.num_steps = num_step_message_passing

        self.set2set = Set2Set(node_out_feats, num_step_set2set)

        self.predict = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(2 * node_out_feats, node_out_feats),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(node_out_feats, n_tasks),
        )

    def forward(self, data):
        x, edge_index, edge_attr, batch = (
            data.x, data.edge_index, data.edge_attr, data.batch
        )
        h = F.relu(self.node_proj(x))
        hidden = h.unsqueeze(0)
        for _ in range(self.num_steps):
            m = F.relu(self.conv(h, edge_index, edge_attr))
            h, hidden = self.gru(m.unsqueeze(0), hidden)
            h = h.squeeze(0)
        h_graph = self.set2set(h, batch)
        out = self.predict(h_graph)
        return torch.sigmoid(out)

    def get_mol_embedding(self, data):
        x, edge_index, edge_attr, batch = (
            data.x, data.edge_index, data.edge_attr, data.batch
        )
        h = F.relu(self.node_proj(x))
        hidden = h.unsqueeze(0)
        for _ in range(self.num_steps):
            m = F.relu(self.conv(h, edge_index, edge_attr))
            h, hidden = self.gru(m.unsqueeze(0), hidden)
            h = h.squeeze(0)
        h_graph = self.set2set(h, batch)
        return h_graph


# ============================================================
# Training Utilities
# ============================================================

def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0
    for batch in loader:
        batch = batch.to(device)
        pred = model(batch)
        target = batch.y
        mask = ~torch.isnan(target)
        loss = F.binary_cross_entropy(pred[mask], target[mask])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch.num_graphs
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    for batch in loader:
        batch = batch.to(device)
        pred = model(batch)
        all_preds.append(pred.cpu().numpy())
        all_labels.append(batch.y.cpu().numpy())
    return np.vstack(all_preds), np.vstack(all_labels)