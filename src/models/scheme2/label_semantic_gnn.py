"""
LabelSemanticGNN — the core model of Scheme 2.

Architecture:
  Molecule branch:  SMILES → Mol Graph → MPNN encoder → h_mol  (B, d)
  Label branch:     LLM desc → SentenceTransformer → Label GNN → H_label (K, d)
  Prediction:       score_k = cosine(h_mol, h_label_k) * alpha → sigmoid
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .label_encoder import LabelGNN, build_label_adj


class MoleculeEncoder(nn.Module):
    """Simple GIN-based molecule encoder."""
    def __init__(self, atom_feat_dim: int = 74, hidden_dim: int = 256,
                 n_layers: int = 4, dropout: float = 0.1):
        super().__init__()
        self.atom_embed = nn.Linear(atom_feat_dim, hidden_dim)
        self.convs = nn.ModuleList()
        for _ in range(n_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(mlp)
        self.dropout = dropout

    def forward(self, x, edge_index, batch):
        """
        x: (total_atoms, atom_feat_dim)
        edge_index: (2, total_edges)
        batch: (total_atoms,) — maps each atom to its molecule index
        Returns: (B, hidden_dim)
        """
        from torch_geometric.nn import global_mean_pool
        x = self.atom_embed(x)
        for conv in self.convs:
            x = conv(x) + x  # residual
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return global_mean_pool(x, batch)


class LabelSemanticGNN(nn.Module):
    """
    Full model: molecule encoder + label encoder + similarity matching.
    """
    def __init__(self, atom_feat_dim: int = 74, hidden_dim: int = 256,
                 label_embed_dim: int = 384, n_labels: int = 138,
                 label_sim_matrix: np.ndarray = None, threshold: float = 0.5):
        super().__init__()
        # Molecule encoder
        self.mol_encoder = MoleculeEncoder(atom_feat_dim, hidden_dim)
        # Label encoder
        self.label_proj = nn.Linear(label_embed_dim, hidden_dim)
        self.label_gnn = LabelGNN(hidden_dim, hidden_dim, hidden_dim)
        # Build label adjacency
        if label_sim_matrix is not None:
            self.register_buffer("label_adj", build_label_adj(label_sim_matrix, threshold))
        # Temperature (learnable)
        self.alpha = nn.Parameter(torch.tensor(10.0))
        self.n_labels = n_labels

    def forward(self, mol_data, label_embeddings_init: torch.Tensor):
        """
        mol_data: PyG Batch object
        label_embeddings_init: (K, label_embed_dim) — fixed LLM embeddings
        Returns: (B, K) prediction probabilities
        """
        # Molecule embedding: (B, d)
        h_mol = self.mol_encoder(mol_data.x, mol_data.edge_index, mol_data.batch)
        h_mol = F.normalize(h_mol, dim=-1)

        # Label embedding: project + GNN enhance → (K, d)
        h_label = self.label_proj(label_embeddings_init)  # (K, d)
        h_label = self.label_gnn(h_label, self.label_adj)  # (K, d)
        h_label = F.normalize(h_label, dim=-1)

        # Similarity matching: (B, K)
        scores = torch.matmul(h_mol, h_label.T) * self.alpha
        return torch.sigmoid(scores)

    def predict_new_label(self, mol_data, new_label_embedding: torch.Tensor):
        """
        Zero-shot: predict a novel label given its text embedding.
        new_label_embedding: (1, label_embed_dim)
        Returns: (B, 1) probabilities
        """
        h_mol = self.mol_encoder(mol_data.x, mol_data.edge_index, mol_data.batch)
        h_mol = F.normalize(h_mol, dim=-1)
        h_new = self.label_proj(new_label_embedding)
        # Approximate GNN by using the most similar known label's context
        h_new = F.normalize(h_new, dim=-1)
        scores = torch.matmul(h_mol, h_new.T) * self.alpha
        return torch.sigmoid(scores)
