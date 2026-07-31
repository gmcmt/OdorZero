"""
Scheme 2 — Label Encoder: generates semantic embeddings for odor descriptors.

Pipeline:
  1. LLM generates detailed text description for each label
  2. Sentence-transformer encodes descriptions → initial embeddings
  3. Label GNN propagates info across semantically similar labels
"""
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path


# ============================================================
# Step 1: Generate label descriptions via LLM
# ============================================================

LABEL_DESC_PROMPT = """You are a fragrance chemist and sensory scientist.
Describe the odor quality "{label}" in exactly 2-3 sentences.
Include: (1) the sensory experience, (2) common natural sources,
(3) related chemical structures or functional groups.
Return ONLY the description text, no other formatting."""


def generate_label_descriptions(label_names, llm_fn,
                                 cache_path="data/processed/label_descriptions.json"):
    """Generate detailed text descriptions for all odor labels."""
    if Path(cache_path).exists():
        with open(cache_path) as f:
            return json.load(f)

    descriptions = {}
    for label in label_names:
        prompt = LABEL_DESC_PROMPT.format(label=label)
        descriptions[label] = llm_fn(prompt)

    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(descriptions, f, indent=2)
    return descriptions


# ============================================================
# Step 2: Encode descriptions → embedding vectors
# ============================================================

def compute_label_embeddings(descriptions: dict, model_name="all-MiniLM-L6-v2",
                              cache_path="data/processed/label_embeddings.npy"):
    """Encode label descriptions with a sentence-transformer."""
    if Path(cache_path).exists():
        return np.load(cache_path)

    from sentence_transformers import SentenceTransformer
    encoder = SentenceTransformer(model_name)
    texts = [descriptions[label] for label in sorted(descriptions)]
    embeddings = encoder.encode(texts, show_progress_bar=True)

    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, embeddings)
    return embeddings  # (K, embed_dim)


def compute_label_similarity(embeddings: np.ndarray,
                              cache_path="data/processed/label_sim_matrix.npy"):
    """Cosine similarity matrix between label embeddings."""
    if Path(cache_path).exists():
        return np.load(cache_path)
    from sklearn.metrics.pairwise import cosine_similarity
    sim = cosine_similarity(embeddings)
    np.save(cache_path, sim)
    return sim


# ============================================================
# Step 3: Label GNN — propagate info across similar labels
# ============================================================

class LabelGNN(nn.Module):
    """
    2-layer GCN over the label graph.
    Nodes = odor descriptors, edges = semantic similarity > threshold.
    """
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        x:   (K, in_dim)  initial label embeddings
        adj: (K, K)        normalised adjacency (from similarity matrix)
        Returns: (K, out_dim) enhanced label embeddings
        """
        # Layer 1
        x = adj @ self.fc1(x)
        x = F.relu(x)
        x = F.dropout(x, p=0.1, training=self.training)
        # Layer 2
        x = adj @ self.fc2(x)
        return x  # (K, out_dim)


def build_label_adj(sim_matrix: np.ndarray, threshold: float = 0.5) -> torch.Tensor:
    """Build normalised adjacency from similarity matrix."""
    adj = (sim_matrix > threshold).astype(np.float32)
    np.fill_diagonal(adj, 1.0)  # self-loops
    # Symmetric normalisation: D^{-1/2} A D^{-1/2}
    deg = adj.sum(axis=1)
    deg_inv_sqrt = np.power(deg, -0.5)
    deg_inv_sqrt[np.isinf(deg_inv_sqrt)] = 0.0
    D = np.diag(deg_inv_sqrt)
    adj_norm = D @ adj @ D
    return torch.tensor(adj_norm, dtype=torch.float32)
