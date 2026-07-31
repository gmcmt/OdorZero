"""Custom losses for Label-Semantic-Aware odor prediction."""
import torch
import torch.nn.functional as F


def label_cooccurrence_loss(pred: torch.Tensor, label_sim: torch.Tensor) -> torch.Tensor:
    """
    Encourage semantically similar labels to produce correlated predictions.
    pred:      (B, K) — predicted probabilities
    label_sim: (K, K) — LLM semantic similarity matrix
    """
    # Predicted co-occurrence: correlation of predictions across batch
    pred_centered = pred - pred.mean(dim=0, keepdim=True)
    pred_cov = pred_centered.T @ pred_centered / (pred.shape[0] - 1)
    pred_std = pred.std(dim=0, keepdim=True) + 1e-8
    pred_corr = pred_cov / (pred_std.T @ pred_std)
    return F.mse_loss(pred_corr, label_sim)


def combined_loss(pred, target, label_sim, lambda1=0.3, lambda2=0.2):
    """
    Combined training objective.
    L = L_bce + lambda1 * L_cooccur + lambda2 * L_align
    """
    # 1. Standard multi-label BCE
    bce = F.binary_cross_entropy(pred, target)
    # 2. Label co-occurrence consistency
    cooccur = label_cooccurrence_loss(pred, label_sim)
    # 3. Alignment loss (contrastive, simplified version)
    # — pull positive labels' embeddings close to mol embedding in pred space
    align = (pred * (1 - target)).sum() / (target.shape[0] * target.shape[1])
    return bce + lambda1 * cooccur + lambda2 * align
