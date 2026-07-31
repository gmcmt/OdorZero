"""
Unified evaluation — every method's output passes through these same functions.
"""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def compute_metrics(y_true: np.ndarray, y_pred_prob: np.ndarray) -> dict:
    """
    Args:
        y_true:      (N, K) binary ground truth
        y_pred_prob: (N, K) predicted probabilities
    Returns:
        dict with macro_auroc, micro_auroc, macro_auprc
    """
    K = y_true.shape[1]

    # --- macro-AUROC (primary metric, consistent with POM & AROMMA) ---
    per_label_auroc = []
    for k in range(K):
        if y_true[:, k].sum() == 0 or y_true[:, k].sum() == len(y_true):
            continue  # skip labels with no positive or no negative in this fold
        per_label_auroc.append(roc_auc_score(y_true[:, k], y_pred_prob[:, k]))

    # --- micro-AUROC ---
    micro_auroc = roc_auc_score(y_true.ravel(), y_pred_prob.ravel())

    # --- macro-AUPRC ---
    per_label_auprc = []
    for k in range(K):
        if y_true[:, k].sum() == 0:
            continue
        per_label_auprc.append(average_precision_score(y_true[:, k], y_pred_prob[:, k]))

    return {
        "macro_auroc": float(np.mean(per_label_auroc)),
        "micro_auroc": float(micro_auroc),
        "macro_auprc": float(np.mean(per_label_auprc)),
        "n_valid_labels": len(per_label_auroc),
    }


def compute_zeroshot_metrics(y_true, y_pred_prob, seen_idx, unseen_idx) -> dict:
    """Separate evaluation for seen and unseen labels."""
    seen_metrics = compute_metrics(y_true[:, seen_idx], y_pred_prob[:, seen_idx])
    unseen_metrics = compute_metrics(y_true[:, unseen_idx], y_pred_prob[:, unseen_idx])
    s = seen_metrics["macro_auroc"]
    u = unseen_metrics["macro_auroc"]
    hm = 2 * s * u / (s + u) if (s + u) > 0 else 0.0
    return {
        "seen_auroc": s,
        "unseen_auroc": u,
        "harmonic_mean": hm,
    }
