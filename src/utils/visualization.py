"""Plotting utilities for paper figures."""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def plot_label_frequency(label_names, label_counts, save_path=None):
    """Bar chart of label frequencies (descending)."""
    idx = np.argsort(label_counts)[::-1]
    fig, ax = plt.subplots(figsize=(16, 4))
    ax.bar(range(len(idx)), label_counts[idx], color="#2E75B6")
    ax.set_xlabel("Odor descriptor (sorted by frequency)")
    ax.set_ylabel("Number of molecules")
    ax.set_title("Label frequency distribution (GS-LF, 138 descriptors)")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_similarity_matrix(sim_matrix, label_names, save_path=None):
    """Heatmap of label semantic similarity."""
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(sim_matrix, xticklabels=False, yticklabels=False,
                cmap="RdBu_r", center=0, ax=ax)
    ax.set_title("Label semantic similarity (LLM embeddings)")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_results_comparison(results_dict, metric="macro_auroc", save_path=None):
    """Grouped bar chart comparing methods."""
    methods = list(results_dict.keys())
    means = [np.mean([r[metric] for r in v]) for v in results_dict.values()]
    stds = [np.std([r[metric] for r in v]) for v in results_dict.values()]

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#CCCCCC"] * len(methods)
    for i, m in enumerate(methods):
        if "Proposed" in m:
            colors[i] = "#2E75B6"
    ax.barh(methods, means, xerr=stds, color=colors, edgecolor="white")
    ax.set_xlabel(metric.replace("_", "-"))
    ax.set_title(f"Method comparison ({metric})")
    ax.invert_yaxis()
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
