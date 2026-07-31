"""
Script 08: Generate Paper Tables
==================================
PURPOSE: Read all results and produce formatted comparison tables.
OUTPUT:  results/tables/table1.txt, table2.txt, table3.txt
"""
import sys, json
import numpy as np
from pathlib import Path

sys.path.insert(0, ".")


def load_results(path):
    if not Path(path).exists():
        return None
    with open(path) as f:
        return json.load(f)


def fmt(results, key="macro_auroc"):
    """Format mean ± std from results list."""
    if results is None:
        return "—"
    vals = [r[key] for r in results if key in r]
    if not vals:
        return "—"
    return f"{np.mean(vals):.4f} ± {np.std(vals):.4f}"


def main():
    out_dir = Path("results/tables")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ============================================================
    # Table 1: Main comparison
    # ============================================================
    print("=" * 80)
    print("TABLE 1: Standard Odor Prediction (GS-LF, 4983 mol × 138 labels)")
    print("=" * 80)

    rows = [
        ("Morgan FP + RF", "baselines/morgan_rf.json"),
        ("Morgan FP + XGBoost", "baselines/morgan_xgb.json"),
        ("RDKit Desc + XGBoost", "baselines/rdkit_xgb.json"),
        ("POM-GNN (PyG)", "baselines/pom_gnn.json"),
        ("LLM Rules + XGBoost", "scheme1/llm_rules_xgb.json"),
        ("Morgan + LLM + XGBoost", "scheme1/morgan_llm_xgb.json"),
        ("RDKit + LLM + XGBoost", "scheme1/rdkit_llm_xgb.json"),
        ("All Features + XGBoost", "scheme1/all_features_xgb.json"),
        ("OdorZero (Proposed)", "scheme2/scheme2_results.json"),
    ]

    header = f"{'Method':<30} {'macro-AUROC':<18} {'micro-AUROC':<18} {'macro-AUPRC':<18}"
    print(header)
    print("-" * len(header))

    lines = [header, "-" * len(header)]
    for name, path in rows:
        data = load_results(f"results/{path}")
        res = data["results"] if data else None
        line = f"{name:<30} {fmt(res, 'macro_auroc'):<18} {fmt(res, 'micro_auroc'):<18} {fmt(res, 'macro_auprc'):<18}"
        print(line)
        lines.append(line)

    with open(out_dir / "table1.txt", "w") as f:
        f.write("\n".join(lines))

    # ============================================================
    # Table 2: Zero-shot
    # ============================================================
    print(f"\n{'='*80}")
    print("TABLE 2: Zero-Shot Odor Prediction")
    print("=" * 80)

    header2 = f"{'Setting':<25} {'Seen AUROC':<15} {'Unseen AUROC':<15} {'Harmonic Mean':<15}"
    print(header2)
    print("-" * len(header2))
    lines2 = [header2, "-" * len(header2)]

    for setting in ["random", "semantic_related", "semantic_independent"]:
        data = load_results(f"results/zeroshot/zeroshot_{setting}.json")
        if data:
            res = data["results"]
            seen = np.mean([r["seen_auroc"] for r in res])
            unseen = np.mean([r["unseen_auroc"] for r in res])
            hm = np.mean([r["harmonic_mean"] for r in res])
            line = f"{setting:<25} {seen:.4f}          {unseen:.4f}          {hm:.4f}"
        else:
            line = f"{setting:<25} —              —              —"
        print(line)
        lines2.append(line)

    # Add baselines (all N/A for unseen)
    print("\nBaseline methods: Unseen AUROC = N/A (cannot predict novel labels)")

    with open(out_dir / "table2.txt", "w") as f:
        f.write("\n".join(lines2))

    # ============================================================
    # Table 3: Ablations
    # ============================================================
    print(f"\n{'='*80}")
    print("TABLE 3: Ablation Study")
    print("=" * 80)

    abl_data = load_results("results/ablations/ablations.json")
    header3 = f"{'Variant':<25} {'macro-AUROC':<18}"
    print(header3)
    print("-" * len(header3))
    lines3 = [header3, "-" * len(header3)]

    if abl_data:
        for name, res in abl_data.items():
            aurocs = [r["macro_auroc"] for r in res]
            line = f"{name:<25} {np.mean(aurocs):.4f} ± {np.std(aurocs):.4f}"
            print(line)
            lines3.append(line)

    with open(out_dir / "table3.txt", "w") as f:
        f.write("\n".join(lines3))

    print(f"\nTables saved to {out_dir}/")


if __name__ == "__main__":
    main()