"""
Script 01: Prepare Data
========================
Run once before all experiments. Precomputes molecular features and
generates reproducible train/valid/test splits.

OUTPUT:
  data/processed/morgan_fps.npy      (4983, 2048) binary fingerprints
  data/processed/rdkit_descs.npy     (4983, ~200) physicochemical descriptors
  data/splits/split_seed{42,...}.json  5 stratified split index files
"""

import sys

sys.path.insert(0, ".")

from src.data.dataset import OdorDataset
from src.data.splitter import get_or_create_split

SEEDS = [42, 123, 456, 789, 1024]


def main():
    print("=" * 60)
    print("Step 1: Load dataset")
    print("=" * 60)
    ds = OdorDataset("data/raw/curated_GS_LF_merged_4983.csv")

    print("\n" + "=" * 60)
    print("Step 2: Compute Morgan fingerprints")
    print("=" * 60)
    fps = ds.get_morgan_fps()
    print(f"  Shape: {fps.shape}")

    print("\n" + "=" * 60)
    print("Step 3: Compute RDKit descriptors")
    print("=" * 60)
    descs = ds.get_rdkit_descs()
    print(f"  Shape: {descs.shape}")

    print("\n" + "=" * 60)
    print("Step 4: Create data splits")
    print("=" * 60)
    for seed in SEEDS:
        split = get_or_create_split(ds.labels, seed)
        print(f"  Seed {seed}: train={len(split['train'])}, "
              f"valid={len(split['valid'])}, test={len(split['test'])}")

    print("\n" + "=" * 60)
    print("Step 5: Label statistics")
    print("=" * 60)
    freq = ds.label_frequencies()
    print(f"  Most common:  {freq.index[0]} ({int(freq.iloc[0])} molecules)")
    print(f"  Least common: {freq.index[-1]} ({int(freq.iloc[-1])} molecules)")
    print(f"  Mean labels per molecule: {ds.labels.sum(axis=1).mean():.1f}")

    print("\nData preparation complete!")


if __name__ == "__main__":
    main()
