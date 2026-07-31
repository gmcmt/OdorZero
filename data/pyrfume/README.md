# Pyrfume Data

## Overview

This directory contains supplementary olfactory data from the
[Pyrfume](https://pyrfume.org/) project, used for cross-dataset evaluation.

Pyrfume is an open-source collection of olfactory psychophysics datasets
curated by the Mainland Lab. It aggregates data from multiple sources
including GoodScents, Leffingwell, and DREAM Olfaction Challenge.

## Files

| File | Description |
|------|-------------|
| `behavior.csv` | Odor perception ratings (molecules x descriptors) |
| `molecules.csv` | Molecular identifiers and SMILES strings |

## How to Obtain

**Option A -- Automatic download:**

```bash
pip install pyrfume
python scripts/download_pyrfume.py
```

**Option B -- Manual download:**

1. Visit https://pyrfume.org/
2. Navigate to the Leffingwell dataset
3. Download `behavior.csv` and `molecules.csv`
4. Place both files in this directory (`data/pyrfume/`)

## Data Source

- **Primary:** Leffingwell & Associates flavor/fragrance database
- **Fallback:** GoodScents perfumery data
- **Access:** Via the `pyrfume` Python package (Mainland et al.)
- **License:** Please refer to Pyrfume's documentation for data licensing terms.

## Usage in This Project

The Pyrfume data is used for optional cross-dataset generalization experiments.
It is **not** required for the main results reported in the paper.
The primary dataset is GS-LF (see `data/raw/README.md`).

## Citation

If you use Pyrfume data, please cite:

```
@article{castro2022pyrfume,
  title={Pyrfume: A window to the world's olfactory data},
  author={Castro, Jason B and others},
  year={2022}
}
```
