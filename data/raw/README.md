# Primary Dataset: GS-LF

## Overview

The GS-LF (GoodScents + Leffingwell) dataset is the primary benchmark used in this work.
It contains 4,983 molecules annotated with 138 binary odor descriptors.

## Source

Curated by Lee et al. (*Science*, 2023) for the Principal Odor Map (POM) project.
The dataset merges two well-known fragrance databases: GoodScents and Leffingwell.

## Download

```bash
wget https://raw.githubusercontent.com/ARY2260/openpom/main/openpom/data/curated_datasets/curated_GS_LF_merged_4983.csv \
     -O data/raw/curated_GS_LF_merged_4983.csv
```

Place the file as: `data/raw/curated_GS_LF_merged_4983.csv`

## Data Format

| Column | Description |
|--------|-------------|
| `nonStereoSMILES` | Canonical SMILES string (stereochemistry removed) |
| `descriptors` | Semicolon-separated odor descriptor labels |
| Columns 3–140 | Binary (0/1) columns, one per odor descriptor |

## Statistics

- **Molecules:** 4,983 single compounds (no mixtures)
- **Descriptors:** 138 odor categories (binary labels)
- **Label distribution:** Long-tailed (fruity: ~1900, chamomile: ~31)
- **Avg. labels/molecule:** ~4.9

## Citation

```
@article{lee2023principal,
  title={A principal odor map unifies diverse tasks in olfactory perception},
  author={Lee, Brian K. and others},
  journal={Science},
  year={2023}
}
```
