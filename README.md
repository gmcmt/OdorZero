# OdorZero: Open-Vocabulary Molecular-Language Alignment for Zero-Shot Olfactory Perception Prediction

## Overview

OdorZero is the first open-vocabulary framework for molecular-language olfactory alignment.
It learns a shared embedding space where molecular graph representations and
LLM-generated odor descriptions are aligned, enabling prediction of odor categories
that were never seen during training (zero-shot prediction).

**Key idea:** Predicting how a molecule smells is inherently a cross-modal problem—
mapping molecular graphs to natural-language descriptions—analogous to how CLIP maps
images to text.

```
CLIP:     Image    --> Image Encoder  --> Shared Space <-- Text Encoder  <-- Text
OdorZero:  Molecule --> Mol Encoder    --> Shared Space <-- Label Encoder <-- Odor Description
```

## Highlights

- **Open-vocabulary prediction:** Unlike prior methods that are limited to a fixed set
  of odor categories, OdorZero can predict any odor described in natural language.
- **Zero-shot capability:** Achieves 0.752 AUROC on 38 completely unseen categories
  (a setting no prior method supports).
- **State-of-the-art on standard prediction:** 0.874 macro-AUROC on 138 descriptors,
  surpassing all baselines.
- **Two complementary LLM integration strategies:**
  - Scheme 1: LLM as chemical knowledge extractor (SMARTS rules)
  - Scheme 2: LLM as label semantic encoder (shared embedding space)

## Architecture

OdorZero uses a hybrid dual-path architecture:

- **Path A (Direct Classification):** Molecular features → MLP → K-dimensional logits.
  Strong for known labels; cannot handle unseen categories.
- **Path B (Semantic Matching):** Cosine similarity between molecular embeddings and
  label embeddings (enhanced by a GATv2 label graph). Enables zero-shot prediction
  for any textual odor description.
- **Gated Fusion:** A learnable gate balances Path A and Path B during standard prediction.
  At zero-shot inference, only Path B is used.

### Training Strategy

A two-stage training procedure prevents Path A from suppressing Path B:

1. **Stage 1 (60 epochs):** Freeze Path A; train only the semantic matching path.
2. **Stage 2 (100 epochs):** Unfreeze all; apply 30% path-level dropout on Path A
   and cap the gate at 0.6 to preserve Path B's transferability.

## Repository Structure

```
OdorZero/
├── README.md
├── configs/
│   └── base.yaml                        # Global experiment configuration
├── data/
│   ├── raw/                             # Place GS-LF CSV here (see data/raw/README.md)
│   ├── pyrfume/                         # Optional: Pyrfume data for cross-dataset eval
│   ├── processed/                       # Auto-generated cached features
│   └── splits/                          # Auto-generated train/valid/test splits
├── prompts/
│   ├── knowledge_synthesis.txt          # LLM prompt template (Scheme 1, literature)
│   ├── data_inference.txt               # LLM prompt template (Scheme 1, data-driven)
│   ├── label_description.txt            # LLM prompt template (Scheme 2, label encoding)
│   └── generated_rules/                 # Auto-generated LLM chemical rules
├── scripts/
│   ├── 01_prepare_data.py               # Data preprocessing and splits
│   ├── 02_run_baselines.py              # Traditional ML baselines (Morgan/RDKit + RF/XGBoost)
│   ├── 02b_run_pom_gnn.py              # POM-GNN baseline (PyG re-implementation)
│   ├── 03_run_scheme1.py                # Scheme 1: LLM chemical rule extraction
│   ├── 04_generate_label_embeddings.py  # Generate tri-perspective label embeddings
│   ├── 05_run_scheme2.py                # Scheme 2: Train hybrid label-semantic model
│   ├── 06_eval_zeroshot.py              # Zero-shot evaluation (GATv2, configurable GNN)
│   ├── 08_generate_tables.py            # Format results as paper tables
│   ├── download_pyrfume.py              # Download Pyrfume data
│   └── run_all_experiments.py           # Consolidated runner for supplementary experiments
├── src/
│   ├── data/
│   │   ├── dataset.py                   # Unified dataset loading (OdorDataset)
│   │   └── splitter.py                  # Iterative stratified splitting
│   ├── models/
│   │   ├── gnn/
│   │   │   └── pom_gnn_pyg.py           # MPNN molecular encoder + featurizer
│   │   ├── scheme1/
│   │   │   └── rule_extractor.py        # LLM rule generation and feature extraction
│   │   ├── scheme2/
│   │   │   ├── label_encoder.py         # Label embedding + Label GNN
│   │   │   ├── label_semantic_gnn.py    # Full Scheme 2 model
│   │   │   └── losses.py               # Custom loss functions
│   │   └── traditional/
│   │       └── sklearn_models.py        # RF/XGBoost baseline wrapper
│   ├── evaluation/
│   │   └── metrics.py                   # AUROC, AUPRC, zero-shot metrics
│   └── utils/
│       ├── seed.py                      # Reproducibility utilities
│       ├── logger.py                    # Logging utilities
│       └── visualization.py             # Plotting utilities
└── results/                             # Auto-generated experiment results
```

## Setup

### Requirements

- Python 3.10+
- PyTorch (with CUDA support recommended)
- PyTorch Geometric
- RDKit
- scikit-learn, XGBoost
- sentence-transformers
- OpenAI-compatible API client (for LLM calls)

### Installation

```bash
conda create -n odorzero python=3.10
conda activate odorzero

# PyTorch (adjust for your CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# PyTorch Geometric
pip install torch-geometric

# Other dependencies
pip install rdkit-pypi scikit-learn xgboost sentence-transformers openai
pip install matplotlib seaborn tqdm pyyaml
```

### Data Setup

```bash
# Download the GS-LF dataset
wget https://raw.githubusercontent.com/ARY2260/openpom/main/openpom/data/curated_datasets/curated_GS_LF_merged_4983.csv \
     -O data/raw/curated_GS_LF_merged_4983.csv

# (Optional) Download Pyrfume data for cross-dataset evaluation
pip install pyrfume
python scripts/download_pyrfume.py
```

### LLM API Setup

Scripts 03 and 04 require access to a large language model via an
OpenAI-compatible API. Set the following environment variables:

```bash
export LLM_API_BASE="https://api.openai.com/v1"   # or any compatible endpoint
export LLM_MODEL="gpt-4o-mini"                     # or any instruction-tuned model
echo "your-api-key-here" > llm_api_key.txt
```

## Reproducing Results

Run scripts in numerical order. Each script is idempotent and caches
its outputs for subsequent scripts.

```bash
# Step 1: Preprocess data and create splits
python scripts/01_prepare_data.py

# Step 2: Run traditional baselines (Table 1, rows 1-3)
python scripts/02_run_baselines.py

# Step 2b: Run POM-GNN baseline (Table 1, row 4)
python scripts/02b_run_pom_gnn.py

# Step 3: Scheme 1 — LLM rule extraction (Table 1, rows 5-6)
python scripts/03_run_scheme1.py

# Step 4: Generate label embeddings for Scheme 2
python scripts/04_generate_label_embeddings.py

# Step 5: Train OdorZero (Table 1, last row)
python scripts/05_run_scheme2.py

# Step 6: Zero-shot evaluation (Table 2-3)
python scripts/06_eval_zeroshot.py --gnn gatv2 --topk 3

# Generate formatted result tables
python scripts/08_generate_tables.py
```

## Key Results

### Standard Prediction (138 labels, 5 seeds)

| Method | macro-AUROC |
|--------|:-----------:|
| Morgan FP + XGBoost | 0.833 |
| RDKit Desc + XGBoost | 0.856 |
| All Features + XGBoost | 0.860 |
| **OdorZero (Proposed)** | **0.874** |

### Zero-Shot Prediction (100 seen / 38 unseen)

| Method | Seen AUROC | Unseen AUROC | HM |
|--------|:----------:|:------------:|:--:|
| All baselines | 0.83-0.86 | N/A | N/A |
| **OdorZero (GATv2, K=3)** | **0.864** | **0.752** | **0.804** |

## License

This code is released for academic research purposes.

## Acknowledgments

- GS-LF dataset: Lee et al., *Science* (2023)
- Pyrfume project: Castro et al. (2022)
- POM-GNN architecture adapted from OpenPOM (ARY2260/openpom)
