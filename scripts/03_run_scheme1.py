"""
Script 03: Run Scheme 1 — LLM Rule Extraction
==============================================
PURPOSE:
  (1) Call LLM to generate chemical rules for top-40 odor labels
  (2) Convert rules to RDKit feature matrix
  (3) Train XGBoost with LLM features, Morgan+LLM fusion
  (4) Compare against baselines from Script 02

OUTPUT:
  prompts/generated_rules/*.json      — LLM-generated chemical rules
  data/processed/llm_rule_features.npy — Rule feature matrix (4983 x N_rules)
  results/scheme1/*.json               — Experiment results
"""
import sys, json, time
import numpy as np
from pathlib import Path
from tqdm import tqdm
import os
sys.path.insert(0, ".")
from src.data.dataset import OdorDataset
from src.data.splitter import get_or_create_split
from src.models.traditional.sklearn_models import TraditionalBaseline
from src.models.scheme1.rule_extractor import (
    generate_rules_for_label, rules_to_features
)
from src.evaluation.metrics import compute_metrics
from src.utils.seed import set_seed

SEEDS = [42, 123, 456, 789, 1024]
TOP_K_LABELS = 40


# ============================================================
# Step 0: Setup LLM API
# ============================================================

def load_api_key(path: str = "llm_api_key.txt") -> str:
    key = Path(path).read_text().strip()
    assert len(key) > 10, f"API key looks invalid (length={len(key)})"
    return key


def create_llm_caller(api_key: str, model: str = os.environ.get("LLM_MODEL", "gpt-4o-mini")):
    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url=os.environ.get("LLM_API_BASE", "https://api.openai.com/v1"))

    def call_llm(prompt: str) -> str:
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.3,
                    max_tokens=2000,
                )
                return resp.choices[0].message.content
            except Exception as e:
                print(f"  API error (attempt {attempt+1}/3): {e}")
                time.sleep(5)
        return "[]"

    return call_llm


# ============================================================
# Step 1: Generate rules for top-K labels
# ============================================================

def generate_all_rules(ds: OdorDataset, llm_fn, top_k: int = 40):
    freq = ds.label_frequencies()
    top_labels = freq.head(top_k).index.tolist()

    print(f"\nGenerating rules for {len(top_labels)} labels...")
    print(f"Labels: {', '.join(top_labels[:10])}...\n")

    for i, label in enumerate(tqdm(top_labels, desc="Generating rules")):
        out_path = Path("prompts/generated_rules") / f"{label.replace(' ', '_')}_rules.json"
        if out_path.exists():
            print(f"  [{i+1}/{top_k}] {label} — already exists, skipping")
            continue

        label_idx = ds.label_names.index(label)
        pos_idx = np.where(ds.labels[:, label_idx] == 1)[0]
        neg_idx = np.where(ds.labels[:, label_idx] == 0)[0]

        np.random.seed(42)
        pos_sample = ds.smiles[np.random.choice(pos_idx, min(20, len(pos_idx)), replace=False)].tolist()
        neg_sample = ds.smiles[np.random.choice(neg_idx, min(20, len(neg_idx)), replace=False)].tolist()

        generate_rules_for_label(label, pos_sample, neg_sample, llm_fn)
        print(f"  [{i+1}/{top_k}] {label} — done")
        time.sleep(0.5)

    print(f"\nAll rules saved to prompts/generated_rules/")


# ============================================================
# Step 2: Run experiments
# ============================================================

def run_scheme1_experiments(ds: OdorDataset):
    morgan = ds.get_morgan_fps()
    rdkit_d = ds.get_rdkit_descs()
    llm_rules = rules_to_features(ds.smiles)

    print(f"\nFeature dimensions:")
    print(f"  Morgan FP:  {morgan.shape}")
    print(f"  RDKit Desc: {rdkit_d.shape}")
    print(f"  LLM Rules:  {llm_rules.shape}")

    experiments = {
        "llm_rules_xgb":     {"features": llm_rules,                          "classifier": "xgb", "scale": False},
        "llm_rules_rf":      {"features": llm_rules,                          "classifier": "rf",  "scale": False},
        "morgan_llm_xgb":    {"features": np.hstack([morgan, llm_rules]),     "classifier": "xgb", "scale": False},
        "rdkit_llm_xgb":     {"features": np.hstack([rdkit_d, llm_rules]),    "classifier": "xgb", "scale": True},
        "all_features_xgb":  {"features": np.hstack([morgan, rdkit_d, llm_rules]), "classifier": "xgb", "scale": True},
    }

    out_dir = Path("results/scheme1")
    out_dir.mkdir(parents=True, exist_ok=True)

    for exp_name, cfg in experiments.items():
        print(f"\n{'='*60}\n{exp_name}\n{'='*60}")
        results = []
        for seed in SEEDS:
            set_seed(seed)
            split = get_or_create_split(ds.labels, seed)
            X_train = cfg["features"][split["train"]]
            y_train = ds.labels[split["train"]]
            X_test = cfg["features"][split["test"]]
            y_test = ds.labels[split["test"]]

            model = TraditionalBaseline(cfg["classifier"], scale_features=cfg["scale"])
            model.fit(X_train, y_train)
            y_pred = model.predict_proba(X_test)
            m = compute_metrics(y_test, y_pred)
            results.append(m)
            print(f"  seed={seed}  macro-AUROC={m['macro_auroc']:.4f}")

        aurocs = [r["macro_auroc"] for r in results]
        print(f"  MEAN: {np.mean(aurocs):.4f} +/- {np.std(aurocs):.4f}")

        with open(out_dir / f"{exp_name}.json", "w") as f:
            json.dump({"results": results}, f, indent=2)


# ============================================================
# Step 3: Analyze rule quality
# ============================================================

def analyze_rules():
    rules_dir = Path("prompts/generated_rules")
    total_rules = 0
    valid_smarts = 0

    from collections import Counter
    from rdkit import Chem
    confidences = []

    for f in sorted(rules_dir.glob("*_rules.json")):
        with open(f) as fp:
            data = json.load(fp)
        for source in ["literature_rules", "data_rules"]:
            for rule in data.get(source, []):
                total_rules += 1
                smarts = rule.get("smarts")
                if smarts and smarts != "null":
                    try:
                        if Chem.MolFromSmarts(smarts) is not None:
                            valid_smarts += 1
                    except:
                        pass
                confidences.append(rule.get("confidence", "unknown"))

    print(f"\nRule Analysis:")
    print(f"  Total rules: {total_rules}")
    print(f"  Valid SMARTS: {valid_smarts} ({100*valid_smarts/max(total_rules,1):.0f}%)")
    for conf, cnt in Counter(confidences).most_common():
        print(f"  Confidence '{conf}': {cnt}")


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 60)
    print("SCHEME 1: LLM Chemical Knowledge Extraction")
    print("=" * 60)

    ds = OdorDataset()

    # Setup LLM
    api_key = load_api_key("llm_api_key.txt")
    llm_fn = create_llm_caller(api_key)
    print("LLM API connected.\n")

    # Step 1: Generate rules
    print("=" * 60)
    print("Step 1: Generate chemical rules via LLM")
    print("=" * 60)
    generate_all_rules(ds, llm_fn, top_k=TOP_K_LABELS)

    # Step 2: Analyze rules
    print("\n" + "=" * 60)
    print("Step 2: Analyze generated rules")
    print("=" * 60)
    analyze_rules()

    # Step 3: Delete cached features so they regenerate with new rules
    cache = Path("data/processed/llm_rule_features.npy")
    if cache.exists():
        cache.unlink()
        print("\nCleared cached LLM features (will regenerate).")

    # Step 4: Run experiments
    print("\n" + "=" * 60)
    print("Step 3: Run Scheme 1 experiments")
    print("=" * 60)
    run_scheme1_experiments(ds)

    print("\nScheme 1 complete! Results in results/scheme1/")


if __name__ == "__main__":
    main()