"""
Script 04: Generate Label Semantic Embeddings
===============================================
Multi-angle LLM descriptions per label, encoded via sentence-transformer.
Final embedding = mean of 3 angle embeddings for robustness.

OUTPUT:
  data/processed/label_descriptions_v2.json
  data/processed/label_embeddings.npy
  data/processed/label_sim_matrix.npy
"""
import sys, os, json, time, re
import numpy as np
from pathlib import Path

sys.path.insert(0, ".")
from src.data.dataset import OdorDataset


# ============================================================
# LLM API setup
# ============================================================

def load_api_key(path="llm_api_key.txt"):
    return Path(path).read_text().strip()


def create_llm_caller(api_key, model=os.environ.get("LLM_MODEL", "gpt-4o-mini")):
    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url=os.environ.get("LLM_API_BASE", "https://api.openai.com/v1"))

    def call_llm(prompt):
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.4,
                    max_tokens=300,
                )
                return resp.choices[0].message.content
            except Exception as e:
                print(f"  API error (attempt {attempt+1}/3): {e}")
                time.sleep(5)
        return ""
    return call_llm


# ============================================================
# Three differentiated prompts per label
# ============================================================

PROMPT_SENSORY = """For the odor descriptor "{label}", list ONLY the key sensory keywords.
Format: comma-separated single words or short phrases, nothing else.
Example for "citrus": sharp, tangy, zesty, bright, fresh peel, acidic, sparkling, lemon-like
Now do "{label}":"""

PROMPT_CHEMISTRY = """For the odor descriptor "{label}", list ONLY the key chemistry keywords.
Include: functional groups, molecular features, example molecules.
Format: comma-separated, nothing else.
Example for "citrus": terpenes, limonene, linalool, aldehyde C-10, citral, monoterpene hydrocarbon
Now do "{label}":"""

PROMPT_CONTRAST = """For the odor descriptor "{label}", describe what makes it DIFFERENT from other odors.
List: (1) what it IS (3-5 keywords), (2) what it is NOT (3-5 keywords), (3) most similar odors (2-3).
Format example for "citrus":
IS: bright, acidic, fresh, zesty, peel-like
NOT: heavy, sweet, floral, woody, animalic
SIMILAR: lemon, orange, fruity
Now do "{label}":"""


def generate_all_descriptions(label_names, llm_fn):
    """Generate 3-angle descriptions for each label."""
    descriptions = {}

    for i, label in enumerate(label_names):
        if label in descriptions:
            continue

        sensory = llm_fn(PROMPT_SENSORY.format(label=label))
        time.sleep(0.3)
        chemistry = llm_fn(PROMPT_CHEMISTRY.format(label=label))
        time.sleep(0.3)
        contrast = llm_fn(PROMPT_CONTRAST.format(label=label))
        time.sleep(0.3)

        descriptions[label] = {
            "sensory": sensory.strip(),
            "chemistry": chemistry.strip(),
            "contrast": contrast.strip(),
        }

        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{len(label_names)}] done")

    return descriptions


# ============================================================
# Encoding strategy: keyword-focused, multi-angle mean
# ============================================================

def encode_labels_v2(descriptions, label_names, model_name="all-MiniLM-L6-v2"):
    """
    For each label, encode 3 angles separately, then average.
    Also prepend label name to each angle for grounding.
    """
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)

    all_embeddings = []

    for label in label_names:
        desc = descriptions.get(label, {})

        # Build 3 texts to encode
        sensory_text = f"{label} odor: {desc.get('sensory', label)}"
        chemistry_text = f"{label} chemistry: {desc.get('chemistry', label)}"
        contrast_text = f"{label} identity: {desc.get('contrast', label)}"

        # Encode all 3
        embs = model.encode([sensory_text, chemistry_text, contrast_text])

        # Average → single embedding for this label
        avg_emb = embs.mean(axis=0)
        avg_emb = avg_emb / np.linalg.norm(avg_emb)  # normalize
        all_embeddings.append(avg_emb)

    return np.array(all_embeddings)


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 60)
    print("SCRIPT 04v2: Improved Label Embeddings")
    print("=" * 60)

    ds = OdorDataset()

    # ---- Step 1: Generate descriptions ----
    desc_path = "data/processed/label_descriptions_v2.json"
    if Path(desc_path).exists():
        print("  Loading existing v2 descriptions...")
        with open(desc_path, encoding="utf-8") as f:
            descriptions = json.load(f)
        # Check if all labels are covered
        missing = [l for l in ds.label_names if l not in descriptions]
        if missing:
            print(f"  {len(missing)} labels missing, regenerating those...")
            api_key = load_api_key()
            llm_fn = create_llm_caller(api_key)
            for label in missing:
                sensory = llm_fn(PROMPT_SENSORY.format(label=label))
                time.sleep(0.3)
                chemistry = llm_fn(PROMPT_CHEMISTRY.format(label=label))
                time.sleep(0.3)
                contrast = llm_fn(PROMPT_CONTRAST.format(label=label))
                time.sleep(0.3)
                descriptions[label] = {
                    "sensory": sensory.strip(),
                    "chemistry": chemistry.strip(),
                    "contrast": contrast.strip(),
                }
            with open(desc_path, "w", encoding="utf-8") as f:
                json.dump(descriptions, f, indent=2, ensure_ascii=False)
    else:
        api_key = load_api_key()
        llm_fn = create_llm_caller(api_key)
        print(f"  Generating 3-angle descriptions for {len(ds.label_names)} labels...")
        descriptions = generate_all_descriptions(ds.label_names, llm_fn)
        Path(desc_path).parent.mkdir(parents=True, exist_ok=True)
        with open(desc_path, "w", encoding="utf-8") as f:
            json.dump(descriptions, f, indent=2, ensure_ascii=False)
        print(f"  Saved to {desc_path}")

    # Show examples
    print("\n  Sample descriptions:")
    for label in ["fruity", "smoky", "metallic"]:
        if label in descriptions:
            d = descriptions[label]
            print(f"\n    [{label}]")
            print(f"      Sensory:   {d.get('sensory', '')[:80]}...")
            print(f"      Chemistry: {d.get('chemistry', '')[:80]}...")
            print(f"      Contrast:  {d.get('contrast', '')[:80]}...")

    # ---- Step 2: Encode ----
    print("\n" + "=" * 60)
    print("Step 2: Encode with multi-angle averaging")
    print("=" * 60)

    embeddings = encode_labels_v2(descriptions, ds.label_names)
    print(f"  Embedding shape: {embeddings.shape}")

    # Save (overwrite v1 — v1 is already backed up)
    np.save("data/processed/label_embeddings.npy", embeddings)
    print("  Saved label_embeddings.npy")

    # ---- Step 3: Compute similarity ----
    print("\n" + "=" * 60)
    print("Step 3: Compute similarity matrix")
    print("=" * 60)

    sim_matrix = np.dot(embeddings, embeddings.T)
    np.save("data/processed/label_sim_matrix.npy", sim_matrix)
    print(f"  Similarity matrix: {sim_matrix.shape}")

    mask = ~np.eye(len(sim_matrix), dtype=bool)
    print(f"  Mean similarity: {sim_matrix[mask].mean():.3f}  (v1 was 0.548)")
    print(f"  Max off-diagonal: {(sim_matrix - np.eye(len(sim_matrix))).max():.3f}")

    # ---- Step 4: Validate embeddings ----
    print("\n" + "=" * 60)
    print("Step 4: Compare v1 vs v2")
    print("=" * 60)

    v1_path = "data/processed/label_embed_v1/label_embeddings.npy"
    if Path(v1_path).exists():
        emb_v1 = np.load(v1_path)
        sim_v1 = np.dot(emb_v1, emb_v1.T)
        mask = ~np.eye(len(sim_v1), dtype=bool)
        print(f"  v1 mean similarity: {sim_v1[mask].mean():.3f}")
        print(f"  v2 mean similarity: {sim_matrix[mask].mean():.3f}")

        # Correlation between v1 and v2 similarity matrices
        corr = np.corrcoef(sim_v1[mask].ravel(), sim_matrix[mask].ravel())[0, 1]
        print(f"  v1-v2 similarity correlation: r = {corr:.3f}")

    # ---- Step 5: Compare with data co-occurrence ----
    cooccur = ds.label_cooccurrence()
    corr_v2 = np.corrcoef(sim_matrix[mask].ravel(), cooccur[mask].ravel())[0, 1]
    print(f"\n  LLM semantic vs data co-occurrence:")

    v1_sim_path = "data/processed/label_embed_v1/label_sim_matrix.npy"
    if Path(v1_sim_path).exists():
        sim_v1 = np.load(v1_sim_path)
        corr_v1 = np.corrcoef(sim_v1[mask].ravel(), cooccur[mask].ravel())[0, 1]
        print(f"    v1: r = {corr_v1:.3f}")
    print(f"    v2: r = {corr_v2:.3f}")

    # ---- Step 6: Top/bottom pairs ----
    print("\n" + "=" * 60)
    print("Step 5: Most/least similar pairs (v2)")
    print("=" * 60)

    sim_nodiag = sim_matrix.copy()
    np.fill_diagonal(sim_nodiag, 0)
    top_pairs = []
    for _ in range(10):
        i, j = np.unravel_index(sim_nodiag.argmax(), sim_nodiag.shape)
        top_pairs.append((ds.label_names[i], ds.label_names[j], sim_nodiag[i, j]))
        sim_nodiag[i, j] = 0; sim_nodiag[j, i] = 0

    print("  Top-10 most similar:")
    for a, b, s in top_pairs:
        print(f"    {a:20s} <-> {b:20s}  sim={s:.3f}")

    sim_full = sim_matrix.copy()
    np.fill_diagonal(sim_full, 1)
    bottom_pairs = []
    for _ in range(5):
        i, j = np.unravel_index(sim_full.argmin(), sim_full.shape)
        bottom_pairs.append((ds.label_names[i], ds.label_names[j], sim_full[i, j]))
        sim_full[i, j] = 1; sim_full[j, i] = 1

    print("\n  Top-5 least similar:")
    for a, b, s in bottom_pairs:
        print(f"    {a:20s} <-> {b:20s}  sim={s:.3f}")

    # Edge counts
    print("\n  Label graph edges at different thresholds:")
    for threshold in [0.3, 0.4, 0.5, 0.6, 0.7]:
        n_edges = (sim_matrix > threshold).sum() - len(sim_matrix)
        total = len(sim_matrix) * (len(sim_matrix) - 1)
        print(f"    sim > {threshold}: {n_edges//2} edges ({n_edges/total*100:.1f}%)")

    print("\n04v2 complete!")
    print("Now re-run your best v05 variant to use the new embeddings.")


if __name__ == "__main__":
    main()