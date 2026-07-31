"""
Scheme 1: LLM Chemical Knowledge Extraction for Odor Prediction.

Two-stage process:
  Stage A — Prompt LLM to synthesize rules from literature knowledge
  Stage B — Prompt LLM to infer rules from positive/negative molecule examples

Output: JSON rule files in prompts/generated_rules/
"""
import json
import numpy as np
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import Fragments


# ============================================================
# Stage 1: Rule Generation (call LLM API)
# ============================================================

PROMPT_A_TEMPLATE = """You are an experienced fragrance chemist with 30 years of expertise.
For the odor category "{odor}", provide exactly 5 chemical rules that help predict
whether a molecule has this odor. Return ONLY a JSON array. Each rule:
{{
  "rule_id": <int>,
  "description": "<human-readable rule>",
  "smarts": "<RDKit SMARTS pattern or null>",
  "property": "<RDKit descriptor name or null>",
  "threshold": "<e.g. '> 100' or null>",
  "confidence": "high|medium|low"
}}"""

PROMPT_B_TEMPLATE = """You are an experienced fragrance chemist.
Below are molecules WITH the "{odor}" odor:
{positive_smiles}

Below are molecules WITHOUT the "{odor}" odor:
{negative_smiles}

Analyse structural differences and generate 5 discriminative rules.
Return ONLY a JSON array with the same format as before."""


def generate_rules_for_label(label_name, positive_smiles, negative_smiles,
                              llm_fn, output_dir="prompts/generated_rules"):
    """
    Generate rules for one odor label using both prompts.
    llm_fn: callable(prompt) -> str (the LLM response text)
    """
    # Prompt A: literature knowledge
    prompt_a = PROMPT_A_TEMPLATE.format(odor=label_name)
    resp_a = llm_fn(prompt_a)

    # Prompt B: data-driven inference
    pos_str = "\n".join(positive_smiles[:20])
    neg_str = "\n".join(negative_smiles[:20])
    prompt_b = PROMPT_B_TEMPLATE.format(
        odor=label_name, positive_smiles=pos_str, negative_smiles=neg_str
    )
    resp_b = llm_fn(prompt_b)

    # Parse and save
    rules = {"label": label_name, "literature_rules": _parse_json(resp_a),
             "data_rules": _parse_json(resp_b)}
    out_path = Path(output_dir) / f"{label_name.replace(' ', '_')}_rules.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(rules, f, indent=2)
    return rules


def _parse_json(text):
    """Safely extract JSON array from LLM response."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return []


# ============================================================
# Stage 2: Rule-to-Feature Transformation
# ============================================================

def rules_to_features(smiles_list, rules_dir="prompts/generated_rules",
                       cache_path="data/processed/llm_rule_features.npy"):
    """
    Convert all generated rules into a feature matrix.
    Returns: np.ndarray of shape (N_molecules, N_rules)
    """
    if Path(cache_path).exists():
        return np.load(cache_path)

    # Load all rule files
    all_rules = []
    for rule_file in sorted(Path(rules_dir).glob("*_rules.json")):
        with open(rule_file) as f:
            data = json.load(f)
        for rule in data.get("literature_rules", []) + data.get("data_rules", []):
            all_rules.append(rule)

    print(f"Total rules loaded: {len(all_rules)}")

    # Compute features
    features = np.zeros((len(smiles_list), len(all_rules)), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        for j, rule in enumerate(all_rules):
            features[i, j] = _apply_rule(mol, rule)

    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, features)
    return features


def _apply_rule(mol, rule):
    """Apply a single rule to a molecule, return feature value."""
    # SMARTS substructure match
    smarts = rule.get("smarts")
    if smarts and smarts != "null":
        try:
            pattern = Chem.MolFromSmarts(smarts)
            if pattern and mol.HasSubstructMatch(pattern):
                return 1.0
        except Exception:
            pass

    # RDKit descriptor threshold
    prop = rule.get("property")
    threshold = rule.get("threshold")
    if prop and threshold and prop != "null":
        try:
            val = getattr(Chem.Descriptors, prop, None)
            if val is None:
                val = getattr(Fragments, prop, None)
            if val:
                v = float(val(mol))
                # parse "> 100" or "< 50" etc.
                if ">" in threshold:
                    return 1.0 if v > float(threshold.replace(">", "").strip()) else 0.0
                elif "<" in threshold:
                    return 1.0 if v < float(threshold.replace("<", "").strip()) else 0.0
        except Exception:
            pass

    return 0.0
