"""
Unified dataset loading for all experiments.
All methods share this single data pipeline to ensure fair comparison.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors


class OdorDataset:
    """Central dataset class — loaded once, shared by every method."""

    def __init__(self, csv_path: str = "data/raw/curated_GS_LF_merged_4983.csv"):
        self.df = pd.read_csv(csv_path)
        self.smiles = self.df["nonStereoSMILES"].values
        self.descriptors_text = self.df["descriptors"].values  # e.g. "fruity;sweet"
        # Explicitly select only binary label columns (exclude text and unnamed cols)
        skip_cols = {"nonStereoSMILES", "descriptors"}
        label_cols = [c for c in self.df.columns
                      if c not in skip_cols and not c.startswith("Unnamed")]
        self.label_names = label_cols
        self.labels = self.df[label_cols].values.astype(np.float32)
        self.n_molecules = len(self.smiles)
        self.n_labels = len(label_cols)
        print(f"Loaded {self.n_molecules} molecules × {self.n_labels} labels")

    # ---- Featurization (cached to data/processed/) ---- #

    def get_morgan_fps(self, radius: int = 2, n_bits: int = 2048,
                       cache_path: str = "data/processed/morgan_fps.npy") -> np.ndarray:
        """Morgan fingerprints. Shape: (N, n_bits)."""
        if Path(cache_path).exists():
            return np.load(cache_path)

        # Use new RDKit API (MorganGenerator) to avoid deprecation warning
        try:
            from rdkit.Chem import rdFingerprintGenerator
            gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
            fps = []
            for smi in self.smiles:
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    fps.append(np.zeros(n_bits))
                else:
                    fp = gen.GetFingerprintAsNumPy(mol)
                    fps.append(fp)
        except (ImportError, AttributeError):
            # Fallback for older RDKit
            fps = []
            for smi in self.smiles:
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    fps.append(np.zeros(n_bits))
                else:
                    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
                    fps.append(np.array(fp))

        arr = np.array(fps, dtype=np.float32)
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, arr)
        return arr

    def get_rdkit_descs(self,
                        cache_path: str = "data/processed/rdkit_descs.npy") -> np.ndarray:
        """RDKit physicochemical descriptors. Shape: (N, D)."""
        if Path(cache_path).exists():
            return np.load(cache_path)

        desc_names = [n for n, _ in Descriptors.descList]
        all_descs = []
        for smi in self.smiles:
            mol = Chem.MolFromSmiles(smi)
            row = []
            for name in desc_names:
                try:
                    val = float(getattr(Descriptors, name)(mol))
                    row.append(val if np.isfinite(val) else 0.0)
                except Exception:
                    row.append(0.0)
            all_descs.append(row)
        arr = np.array(all_descs, dtype=np.float32)
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, arr)
        return arr

    # ---- Label utilities ---- #

    def label_frequencies(self) -> pd.Series:
        """Frequency of each label (descending)."""
        return pd.Series(self.labels.sum(axis=0), index=self.label_names).sort_values(ascending=False)

    def label_cooccurrence(self) -> np.ndarray:
        """Co-occurrence matrix (138×138), normalised by geometric mean."""
        co = self.labels.T @ self.labels
        freq = np.diag(co).copy()
        freq[freq == 0] = 1
        norm = np.sqrt(np.outer(freq, freq))
        return co / norm
