"""
Traditional ML baselines — all wrapped in a unified interface.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.preprocessing import StandardScaler
import xgboost as xgb


class TraditionalBaseline:
    """Unified wrapper for traditional ML multi-label classifiers."""

    CLASSIFIERS = {
        "rf": lambda: RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=42),
        "xgb": lambda: xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            use_label_encoder=False, eval_metric="logloss",
            n_jobs=-1, random_state=42, verbosity=0,
        ),
    }

    def __init__(self, classifier_name: str = "xgb", scale_features: bool = False):
        self.clf = MultiOutputClassifier(self.CLASSIFIERS[classifier_name]())
        self.scale = scale_features
        self.scaler = StandardScaler() if scale_features else None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        if self.scaler:
            X_train = self.scaler.fit_transform(X_train)
        self.clf.fit(X_train, y_train)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.scaler:
            X = self.scaler.transform(X)
        # MultiOutputClassifier.predict_proba returns list of (N,2) arrays
        probas = self.clf.predict_proba(X)
        # Extract P(positive) for each label
        return np.column_stack([p[:, 1] if p.shape[1] == 2 else p[:, 0] for p in probas])
