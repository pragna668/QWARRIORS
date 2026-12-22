"""Picklable Hybrid Quantum-Classical wrapper sharing the ScoredModel.score(X_raw) contract."""
import numpy as np

import config as C


class HybridModelWrapper:
    """Combines Classical (XGBoost + Isolation Forest) and Simulated Quantum (QSVC + QSVDD)
    components via a train-OOF-fitted meta-classifier.

    Implements the exact same `.score(X_raw)` contract as model_wrapper.ScoredModel so the
    Phase 8 Flask API can run all 8 Arena models uniformly.
    """

    COMPONENT_NAMES = ["xgb", "iforest", "qsvc", "qsvdd"]

    def __init__(
        self,
        feature_set: str,
        train_set: str,
        feature_names: list[str],
        quantum_feature_names: list[str],
        xgb_sm,
        iforest_sm,
        qsvc_sm,
        qsvdd_sm,
        meta_scaler,
        meta_clf,
    ):
        self.name = "Hybrid"
        self.family = "Hybrid (Simulated Quantum + Classical)"
        self.kind = "hybrid_stack"
        self.feature_set = feature_set
        self.train_set = train_set
        self.feature_names = list(feature_names)
        self.quantum_feature_names = list(quantum_feature_names)
        self.xgb_sm = xgb_sm
        self.iforest_sm = iforest_sm
        self.qsvc_sm = qsvc_sm
        self.qsvdd_sm = qsvdd_sm
        self.meta_scaler = meta_scaler
        self.meta_clf = meta_clf

    def _validate_raw(self, X_raw) -> np.ndarray:
        X = np.asarray(X_raw, dtype="float64")
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[1] != len(C.ALL_FEATURES):
            raise ValueError(f"Expected {len(C.ALL_FEATURES)} raw feature columns, got {X.shape[1]}")
        return X

    def score_components(self, X_raw) -> np.ndarray:
        """Return (n, 4) array of component scores: [xgb, iforest, qsvc, qsvdd]."""
        X = self._validate_raw(X_raw)
        return np.column_stack([
            self.xgb_sm.score(X),
            self.iforest_sm.score(X),
            self.qsvc_sm.score(X),
            self.qsvdd_sm.score(X),
        ])

    def score(self, X_raw) -> np.ndarray:
        """Return calibrated-input meta-classifier fraud probability in [0, 1]."""
        comps = self.score_components(X_raw)
        meta_x = self.meta_scaler.transform(comps)
        return self.meta_clf.predict_proba(meta_x)[:, 1]

    def explain_components(self, X_raw) -> dict:
        """Component breakdown + learned weights for Phase 8 per-transaction explanation cards."""
        comps = self.score_components(X_raw)
        hybrid_score = self.meta_clf.predict_proba(self.meta_scaler.transform(comps))[:, 1]
        weights = dict(zip(self.COMPONENT_NAMES, self.meta_clf.coef_[0].tolist()))
        return {
            "xgb": comps[:, 0],
            "iforest": comps[:, 1],
            "qsvc": comps[:, 2],
            "qsvdd": comps[:, 3],
            "hybrid": hybrid_score,
            "classical_quantum_disagreement": np.abs(comps[:, 0] - comps[:, 2]),
            "standardized_weights": weights,
        }