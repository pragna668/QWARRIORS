"""
Uniform scoring interface shared by every QWARRIORS model (classical, quantum, hybrid).

Contract:  model.score(X_raw) -> numpy array of floats in [0, 1]
  * X_raw is UNSCALED, shape (n, len(config.ALL_FEATURES)), columns in config.ALL_FEATURES order.
  * The wrapper applies the TRAIN-fitted scaling and its own feature subset internally, so the Flask app
    (Phase 8) can call every model the same way.
  * Scores are only comparable WITHIN a model. A probability from XGBoost and an anomaly score from
    Isolation Forest live on different scales, so every model carries its own validation-calibrated
    thresholds (see evaluation/metrics.py and models/registry.json).
"""
import numpy as np

import config as C

KIND_PROBA = "proba"                # estimator.predict_proba(X)[:, 1]
KIND_ANOMALY_IF = "anomaly_iforest"  # -estimator.score_samples(X), mapped to (0, 1) by a sigmoid of a train z-score


def sigmoid_scale(raw, mu, sd):
    """Strictly monotone map of a raw anomaly score to (0, 1). mu/sd come from TRAIN data only."""
    z = (np.asarray(raw, dtype="float64") - mu) / sd
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))


class ScoredModel:
    def __init__(self, name, family, kind, estimator, feature_names, scaler_mean, scaler_scale,
                 anomaly_norm=None):
        self.name = name
        self.family = family
        self.kind = kind
        self.estimator = estimator
        self.feature_names = list(feature_names)
        self.col_idx = np.array([C.ALL_FEATURES.index(f) for f in self.feature_names], dtype=int)
        self.mean = np.asarray(scaler_mean, dtype="float64")[self.col_idx]
        self.scale = np.asarray(scaler_scale, dtype="float64")[self.col_idx]
        self.anomaly_norm = anomaly_norm  # (mu, sd) for anomaly kinds, else None

    def score(self, X_raw):
        X = np.asarray(X_raw, dtype="float64")
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[1] != len(C.ALL_FEATURES):
            raise ValueError(f"Expected {len(C.ALL_FEATURES)} raw feature columns, got {X.shape[1]}")
        Xs = (X[:, self.col_idx] - self.mean) / self.scale
        if self.kind == KIND_PROBA:
            return self.estimator.predict_proba(Xs)[:, 1]
        if self.kind == KIND_ANOMALY_IF:
            raw = -self.estimator.score_samples(Xs)  # higher = more anomalous
            mu, sd = self.anomaly_norm
            return sigmoid_scale(raw, mu, sd)
        raise ValueError(f"Unknown model kind: {self.kind}")
