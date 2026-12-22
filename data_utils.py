"""Shared loader so every model reads identical, leakage-safe splits."""
import json

import joblib
import pandas as pd

import config as C


def load_feature_sets() -> dict:
    with open(C.DATASET_DIR / "feature_sets.json") as f:
        return json.load(f)


def load_frame(split: str) -> pd.DataFrame:
    """Raw (unscaled) dataframe. split in {'train','val','test','train_quantum'}."""
    return pd.read_csv(C.DATASET_DIR / f"{split}.csv")


def load_splits(feature_set: str = "all", scaled: bool = True, quantum_train: bool = False) -> dict:
    """Returns dict with X_train, y_train, X_val, y_val, X_test, y_test, feature_names.
    The scaler was fitted on the FULL train split only; per-column scaling is applied
    to every split, then the requested feature subset is selected."""
    sets = load_feature_sets()
    if feature_set not in sets:
        raise KeyError(f"Unknown feature_set '{feature_set}'. Options: {list(sets)}")
    cols = sets[feature_set]
    scaler = joblib.load(C.MODELS_DIR / "scaler_standard.pkl")

    files = {"train": "train_quantum" if quantum_train else "train", "val": "val", "test": "test"}
    out = {}
    for split, fname in files.items():
        df = load_frame(fname)
        X = df[C.ALL_FEATURES]
        if scaled:
            X = pd.DataFrame(scaler.transform(X), columns=C.ALL_FEATURES, index=df.index)
        out[f"X_{split}"] = X[cols].to_numpy(dtype="float64")
        out[f"y_{split}"] = df[C.TARGET].to_numpy()
    out["feature_names"] = list(cols)
    return out


if __name__ == "__main__":
    for fs in load_feature_sets():
        d = load_splits(fs)
        print(f"{fs:28s} n_features={len(d['feature_names']):2d} "
              f"train={d['X_train'].shape} val={d['X_val'].shape} test={d['X_test'].shape}")
    q = load_splits("all", quantum_train=True)
    print("quantum train subset:", q["X_train"].shape, "frauds:", int(q["y_train"].sum()))
