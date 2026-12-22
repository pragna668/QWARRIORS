"""
QWARRIORS Phase 2 - leakage-safe data preparation.
Run from the project root:   python dataset/prepare_data.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import config as C


def signed_log1p(x):
    """sign(x) * log1p(|x|): compresses heavy tails but keeps the sign. Deterministic, no fitting."""
    x = np.asarray(x, dtype="float64")
    return np.sign(x) * np.log1p(np.abs(x))


def load_raw() -> pd.DataFrame:
    if not C.RAW_CSV.exists():
        sys.exit(f"[ERROR] Raw CSV not found at:\n  {C.RAW_CSV}\n"
                 "Download PaySim from Kaggle (ealaxi/paysim1) and place it there.")
    usecols = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
               "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud"]
    dtypes = {"step": "int32", "type": "category", "amount": "float64",
              "oldbalanceOrg": "float64", "newbalanceOrig": "float64",
              "oldbalanceDest": "float64", "newbalanceDest": "float64", "isFraud": "int8"}
    print("[1/7] Reading raw PaySim CSV (this can take a minute)...")
    # isFlaggedFraud is intentionally NOT loaded: it is a rule-based flag and would leak the label.
    return pd.read_csv(C.RAW_CSV, usecols=usecols, dtype=dtypes)


def add_behavioural_features(df: pd.DataFrame) -> pd.DataFrame:
    """Same-hour (same `step`) counts and amount sums per sender and per receiver.
    Computed on the FULL dataset before subsampling, using NO labels -> no label leakage."""
    print("[2/7] Computing behavioural (frequency / velocity) features on full data...")
    tmp = pd.DataFrame({
        "orig": pd.factorize(df["nameOrig"])[0].astype("int32"),
        "dest": pd.factorize(df["nameDest"])[0].astype("int32"),
        "step": df["step"].to_numpy(),
        "amount": df["amount"].to_numpy(),
    })
    g_o = tmp.groupby(["orig", "step"], sort=False)["amount"]
    g_d = tmp.groupby(["dest", "step"], sort=False)["amount"]
    df["tx_freq_1h"] = g_o.transform("count").to_numpy()
    df["amount_velocity_1h"] = g_o.transform("sum").to_numpy()
    df["dest_tx_count_1h"] = g_d.transform("count").to_numpy()
    df["dest_amount_velocity_1h"] = g_d.transform("sum").to_numpy()
    return df.drop(columns=["nameOrig", "nameDest"])


def sample_subset(df: pd.DataFrame) -> pd.DataFrame:
    print("[3/7] Building enriched benchmark subset...")
    rng = np.random.default_rng(C.SEED)
    if C.RESTRICT_TO_FRAUD_TYPES:
        df = df[df["type"].isin(["TRANSFER", "CASH_OUT"])]
    n_fraud = int(round(C.N_TOTAL * C.FRAUD_RATE))
    n_legit = C.N_TOTAL - n_fraud
    fraud_idx = df.index[df[C.TARGET] == 1].to_numpy()
    legit_idx = df.index[df[C.TARGET] == 0].to_numpy()
    if len(fraud_idx) < n_fraud:
        sys.exit(f"[ERROR] Only {len(fraud_idx)} fraud rows available, need {n_fraud}.")
    chosen = np.concatenate([
        rng.choice(fraud_idx, n_fraud, replace=False),
        rng.choice(legit_idx, n_legit, replace=False),
    ])
    sub = df.loc[chosen].sample(frac=1.0, random_state=C.SEED).reset_index(drop=True)
    sub["type"] = sub["type"].astype(str)
    sub.insert(0, "tx_id", np.arange(len(sub)))
    return sub


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise deterministic transforms only (no statistics learned from data -> no leakage)."""
    out = df.copy()
    out["is_transfer"] = (out["type"] == "TRANSFER").astype("int8")
    out["log_amount"] = np.log1p(out["amount"])
    out["slog_oldbalanceOrg"] = signed_log1p(out["oldbalanceOrg"])
    out["slog_newbalanceOrig"] = signed_log1p(out["newbalanceOrig"])
    out["slog_oldbalanceDest"] = signed_log1p(out["oldbalanceDest"])
    out["slog_newbalanceDest"] = signed_log1p(out["newbalanceDest"])
    out["log_amount_ratio"] = np.log1p(out["amount"] / (out["oldbalanceOrg"] + 1.0))
    out["slog_err_orig"] = signed_log1p(out["newbalanceOrig"] + out["amount"] - out["oldbalanceOrg"])
    out["slog_err_dest"] = signed_log1p(out["oldbalanceDest"] + out["amount"] - out["newbalanceDest"])
    out["orig_drained"] = ((out["newbalanceOrig"] == 0) & (out["oldbalanceOrg"] > 0)).astype("int8")
    out["dest_empty"] = ((out["oldbalanceDest"] == 0) & (out["newbalanceDest"] == 0)).astype("int8")
    out["log_amount_velocity_1h"] = np.log1p(out["amount_velocity_1h"])
    out["log_dest_tx_count_1h"] = np.log1p(out["dest_tx_count_1h"])
    out["log_dest_amount_velocity_1h"] = np.log1p(out["dest_amount_velocity_1h"])
    return out


def add_synthetic_upi_features(df: pd.DataFrame) -> pd.DataFrame:
    """SYNTHETIC features, conditioned on the label by explicit assumptions in config.SYN_PARAMS.
    They are NOT real UPI data and must be disclosed as such."""
    print("[4/7] Generating synthetic UPI context features (tagged syn_*)...")
    rng = np.random.default_rng(C.SEED + 1)
    is_f = (df[C.TARGET].to_numpy() == 1)
    n = len(df)
    P = C.SYN_PARAMS

    p_dev = np.where(is_f, P["new_device_p"]["fraud"], P["new_device_p"]["legit"])
    df["syn_is_new_device"] = (rng.random(n) < p_dev).astype("int8")

    p_odd = np.where(is_f, P["odd_hour_p"]["fraud"], P["odd_hour_p"]["legit"])
    df["syn_is_odd_hour"] = (rng.random(n) < p_odd).astype("int8")

    fam = np.empty(n, dtype="float64")
    a, b = P["familiarity_beta"]["fraud"]
    fam[is_f] = rng.beta(a, b, is_f.sum())
    a, b = P["familiarity_beta"]["legit"]
    fam[~is_f] = rng.beta(a, b, (~is_f).sum())
    df["syn_beneficiary_familiarity"] = fam
    return df


def split_data(sub: pd.DataFrame):
    print("[5/7] Stratified train/val/test split (BEFORE any scaling)...")
    train, temp = train_test_split(
        sub, test_size=C.VAL_FRAC + C.TEST_FRAC, stratify=sub[C.TARGET], random_state=C.SEED)
    val, test = train_test_split(
        temp, test_size=C.TEST_FRAC / (C.VAL_FRAC + C.TEST_FRAC),
        stratify=temp[C.TARGET], random_state=C.SEED)
    q_train, _ = train_test_split(
        train, train_size=C.QUANTUM_TRAIN_SIZE, stratify=train[C.TARGET], random_state=C.SEED)

    # Hard guarantees: splits are disjoint
    ids = [set(d["tx_id"]) for d in (train, val, test)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2]), "Split overlap!"
    assert set(q_train["tx_id"]) <= ids[0], "Quantum train must be a subset of train"
    return [d.reset_index(drop=True) for d in (train, val, test, q_train)]


def main():
    C.RESULTS_DIR.mkdir(exist_ok=True)
    C.MODELS_DIR.mkdir(exist_ok=True)

    full = load_raw()
    report = {"raw_rows": int(len(full)), "raw_fraud": int(full[C.TARGET].sum())}
    report["raw_fraud_rate_pct"] = round(100 * report["raw_fraud"] / report["raw_rows"], 4)
    by_type = full.groupby("type", observed=True)[C.TARGET].agg(["sum", "size"])
    report["fraud_by_type"] = {k: {"fraud": int(v["sum"]), "rows": int(v["size"])} for k, v in by_type.iterrows()}

    full = add_behavioural_features(full)
    report["share_rows_sender_freq_gt1_full_data"] = round(float((full["tx_freq_1h"] > 1).mean()), 6)
    report["share_rows_dest_count_gt1_full_data"] = round(float((full["dest_tx_count_1h"] > 1).mean()), 6)

    sub = sample_subset(full)
    del full
    sub = engineer_features(sub)
    sub = add_synthetic_upi_features(sub)
    train, val, test, q_train = split_data(sub)

    print("[6/7] Fitting StandardScaler on TRAIN ONLY and saving artefacts...")
    scaler = StandardScaler().fit(train[C.ALL_FEATURES])
    joblib.dump(scaler, C.MODELS_DIR / "scaler_standard.pkl")

    train.to_csv(C.DATASET_DIR / "train.csv", index=False)
    val.to_csv(C.DATASET_DIR / "val.csv", index=False)
    test.to_csv(C.DATASET_DIR / "test.csv", index=False)
    q_train.to_csv(C.DATASET_DIR / "train_quantum.csv", index=False)
    with open(C.DATASET_DIR / "feature_sets.json", "w") as f:
        json.dump(C.FEATURE_SETS, f, indent=2)

    print("[7/7] Writing sanity reports...")
    rows = []
    y_tr = train[C.TARGET].to_numpy()
    for feat in C.ALL_FEATURES + C.DEGENERATE_FEATURES:
        auc = roc_auc_score(y_tr, train[feat].to_numpy())
        rows.append({"feature": feat, "auc": round(auc, 4),
                     "separability": round(max(auc, 1 - auc), 4),
                     "is_synthetic": feat in C.SYNTHETIC_FEATURES,
                     "is_balance_artifact": feat in C.ARTIFACT_FEATURES,
                     "is_degenerate": feat in C.DEGENERATE_FEATURES})
    uni = pd.DataFrame(rows).sort_values("separability", ascending=False)
    uni.to_csv(C.RESULTS_DIR / "univariate_auc_train.csv", index=False)

    report["tx_freq_1h_unique_values_in_subset"] = int(sub["tx_freq_1h"].nunique())
    report["feature_counts"] = {k: len(v) for k, v in C.FEATURE_SETS.items()}
    report["splits"] = {name: {"rows": int(len(d)), "fraud": int(d[C.TARGET].sum()),
                               "fraud_rate_pct": round(100 * float(d[C.TARGET].mean()), 2)}
                        for name, d in [("train", train), ("val", val), ("test", test),
                                        ("train_quantum", q_train)]}
    report["config"] = {"seed": C.SEED, "n_total": C.N_TOTAL, "fraud_rate_enriched": C.FRAUD_RATE,
                        "restricted_to_fraud_types": C.RESTRICT_TO_FRAUD_TYPES,
                        "synthetic_assumptions": C.SYN_PARAMS}
    with open(C.RESULTS_DIR / "data_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\n================ DATA REPORT ================")
    print(json.dumps({k: report[k] for k in report if k != "config"}, indent=2))
    print("\nUnivariate separability on TRAIN (1.0 = perfectly separates alone, 0.5 = useless):")
    print(uni.to_string(index=False))
    print("\nSaved: train.csv, val.csv, test.csv, train_quantum.csv, feature_sets.json, "
          "models/scaler_standard.pkl, results/data_report.json, results/univariate_auc_train.csv")


if __name__ == "__main__":
    main()
