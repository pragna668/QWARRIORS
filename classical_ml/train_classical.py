"""
QWARRIORS Phase 3 - classical baselines: Logistic Regression, Random Forest, XGBoost, Isolation Forest.

For every (train_set, feature_set) pair:
  1. tune a small grid on the VALIDATION set (PR-AUC), seed 0
  2. refit the chosen setting with 5 seeds
  3. freeze validation-calibrated thresholds, then score the TEST set once
  4. measure train time, peak Python memory, per-transaction latency (batch size 1)

train_set:  'full' = 3000 training rows;  'q600' = the same 600-row subset the quantum kernels will use
            (matched-budget comparison).

Run from the project root:
    python classical_ml/train_classical.py              # full run
    python classical_ml/train_classical.py --quick      # fast smoke test (writes *_quick files only)
"""
import argparse
import itertools
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from xgboost import XGBClassifier

import config as C
from data_utils import load_feature_sets, load_frame, load_splits
from evaluation.metrics import (calibrate_thresholds, compute_metrics, measure_latency,
                                measure_peak_memory)
from model_wrapper import KIND_ANOMALY_IF, KIND_PROBA, ScoredModel, sigmoid_scale
from registry import upsert_many

warnings.filterwarnings("ignore", category=ConvergenceWarning)

FULL_GRIDS = {
    "Logistic Regression": {"C": [0.01, 0.1, 1.0, 10.0]},
    "Random Forest": {"n_estimators": [200, 400], "max_depth": [None, 8], "min_samples_leaf": [1, 5]},
    "XGBoost": {"max_depth": [2, 4, 6], "n_estimators": [100, 300], "learning_rate": [0.05, 0.1]},
    "Isolation Forest": {"n_estimators": [100, 300], "max_samples": [128, 256], "max_features": [0.5, 1.0]},
}
QUICK_GRIDS = {
    "Logistic Regression": {"C": [1.0]},
    "Random Forest": {"n_estimators": [100], "max_depth": [8], "min_samples_leaf": [1]},
    "XGBoost": {"max_depth": [3], "n_estimators": [100], "learning_rate": [0.1]},
    "Isolation Forest": {"n_estimators": [100], "max_samples": [128], "max_features": [1.0]},
}
KIND = {"Logistic Regression": KIND_PROBA, "Random Forest": KIND_PROBA, "XGBoost": KIND_PROBA,
        "Isolation Forest": KIND_ANOMALY_IF}
SUPERVISION = {"Logistic Regression": "supervised", "Random Forest": "supervised",
               "XGBoost": "supervised", "Isolation Forest": "unsupervised"}
SCORE_SEMANTICS = {
    KIND_PROBA: "class-weighted probability (not calibrated)",
    KIND_ANOMALY_IF: "anomaly score mapped to (0,1) by sigmoid of a train z-score; NOT a probability",
}
FAMILY = "Classical ML"


def expand(grid):
    keys = list(grid)
    for vals in itertools.product(*[grid[k] for k in keys]):
        yield dict(zip(keys, vals))


def slug(text):
    return text.lower().replace(" ", "_")


def build_estimator(name, p, seed, n_pos, n_neg):
    if name == "Logistic Regression":
        return LogisticRegression(C=p["C"], class_weight="balanced", max_iter=2000, random_state=seed)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                                      min_samples_leaf=p["min_samples_leaf"],
                                      class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
    if name == "XGBoost":
        return XGBClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                             learning_rate=p["learning_rate"], subsample=0.8, colsample_bytree=0.8,
                             scale_pos_weight=n_neg / max(n_pos, 1), eval_metric="logloss",
                             tree_method="hist", n_jobs=-1, random_state=seed, verbosity=0)
    if name == "Isolation Forest":
        return IsolationForest(n_estimators=p["n_estimators"], max_samples=p["max_samples"],
                               max_features=p["max_features"], contamination="auto",
                               n_jobs=-1, random_state=seed)
    raise KeyError(name)


def fit_model(name, params, seed, Xtr, ytr):
    """Returns (estimator, anomaly_norm, fit_seconds). Isolation Forest never sees the labels."""
    n_pos = int(ytr.sum())
    est = build_estimator(name, params, seed, n_pos, len(ytr) - n_pos)
    t0 = time.perf_counter()
    if name == "Isolation Forest":
        est.fit(Xtr)
    else:
        est.fit(Xtr, ytr)
    dt = time.perf_counter() - t0
    norm = None
    if name == "Isolation Forest":
        raw = -est.score_samples(Xtr)  # normalisation statistics from TRAIN only
        sd = float(raw.std())
        norm = (float(raw.mean()), sd if sd > 0 else 1.0)
    return est, norm, dt


def raw_scores_scaled(name, est, Xs):
    if KIND[name] == KIND_PROBA:
        return est.predict_proba(Xs)[:, 1]
    return -est.score_samples(Xs)


def tune(name, grid, Xtr, ytr, Xva, yva):
    best = None
    for params in expand(grid):
        est, _, _ = fit_model(name, params, 0, Xtr, ytr)
        ap = float(average_precision_score(yva, raw_scores_scaled(name, est, Xva)))
        if best is None or ap > best[0]:
            best = (ap, params)
    return best[1], best[0]


def importances(name, est, feature_names):
    if name == "Logistic Regression":
        imp = np.abs(est.coef_[0])
    elif name in ("Random Forest", "XGBoost"):
        imp = np.asarray(est.feature_importances_, dtype="float64")
    else:
        return None
    total = imp.sum()
    imp = imp / total if total > 0 else imp
    return dict(zip(feature_names, imp.tolist()))


def fmt_ms(mean, std):
    return f"{mean:.3f}±{0.0 if pd.isna(std) else std:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny grids, 2 seeds; writes *_quick files")
    ap.add_argument("--feature-sets", nargs="+", default=None)
    ap.add_argument("--train-sets", nargs="+", choices=["full", "q600"], default=["full", "q600"])
    ap.add_argument("--models", nargs="+", default=None)
    args = ap.parse_args()

    all_sets = load_feature_sets()
    feature_sets = args.feature_sets or list(all_sets)
    for fs in feature_sets:
        if fs not in all_sets:
            sys.exit(f"Unknown feature set {fs}. Options: {list(all_sets)}")
    grids = QUICK_GRIDS if args.quick else FULL_GRIDS
    model_names = args.models or list(grids)
    seeds = [0, 1] if args.quick else [0, 1, 2, 3, 4]
    n_lat = 30 if args.quick else 100

    partial = args.quick or args.feature_sets or args.models or set(args.train_sets) != {"full", "q600"}
    tag = "_quick" if args.quick else ("_partial" if partial else "")
    art_dir = C.MODELS_DIR / f"classical{tag}"
    art_dir.mkdir(parents=True, exist_ok=True)
    C.RESULTS_DIR.mkdir(exist_ok=True)

    scaler = joblib.load(C.MODELS_DIR / "scaler_standard.pkl")
    raw_val_df, raw_test_df = load_frame("val"), load_frame("test")
    raw_val = raw_val_df[C.ALL_FEATURES].to_numpy(dtype="float64")
    raw_test = raw_test_df[C.ALL_FEATURES].to_numpy(dtype="float64")
    y_val, y_test = raw_val_df[C.TARGET].to_numpy(), raw_test_df[C.TARGET].to_numpy()

    rows, imp_rows, best_params, registry_entries, curves = [], [], {}, [], {}
    t_start = time.time()

    for ts in args.train_sets:
        for fs in feature_sets:
            d = load_splits(fs, scaled=True, quantum_train=(ts == "q600"))
            Xtr, ytr, Xva = d["X_train"], d["y_train"], d["X_val"]
            assert np.array_equal(d["y_val"], y_val) and np.array_equal(d["y_test"], y_test)
            for name in model_names:
                params, val_ap_tuned = tune(name, grids[name], Xtr, ytr, Xva, y_val)
                best_params[f"{name}|{fs}|{ts}"] = {"params": params, "val_pr_auc_seed0": val_ap_tuned}
                for seed in seeds:
                    est, norm, train_time = fit_model(name, params, seed, Xtr, ytr)
                    peak_mb = measure_peak_memory(lambda: fit_model(name, params, seed, Xtr, ytr))
                    if "n_jobs" in est.get_params():
                        est.set_params(n_jobs=1)  # honest single-transaction latency
                    sm = ScoredModel(name, FAMILY, KIND[name], est, d["feature_names"],
                                     scaler.mean_, scaler.scale_, norm)

                    s_val = sm.score(raw_val)
                    thr = calibrate_thresholds(y_val, s_val)          # validation only, frozen here
                    s_test = sm.score(raw_test)                       # test touched once per run
                    m = compute_metrics(y_test, s_test, thr["t_flag"])
                    lat_mean, lat_med = measure_latency(sm, raw_test, n=n_lat)

                    if seed == seeds[0]:
                        ref = raw_scores_scaled(name, est, Xva)
                        ref = ref if KIND[name] == KIND_PROBA else sigmoid_scale(ref, *norm)
                        if not np.allclose(ref, s_val, atol=1e-9):
                            raise RuntimeError(f"Wrapper/estimator mismatch for {name}|{fs}|{ts}")
                        art_path = art_dir / f"{slug(name)}__{fs}__{ts}.pkl"
                        joblib.dump(sm, art_path)
                        registry_entries.append({
                            "id": f"{name}|{fs}|{ts}", "name": name, "family": FAMILY,
                            "supervision": SUPERVISION[name], "kind": KIND[name],
                            "score_semantics": SCORE_SEMANTICS[KIND[name]],
                            "artifact": art_path.relative_to(C.ROOT).as_posix(),
                            "feature_set": fs, "train_set": ts, "n_features": len(d["feature_names"]),
                            "feature_names": d["feature_names"],
                            "thresholds": {"t_flag": thr["t_flag"], "t_high": thr["t_high"],
                                           "fpr_target": thr["fpr_target"]},
                            "best_params": params, "seed": seed,
                        })
                        imp = importances(name, est, d["feature_names"])
                        if imp:
                            imp_rows += [{"model": name, "feature_set": fs, "train_set": ts,
                                          "feature": k, "importance": v} for k, v in imp.items()]
                        curves.setdefault((ts, fs), {})[name] = s_test

                    rows.append({
                        "model": name, "family": FAMILY, "supervision": SUPERVISION[name],
                        "feature_set": fs, "train_set": ts, "seed": seed, "n_train": len(ytr),
                        "pr_auc": m["pr_auc"], "roc_auc": m["roc_auc"], "recall": m["recall"],
                        "fpr": m["fpr"], "f1": m["f1"], "precision": m["precision"],
                        "accuracy": m["accuracy"], "train_time_s": train_time,
                        "latency_ms_per_tx": lat_mean, "latency_ms_median": lat_med,
                        "n_features": len(d["feature_names"]), "peak_mem_mb": peak_mb,
                        "t_flag": thr["t_flag"], "t_high": thr["t_high"],
                        "val_pr_auc": float(average_precision_score(y_val, s_val)),
                    })
                print(f"[{time.time() - t_start:6.0f}s] done {ts:4s} | {fs:26s} | {name:19s} | params={params}")

    df = pd.DataFrame(rows)
    df.to_csv(C.RESULTS_DIR / f"benchmark_classical{tag}.csv", index=False)
    pd.DataFrame(imp_rows).to_csv(C.RESULTS_DIR / f"classical_feature_importance{tag}.csv", index=False)
    with open(C.RESULTS_DIR / f"classical_best_params{tag}.json", "w") as f:
        json.dump(best_params, f, indent=2, default=str)
    if not tag:
        upsert_many(registry_entries)

    for (ts, fs), model_scores in curves.items():
        fig, ax = plt.subplots(figsize=(6, 5))
        for nm, sc in model_scores.items():
            p, r, _ = precision_recall_curve(y_test, sc)
            ax.plot(r, p, label=f"{nm} (AP={average_precision_score(y_test, sc):.3f})")
        ax.axhline(y_test.mean(), color="grey", ls="--", lw=1, label=f"chance ({y_test.mean():.2f})")
        ax.set(xlabel="Recall", ylabel="Precision", ylim=(0, 1.02),
               title=f"Test PR curves | {fs} | train={ts} | seed 0\n(enriched 10%-fraud subset)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(C.RESULTS_DIR / f"classical_pr_{ts}_{fs}{tag}.png", dpi=130)
        plt.close(fig)

    g = df.groupby(["train_set", "feature_set", "model"])
    table = pd.DataFrame({
        "PR-AUC": g["pr_auc"].apply(lambda s: fmt_ms(s.mean(), s.std())),
        "Recall": g["recall"].apply(lambda s: fmt_ms(s.mean(), s.std())),
        "FPR": g["fpr"].apply(lambda s: fmt_ms(s.mean(), s.std())),
        "F1": g["f1"].apply(lambda s: fmt_ms(s.mean(), s.std())),
        "Lat ms/tx": g["latency_ms_per_tx"].apply(lambda s: fmt_ms(s.mean(), s.std())),
        "Train s": g["train_time_s"].apply(lambda s: f"{s.mean():.2f}"),
    })
    print("\n=========== CLASSICAL BENCHMARK (TEST set, mean±std over seeds) ===========")
    print("Recall / FPR / F1 use each model's validation-F1-optimal threshold (t_flag).")
    print("Std reflects MODEL randomness only; the data split is fixed (1 split, 100 test frauds).")
    print(table.to_string())
    print(f"\nSaved to results/: benchmark_classical{tag}.csv, classical_feature_importance{tag}.csv, "
          f"classical_best_params{tag}.json, classical_pr_*{tag}.png")
    print(f"Models saved to: {art_dir.relative_to(C.ROOT).as_posix()}/" +
          ("  (registry updated)" if not tag else "  (registry NOT updated: partial/quick run)"))
    print(f"Total time: {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
