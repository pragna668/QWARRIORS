"""
QWARRIORS Phase 6 - Hybrid Quantum-Classical Stacking Model & Validation-Calibrated Risk Engine.

Leakage-free protocol:
  1. Reuse best classical (Phase 3) and quantum (Phase 5) hyperparameters + QUBO features (Phase 4).
  2. Generate 5-fold Stratified Out-of-Fold (OOF) predictions strictly on training data so the
     meta-learner never sees overfitted in-sample training scores.
  3. Tune meta-learner regularization C_meta strictly on val.csv PR-AUC (seed 0).
  4. Refit across 5 seeds, freeze validation-calibrated (t_flag, t_high), score test.csv once,
     measure single-transaction latency (uncached), and register into models/registry.json.

Run from the project root:
    python hybrid_model/train_hybrid.py --quick
    python hybrid_model/train_hybrid.py
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

warnings.filterwarnings("ignore", message=".*'C' was deprecated.*", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*probability.*deprecated.*", category=FutureWarning)

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import config as C
from data_utils import load_frame, load_splits
from evaluation.metrics import (
    calibrate_thresholds,
    compute_metrics,
    measure_latency,
    measure_peak_memory,
)
from hybrid_model.hybrid_estimator import HybridModelWrapper
from model_wrapper import KIND_ANOMALY_IF, KIND_PROBA, ScoredModel, sigmoid_scale
from quantum_ml.quantum_estimators import (
    QSVCWrapper,
    QSVDDWrapper,
    build_feature_map,
    encode_states,
)
from registry import upsert_many

FAMILY = "Hybrid (Simulated Quantum + Classical)"
META_C_GRID = [0.01, 0.05, 0.1, 0.5, 1.0, 5.0]


def load_json(path: Path, hint: str) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. {hint}")
    with open(path) as f:
        return json.load(f)


def get_qubo_features(qubo_data: dict, feature_set: str, k: int = 6) -> list[str]:
    fs_block = qubo_data["selections"].get(feature_set, {}).get(str(k), {})
    for preferred in ("Simulated Annealing", "Exact", "QAOA (p=2)"):
        if preferred in fs_block:
            return list(fs_block[preferred]["features"])
    raise KeyError(f"No k={k} QUBO selection found for '{feature_set}'.")


def fit_xgb(Xtr, ytr, params: dict, seed: int):
    pos = int((ytr == 1).sum())
    neg = len(ytr) - pos
    est = XGBClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        learning_rate=params["learning_rate"],
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=neg / max(pos, 1),
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=1,
        random_state=seed,
        verbosity=0,
    )
    est.fit(Xtr, ytr)
    return est


def fit_iforest(Xtr, params: dict, seed: int):
    est = IsolationForest(
        n_estimators=params["n_estimators"],
        max_samples=params["max_samples"],
        max_features=params["max_features"],
        contamination="auto",
        n_jobs=1,
        random_state=seed,
    )
    est.fit(Xtr)
    raw = -est.score_samples(Xtr)
    sd = float(raw.std())
    norm = (float(raw.mean()), sd if sd > 0 else 1.0)
    return est, norm


def fit_qsvc(Xtr_q, ytr_q, params: dict, seed: int, phi_tr: np.ndarray):
    est = QSVCWrapper(**params, seed=seed)
    est.fit(Xtr_q, ytr_q, precomputed_states=phi_tr)
    return est


def fit_qsvdd(Xtr_q, ytr_q, params: dict, seed: int, phi_tr: np.ndarray):
    est = QSVDDWrapper(**params, seed=seed)
    est.fit(Xtr_q, ytr_q, precomputed_states=phi_tr)
    raw = -est.score_samples(Xtr_q, precomputed_states=phi_tr)
    sd = float(raw.std())
    norm = (float(raw.mean()), sd if sd > 0 else 1.0)
    return est, norm


def build_oof_and_final_components(
    ts: str,
    fs: str,
    all_feats: list[str],
    q_feats: list[str],
    cls_params: dict,
    q_params: dict,
    seed: int,
    scaler: StandardScaler,
    raw_train_df: pd.DataFrame,
    raw_qtrain_df: pd.DataFrame,
    state_cache: dict,
):
    """Return (oof_meta_X, oof_y, base_scored_models_dict, val_test_phi_dict)."""
    d_full = load_splits(fs, scaled=True, quantum_train=False)
    d_q600 = load_splits(fs, scaled=True, quantum_train=True)
    d_val_test_ref = d_full

    q_col_idx = [all_feats.index(f) for f in q_feats]
    xgb_p = cls_params[f"XGBoost|{fs}|{ts}"]["params"]
    if_p = cls_params[f"Isolation Forest|{fs}|{ts}"]["params"]
    qsvc_p = q_params[f"QSVC|{fs}|q600"]["params"]
    qsvdd_p = q_params[f"QSVDD|{fs}|q600"]["params"]

    # Encode statevectors once per unique (fm_reps, angle_scale) for fast OOF + scoring
    def get_phi(fm_reps: int, angle_scale: float):
        key = (len(q_feats), fm_reps, float(angle_scale))
        if key not in state_cache:
            _, fm_circ, fm_params = build_feature_map(len(q_feats), fm_reps)
            state_cache[key] = {
                "full_tr": encode_states(fm_circ, fm_params, d_full["X_train"][:, q_col_idx], angle_scale),
                "q600_tr": encode_states(fm_circ, fm_params, d_q600["X_train"][:, q_col_idx], angle_scale),
                "val": encode_states(fm_circ, fm_params, d_val_test_ref["X_val"][:, q_col_idx], angle_scale),
                "test": encode_states(fm_circ, fm_params, d_val_test_ref["X_test"][:, q_col_idx], angle_scale),
            }
        return state_cache[key]

    phi_qsvc = get_phi(qsvc_p["fm_reps"], qsvc_p["angle_scale"])
    phi_qsvdd = get_phi(qsvdd_p["fm_reps"], qsvdd_p["angle_scale"])

    # 1. Classical OOF on active training regime (full=3000 or q600=600)
    d_active = d_q600 if ts == "q600" else d_full
    X_cls, y_cls = d_active["X_train"], d_active["y_train"]
    n_active = len(y_cls)
    oof_xgb = np.empty(n_active, dtype="float64")
    oof_if = np.empty(n_active, dtype="float64")

    skf_cls = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr_i, va_i in skf_cls.split(X_cls, y_cls):
        m_xgb = fit_xgb(X_cls[tr_i], y_cls[tr_i], xgb_p, seed)
        oof_xgb[va_i] = m_xgb.predict_proba(X_cls[va_i])[:, 1]
        m_if, norm_if = fit_iforest(X_cls[tr_i], if_p, seed)
        oof_if[va_i] = sigmoid_scale(-m_if.score_samples(X_cls[va_i]), *norm_if)

    # 2. Quantum OOF on 600-row train_quantum
    X_q600 = d_q600["X_train"][:, q_col_idx]
    y_q600 = d_q600["y_train"]
    oof_qsvc_600 = np.empty(len(y_q600), dtype="float64")
    oof_qsvdd_600 = np.empty(len(y_q600), dtype="float64")

    skf_q = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr_i, va_i in skf_q.split(X_q600, y_q600):
        m_qs = fit_qsvc(X_q600[tr_i], y_q600[tr_i], qsvc_p, seed, phi_qsvc["q600_tr"][tr_i])
        oof_qsvc_600[va_i] = m_qs.predict_proba(X_q600[va_i], precomputed_states=phi_qsvc["q600_tr"][va_i])[:, 1]
        m_qd, norm_qd = fit_qsvdd(X_q600[tr_i], y_q600[tr_i], qsvdd_p, seed, phi_qsvdd["q600_tr"][tr_i])
        raw_qd = -m_qd.score_samples(X_q600[va_i], precomputed_states=phi_qsvdd["q600_tr"][va_i])
        oof_qsvdd_600[va_i] = sigmoid_scale(raw_qd, *norm_qd)

    # 3. Fit final base models on full active sets
    final_xgb = fit_xgb(X_cls, y_cls, xgb_p, seed)
    final_if, final_if_norm = fit_iforest(X_cls, if_p, seed)
    final_qsvc = fit_qsvc(X_q600, y_q600, qsvc_p, seed, phi_qsvc["q600_tr"])
    final_qsvdd, final_qsvdd_norm = fit_qsvdd(X_q600, y_q600, qsvdd_p, seed, phi_qsvdd["q600_tr"])

    if ts == "q600":
        oof_qsvc = oof_qsvc_600
        oof_qsvdd = oof_qsvdd_600
    else:
        # Map tx_id from train_quantum into full train so overlapping 600 rows get OOF scores
        # and the remaining 2,400 unseen rows get out-of-sample q600-model scores.
        q_id_to_pos = {int(tid): idx for idx, tid in enumerate(raw_qtrain_df["tx_id"].to_numpy())}
        full_ids = raw_train_df["tx_id"].to_numpy()
        in_q = np.array([int(tid) in q_id_to_pos for tid in full_ids], dtype=bool)
        assert int(in_q.sum()) == len(y_q600), "train_quantum must be a strict subset of train"

        oof_qsvc = np.empty(n_active, dtype="float64")
        oof_qsvdd = np.empty(n_active, dtype="float64")
        # Assign OOF scores to the 600 overlapping rows
        for full_idx in np.where(in_q)[0]:
            q_pos = q_id_to_pos[int(full_ids[full_idx])]
            oof_qsvc[full_idx] = oof_qsvc_600[q_pos]
            oof_qsvdd[full_idx] = oof_qsvdd_600[q_pos]
        # Score the 2,400 disjoint training rows with the q600-fitted models
        disjoint = ~in_q
        X_disj = d_full["X_train"][disjoint][:, q_col_idx]
        oof_qsvc[disjoint] = final_qsvc.predict_proba(X_disj, precomputed_states=phi_qsvc["full_tr"][disjoint])[:, 1]
        raw_disj = -final_qsvdd.score_samples(X_disj, precomputed_states=phi_qsvdd["full_tr"][disjoint])
        oof_qsvdd[disjoint] = sigmoid_scale(raw_disj, *final_qsvdd_norm)

    oof_X = np.column_stack([oof_xgb, oof_if, oof_qsvc, oof_qsvdd])

    base_models = {
        "xgb": ScoredModel("XGBoost", "Classical ML", KIND_PROBA, final_xgb, all_feats,
                           scaler.mean_, scaler.scale_, None),
        "iforest": ScoredModel("Isolation Forest", "Classical ML", KIND_ANOMALY_IF, final_if, all_feats,
                               scaler.mean_, scaler.scale_, final_if_norm),
        "qsvc": ScoredModel("QSVC", "Simulated Quantum", KIND_PROBA, final_qsvc, q_feats,
                            scaler.mean_, scaler.scale_, None),
        "qsvdd": ScoredModel("QSVDD", "Simulated Quantum", KIND_ANOMALY_IF, final_qsvdd, q_feats,
                             scaler.mean_, scaler.scale_, final_qsvdd_norm),
    }

    # Fast precomputed val/test component matrices (verified against uncached wrapper later)
    def split_components(split_key: str, X_split_all: np.ndarray, X_split_q: np.ndarray) -> np.ndarray:
        c_xgb = final_xgb.predict_proba(X_split_all)[:, 1]
        c_if = sigmoid_scale(-final_if.score_samples(X_split_all), *final_if_norm)
        c_qs = final_qsvc.predict_proba(X_split_q, precomputed_states=phi_qsvc[split_key])[:, 1]
        c_qd = sigmoid_scale(
            -final_qsvdd.score_samples(X_split_q, precomputed_states=phi_qsvdd[split_key]),
            *final_qsvdd_norm,
        )
        return np.column_stack([c_xgb, c_if, c_qs, c_qd])

    comp_val = split_components("val", d_val_test_ref["X_val"], d_val_test_ref["X_val"][:, q_col_idx])
    comp_test = split_components("test", d_val_test_ref["X_test"], d_val_test_ref["X_test"][:, q_col_idx])
    return oof_X, y_cls, base_models, comp_val, comp_test


def fit_meta(oof_X: np.ndarray, oof_y: np.ndarray, c_meta: float, seed: int):
    meta_scaler = StandardScaler().fit(oof_X)
    meta_clf = LogisticRegression(C=c_meta, class_weight="balanced", max_iter=1000, random_state=seed)
    meta_clf.fit(meta_scaler.transform(oof_X), oof_y)
    return meta_scaler, meta_clf


def fmt_ms(mean: float, std: float) -> str:
    return f"{mean:.3f}±{0.0 if pd.isna(std) else std:.3f}"


def main():
    ap = argparse.ArgumentParser(description="QWARRIORS Phase 6: Hybrid Quantum-Classical Model")
    ap.add_argument("--quick", action="store_true", help="fast smoke test (writes *_quick files only)")
    ap.add_argument("--k-qubits", type=int, default=6)
    ap.add_argument("--feature-sets", nargs="+", default=None)
    ap.add_argument("--train-sets", nargs="+", choices=["full", "q600"], default=["full", "q600"])
    args = ap.parse_args()

    cls_params = load_json(C.RESULTS_DIR / "classical_best_params.json", "Run Phase 3 first.")
    q_params = load_json(C.RESULTS_DIR / "quantum_best_params.json", "Run Phase 5 first.")
    qubo_data = load_json(C.RESULTS_DIR / "qubo_feature_selection.json", "Run Phase 4 first.")

    if args.quick:
        feature_sets = args.feature_sets or ["no_artifacts"]
        train_sets = ["q600"]
        seeds = [0, 1]
        c_grid = [0.1, 1.0]
        n_lat = 15
    else:
        feature_sets = args.feature_sets or ["no_artifacts", "no_synthetic_no_artifacts", "all", "no_synthetic"]
        train_sets = args.train_sets
        seeds = [0, 1, 2, 3, 4]
        c_grid = META_C_GRID
        n_lat = 30

    partial = args.quick or (args.feature_sets is not None) or set(train_sets) != {"full", "q600"}
    tag = "_quick" if args.quick else ("_partial" if partial else "")

    art_dir = C.MODELS_DIR / f"hybrid{tag}"
    art_dir.mkdir(parents=True, exist_ok=True)
    C.RESULTS_DIR.mkdir(exist_ok=True)

    scaler = joblib.load(C.MODELS_DIR / "scaler_standard.pkl")
    raw_train_df = load_frame("train")
    raw_qtrain_df = load_frame("train_quantum")
    raw_val_df, raw_test_df = load_frame("val"), load_frame("test")
    raw_val = raw_val_df[C.ALL_FEATURES].to_numpy(dtype="float64")
    raw_test = raw_test_df[C.ALL_FEATURES].to_numpy(dtype="float64")
    y_val, y_test = raw_val_df[C.TARGET].to_numpy(), raw_test_df[C.TARGET].to_numpy()

    rows, weight_rows, best_params, registry_entries = [], [], {}, []
    t_start = time.time()

    for fs in feature_sets:
        all_feats = C.FEATURE_SETS[fs]
        q_feats = get_qubo_features(qubo_data, fs, k=args.k_qubits)
        state_cache: dict = {}

        for ts in train_sets:
            # Tune C_meta on val.csv using seed 0 OOF meta-features
            oof_X0, oof_y0, _, comp_val0, _ = build_oof_and_final_components(
                ts, fs, all_feats, q_feats, cls_params, q_params, 0,
                scaler, raw_train_df, raw_qtrain_df, state_cache,
            )
            best_c, best_val_ap = None, -1.0
            for c_val in c_grid:
                ms, mc = fit_meta(oof_X0, oof_y0, c_val, seed=0)
                s_v = mc.predict_proba(ms.transform(comp_val0))[:, 1]
                ap = float(average_precision_score(y_val, s_v))
                if ap > best_val_ap:
                    best_val_ap = ap
                    best_c = c_val

            best_params[f"Hybrid|{fs}|{ts}"] = {
                "C_meta": best_c,
                "val_pr_auc_seed0": best_val_ap,
                "quantum_features": q_feats,
            }

            fig, ax = plt.subplots(figsize=(6.2, 4.8))
            seed0_curves = {}

            for seed in seeds:
                def _run_build():
                    oof_X, oof_y, base_ms, comp_v, comp_t = build_oof_and_final_components(
                        ts, fs, all_feats, q_feats, cls_params, q_params, seed,
                        scaler, raw_train_df, raw_qtrain_df, state_cache,
                    )
                    m_sc, m_cl = fit_meta(oof_X, oof_y, best_c, seed=seed)
                    return oof_X, oof_y, base_ms, comp_v, comp_t, m_sc, m_cl

                t0 = time.perf_counter()
                oof_X, oof_y, base_ms, comp_v, comp_t, m_sc, m_cl = _run_build()
                train_time = time.perf_counter() - t0
                peak_mb = measure_peak_memory(lambda: fit_meta(oof_X, oof_y, best_c, seed=seed)) if seed == seeds[0] else rows[-1]["peak_mem_mb"]

                hw = HybridModelWrapper(
                    feature_set=fs,
                    train_set=ts,
                    feature_names=all_feats,
                    quantum_feature_names=q_feats,
                    xgb_sm=base_ms["xgb"],
                    iforest_sm=base_ms["iforest"],
                    qsvc_sm=base_ms["qsvc"],
                    qsvdd_sm=base_ms["qsvdd"],
                    meta_scaler=m_sc,
                    meta_clf=m_cl,
                )

                s_val = m_cl.predict_proba(m_sc.transform(comp_v))[:, 1]
                thr = calibrate_thresholds(y_val, s_val)
                s_test = m_cl.predict_proba(m_sc.transform(comp_t))[:, 1]
                m = compute_metrics(y_test, s_test, thr["t_flag"])
                lat_mean, lat_med = measure_latency(hw, raw_test, n=n_lat)

                if seed == seeds[0]:
                    assert np.allclose(hw.score(raw_val[:20]), s_val[:20], atol=1e-9), (
                        f"Hybrid cached vs uncached mismatch on {fs}|{ts}"
                    )
                    art_path = art_dir / f"hybrid__{fs}__{ts}.pkl"
                    joblib.dump(hw, art_path)
                    reloaded = joblib.load(art_path)
                    assert np.allclose(reloaded.score(raw_val[:10]), s_val[:10], atol=1e-9)

                    for comp_nm, coef_val in zip(HybridModelWrapper.COMPONENT_NAMES, m_cl.coef_[0]):
                        weight_rows.append({
                            "feature_set": fs,
                            "train_set": ts,
                            "C_meta": best_c,
                            "component": comp_nm,
                            "standardized_coef": float(coef_val),
                        })

                    registry_entries.append({
                        "id": f"Hybrid|{fs}|{ts}",
                        "name": "Hybrid",
                        "family": FAMILY,
                        "supervision": "hybrid (supervised + one-class)",
                        "kind": "hybrid_stack",
                        "score_semantics": (
                            "Train-OOF stacked LogisticRegression over XGBoost, Isolation Forest, "
                            "QSVC, and QSVDD (validation-calibrated thresholds)"
                        ),
                        "artifact": art_path.relative_to(C.ROOT).as_posix(),
                        "feature_set": fs,
                        "train_set": ts,
                        "n_features": len(all_feats),
                        "feature_names": all_feats,
                        "quantum_feature_names": q_feats,
                        "n_qubits": len(q_feats),
                        "thresholds": {
                            "t_flag": thr["t_flag"],
                            "t_high": thr["t_high"],
                            "fpr_target": thr["fpr_target"],
                        },
                        "best_params": {"C_meta": best_c},
                        "seed": seed,
                    })

                    seed0_curves = {
                        "Hybrid (Stacked)": s_test,
                        "XGBoost": comp_t[:, 0],
                        "Isolation Forest": comp_t[:, 1],
                        "QSVC (6q)": comp_t[:, 2],
                        "QSVDD (6q)": comp_t[:, 3],
                    }

                rows.append({
                    "model": "Hybrid",
                    "family": FAMILY,
                    "supervision": "hybrid (supervised + one-class)",
                    "feature_set": fs,
                    "train_set": ts,
                    "seed": seed,
                    "n_train": len(oof_y),
                    "pr_auc": m["pr_auc"],
                    "roc_auc": m["roc_auc"],
                    "recall": m["recall"],
                    "fpr": m["fpr"],
                    "f1": m["f1"],
                    "precision": m["precision"],
                    "accuracy": m["accuracy"],
                    "train_time_s": train_time,
                    "latency_ms_per_tx": lat_mean,
                    "latency_ms_median": lat_med,
                    "n_features": len(all_feats),
                    "peak_mem_mb": peak_mb,
                    "t_flag": thr["t_flag"],
                    "t_high": thr["t_high"],
                    "val_pr_auc": float(average_precision_score(y_val, s_val)),
                })

            for label, sc in seed0_curves.items():
                p, r, _ = precision_recall_curve(y_test, sc)
                lw = 2.2 if "Hybrid" in label else 1.2
                ax.plot(r, p, lw=lw, label=f"{label} (AP={average_precision_score(y_test, sc):.3f})")
            ax.axhline(y_test.mean(), color="grey", ls=":", lw=1)
            ax.set(xlabel="Recall", ylabel="Precision", ylim=(0, 1.02),
                   title=f"Hybrid vs Component PR Curves | {fs} | {ts}")
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(C.RESULTS_DIR / f"hybrid_pr_{ts}_{fs}{tag}.png", dpi=130)
            plt.close(fig)

            w_str = ", ".join(
                f"{r['component']}={r['standardized_coef']:+.2f}"
                for r in weight_rows if r["feature_set"] == fs and r["train_set"] == ts
            )
            print(f"[{time.time() - t_start:6.1f}s] done {ts:4s} | {fs:26s} | C_meta={best_c} | weights: {w_str}", flush=True)

    df = pd.DataFrame(rows)
    w_df = pd.DataFrame(weight_rows)
    df.to_csv(C.RESULTS_DIR / f"benchmark_hybrid{tag}.csv", index=False)
    w_df.to_csv(C.RESULTS_DIR / f"hybrid_weights{tag}.csv", index=False)
    with open(C.RESULTS_DIR / f"hybrid_best_params{tag}.json", "w") as f:
        json.dump(best_params, f, indent=2)
    if not tag:
        upsert_many(registry_entries)

    g = df.groupby(["train_set", "feature_set", "model"])
    table = pd.DataFrame({
        "PR-AUC": g["pr_auc"].apply(lambda s: fmt_ms(s.mean(), s.std())),
        "Recall": g["recall"].apply(lambda s: fmt_ms(s.mean(), s.std())),
        "FPR": g["fpr"].apply(lambda s: fmt_ms(s.mean(), s.std())),
        "F1": g["f1"].apply(lambda s: fmt_ms(s.mean(), s.std())),
        "Lat ms/tx": g["latency_ms_per_tx"].apply(lambda s: fmt_ms(s.mean(), s.std())),
        "t_flag": g["t_flag"].apply(lambda s: f"{s.mean():.3f}"),
        "t_high": g["t_high"].apply(lambda s: f"{s.mean():.3f}"),
    })
    print("\n=========== HYBRID QUANTUM-CLASSICAL BENCHMARK (TEST set, mean±std) ===========")
    print(table.to_string())
    print("\nLearned meta-weights (seed 0, standardized OOF components):")
    print(w_df.pivot(index=["train_set", "feature_set"], columns="component", values="standardized_coef").round(3).to_string())
    print(f"\nSaved to results/: benchmark_hybrid{tag}.csv, hybrid_weights{tag}.csv, hybrid_best_params{tag}.json, hybrid_pr_*{tag}.png")
    print(f"Models saved to: {art_dir.relative_to(C.ROOT).as_posix()}/" +
          ("  (registry updated)" if not tag else "  (registry NOT updated: quick/partial run)"))
    print(f"Total time: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()