"""
QWARRIORS Phase 5 - Simulated Quantum Models (QSVC, QSVDD, VQC) + Classical Kernel Counterparts
(RBF-SVM, One-Class SVM) on Phase 4 QUBO-selected features (k=6 qubits, q600 training subset).

Run from the project root:
    python quantum_ml/train_quantum.py --quick      # fast smoke test (writes *_quick files only)
    python quantum_ml/train_quantum.py              # full benchmark & updates models/registry.json
"""
import argparse
import itertools
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

warnings.filterwarnings("ignore", message=".*probability.*deprecated.*", category=FutureWarning)

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.svm import SVC, OneClassSVM

import config as C
from data_utils import load_frame, load_splits
from evaluation.metrics import (
    calibrate_thresholds,
    compute_metrics,
    measure_latency,
    measure_peak_memory,
)
from model_wrapper import KIND_ANOMALY_IF, KIND_PROBA, ScoredModel, sigmoid_scale
from quantum_ml.quantum_estimators import (
    QSVCWrapper,
    QSVDDWrapper,
    VQCWrapper,
    build_feature_map,
    encode_states,
)
from registry import upsert_many

FULL_GRIDS = {
    "QSVC": {"C": [0.1, 1.0, 10.0], "fm_reps": [1, 2], "angle_scale": [0.1, 0.25, 0.5]},
    "QSVDD": {"nu": [0.03, 0.05, 0.10], "fm_reps": [1, 2], "angle_scale": [0.1, 0.25, 0.5]},
    "VQC": {
        "fm_reps": [1],
        "ansatz_reps": [2],
        "angle_scale": [0.1, 0.25],
        "readout": ["local_q0", "parity"],
        "maxiter": [120],
        "n_starts": [1],
    },
    "RBF-SVM": {"C": [0.1, 1.0, 10.0], "gamma": ["scale", 0.1, 0.5]},
    "One-Class SVM": {"nu": [0.03, 0.05, 0.10], "gamma": ["scale", 0.1, 0.5]},
}
QUICK_GRIDS = {
    "QSVC": {"C": [1.0], "fm_reps": [1], "angle_scale": [0.1]},
    "QSVDD": {"nu": [0.05], "fm_reps": [1], "angle_scale": [0.1]},
    "VQC": {
        "fm_reps": [1],
        "ansatz_reps": [2],
        "angle_scale": [0.25],
        "readout": ["local_q0"],
        "maxiter": [120],
        "n_starts": [1],
    },
    "RBF-SVM": {"C": [1.0], "gamma": ["scale"]},
    "One-Class SVM": {"nu": [0.05], "gamma": ["scale"]},
}

FAMILY = {
    "QSVC": "Simulated Quantum",
    "QSVDD": "Simulated Quantum",
    "VQC": "Simulated Quantum",
    "RBF-SVM": "Classical ML",
    "One-Class SVM": "Classical ML",
}
KIND = {
    "QSVC": KIND_PROBA,
    "QSVDD": KIND_ANOMALY_IF,
    "VQC": KIND_PROBA,
    "RBF-SVM": KIND_PROBA,
    "One-Class SVM": KIND_ANOMALY_IF,
}
SUPERVISION = {
    "QSVC": "supervised",
    "QSVDD": "one-class (legit only)",
    "VQC": "supervised",
    "RBF-SVM": "supervised",
    "One-Class SVM": "one-class (legit only)",
}
SCORE_SEMANTICS = {
    "QSVC": "Platt-calibrated SVM probability on ZZFeatureMap statevector fidelity kernel",
    "QSVDD": "One-class quantum fidelity anomaly score mapped to (0,1) via train z-score sigmoid; NOT a probability",
    "VQC": "Exact statevector readout probability from ZZFeatureMap + RealAmplitudes variational circuit",
    "RBF-SVM": "Platt-calibrated SVM probability on classical RBF kernel (counterpart to QSVC)",
    "One-Class SVM": "Classical RBF one-class anomaly score mapped to (0,1) via train z-score sigmoid; NOT a probability",
}


def expand(grid: dict):
    keys = list(grid)
    for vals in itertools.product(*[grid[k] for k in keys]):
        yield dict(zip(keys, vals))


def slug(text: str) -> str:
    return text.lower().replace(" ", "_").replace("-", "_")


def load_qubo_features(feature_set: str, k: int = 6) -> list[str]:
    qpath = C.RESULTS_DIR / "qubo_feature_selection.json"
    if not qpath.exists():
        raise FileNotFoundError(
            f"Missing {qpath}. Run full Phase 4 first: python quantum_optimization/select_features.py"
        )
    with open(qpath) as f:
        data = json.load(f)
    fs_block = data["selections"].get(feature_set, {}).get(str(k), {})
    for preferred in ("Simulated Annealing", "Exact", "QAOA (p=2)"):
        if preferred in fs_block:
            return list(fs_block[preferred]["features"])
    raise KeyError(f"No k={k} QUBO selection found for '{feature_set}' in {qpath}")


def build_estimator(name: str, params: dict, seed: int):
    if name == "QSVC":
        return QSVCWrapper(**params, seed=seed)
    if name == "QSVDD":
        return QSVDDWrapper(**params, seed=seed)
    if name == "VQC":
        return VQCWrapper(**params, seed=seed)
    if name == "RBF-SVM":
        return SVC(kernel="rbf", C=params["C"], gamma=params["gamma"],
                   class_weight="balanced", probability=True, random_state=seed)
    if name == "One-Class SVM":
        return OneClassSVM(kernel="rbf", nu=params["nu"], gamma=params["gamma"])
    raise KeyError(name)


def get_cached_states(cache: dict, n_qubits: int, fm_reps: int, angle_scale: float,
                      Xtr: np.ndarray, Xva: np.ndarray, Xte: np.ndarray):
    key = (n_qubits, fm_reps, float(angle_scale))
    if key not in cache:
        _, fm_circ, fm_params = build_feature_map(n_qubits, fm_reps)
        cache[key] = (
            encode_states(fm_circ, fm_params, Xtr, angle_scale),
            encode_states(fm_circ, fm_params, Xva, angle_scale),
            encode_states(fm_circ, fm_params, Xte, angle_scale),
        )
    return cache[key]


def fit_model(name: str, params: dict, seed: int, Xtr: np.ndarray, ytr: np.ndarray,
              phi_tr: np.ndarray | None = None):
    est = build_estimator(name, params, seed)
    t0 = time.perf_counter()
    if name == "One-Class SVM":
        est.fit(Xtr[ytr == 0])
    elif FAMILY[name] == "Simulated Quantum":
        est.fit(Xtr, ytr, precomputed_states=phi_tr)
    else:
        est.fit(Xtr, ytr)
    dt = time.perf_counter() - t0

    norm = None
    if KIND[name] == KIND_ANOMALY_IF:
        if FAMILY[name] == "Simulated Quantum":
            raw = -est.score_samples(Xtr, precomputed_states=phi_tr)
        else:
            raw = -est.score_samples(Xtr)
        sd = float(raw.std())
        norm = (float(raw.mean()), sd if sd > 0 else 1.0)
    return est, norm, dt


def raw_scores_scaled(name: str, est, Xs: np.ndarray, phi: np.ndarray | None = None) -> np.ndarray:
    if FAMILY[name] == "Simulated Quantum":
        if KIND[name] == KIND_PROBA:
            return est.predict_proba(Xs, precomputed_states=phi)[:, 1]
        return -est.score_samples(Xs, precomputed_states=phi)
    if KIND[name] == KIND_PROBA:
        return est.predict_proba(Xs)[:, 1]
    return -est.score_samples(Xs)


def tune(name: str, grid: dict, Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray,
         yva: np.ndarray, Xte: np.ndarray, state_cache: dict):
    best = None
    n_qubits = Xtr.shape[1]
    for params in expand(grid):
        phi_tr = phi_va = None
        if FAMILY[name] == "Simulated Quantum":
            phi_tr, phi_va, _ = get_cached_states(
                state_cache, n_qubits, params["fm_reps"], params["angle_scale"], Xtr, Xva, Xte
            )
        est, _, _ = fit_model(name, params, 0, Xtr, ytr, phi_tr=phi_tr)
        ap = float(average_precision_score(yva, raw_scores_scaled(name, est, Xva, phi=phi_va)))
        if best is None or ap > best[0]:
            best = (ap, params)
    return best[1], best[0]


def fmt_ms(mean: float, std: float) -> str:
    return f"{mean:.3f}±{0.0 if pd.isna(std) else std:.3f}"


def main():
    ap = argparse.ArgumentParser(description="QWARRIORS Phase 5: Quantum ML & Kernel Counterparts")
    ap.add_argument("--quick", action="store_true", help="tiny grids, 2 seeds; writes *_quick files only")
    ap.add_argument("--k-qubits", type=int, default=6, help="QUBO feature budget (4..8)")
    ap.add_argument("--feature-sets", nargs="+", default=None)
    ap.add_argument("--models", nargs="+", default=None)
    args = ap.parse_args()

    if args.quick:
        feature_sets = args.feature_sets or ["no_artifacts"]
        grids = QUICK_GRIDS
        seeds = [0, 1]
        n_lat = 20
    else:
        feature_sets = args.feature_sets or ["no_artifacts", "no_synthetic_no_artifacts", "all", "no_synthetic"]
        grids = FULL_GRIDS
        seeds = [0, 1, 2, 3, 4]
        n_lat = 30

    model_names = args.models or list(grids)
    partial = args.quick or (args.feature_sets is not None) or (args.models is not None)
    tag = "_quick" if args.quick else ("_partial" if partial else "")

    art_dir = C.MODELS_DIR / f"quantum{tag}"
    art_dir.mkdir(parents=True, exist_ok=True)
    C.RESULTS_DIR.mkdir(exist_ok=True)

    scaler = joblib.load(C.MODELS_DIR / "scaler_standard.pkl")
    raw_val_df, raw_test_df = load_frame("val"), load_frame("test")
    raw_val = raw_val_df[C.ALL_FEATURES].to_numpy(dtype="float64")
    raw_test = raw_test_df[C.ALL_FEATURES].to_numpy(dtype="float64")
    y_val, y_test = raw_val_df[C.TARGET].to_numpy(), raw_test_df[C.TARGET].to_numpy()

    rows, best_params, registry_entries, curves = [], {}, [], {}
    t_start = time.time()

    for fs in feature_sets:
        selected_feats = load_qubo_features(fs, k=args.k_qubits)
        d = load_splits(fs, scaled=True, quantum_train=True)
        col_idx = [d["feature_names"].index(f) for f in selected_feats]
        Xtr = d["X_train"][:, col_idx]
        ytr = d["y_train"]
        Xva = d["X_val"][:, col_idx]
        Xte = d["X_test"][:, col_idx]
        assert np.array_equal(d["y_val"], y_val) and np.array_equal(d["y_test"], y_test)

        state_cache: dict = {}
        print(f"\n=== Feature Set: {fs} | {len(selected_feats)} qubits -> {selected_feats} ===", flush=True)

        for name in model_names:
            params, val_ap_tuned = tune(name, grids[name], Xtr, ytr, Xva, y_val, Xte, state_cache)
            best_params[f"{name}|{fs}|q600"] = {"params": params, "val_pr_auc_seed0": val_ap_tuned}

            phi_tr = phi_va = phi_te = None
            if FAMILY[name] == "Simulated Quantum":
                phi_tr, phi_va, phi_te = get_cached_states(
                    state_cache, len(selected_feats), params["fm_reps"], params["angle_scale"], Xtr, Xva, Xte
                )

            peak_mb = measure_peak_memory(lambda: fit_model(name, params, 0, Xtr, ytr, phi_tr=phi_tr))

            for seed in seeds:
                est, norm, train_time = fit_model(name, params, seed, Xtr, ytr, phi_tr=phi_tr)
                sm = ScoredModel(
                    name, FAMILY[name], KIND[name], est, selected_feats,
                    scaler.mean_, scaler.scale_, norm,
                )

                s_val_raw = raw_scores_scaled(name, est, Xva, phi=phi_va)
                s_val = s_val_raw if KIND[name] == KIND_PROBA else sigmoid_scale(s_val_raw, *norm)
                thr = calibrate_thresholds(y_val, s_val)

                s_test_raw = raw_scores_scaled(name, est, Xte, phi=phi_te)
                s_test = s_test_raw if KIND[name] == KIND_PROBA else sigmoid_scale(s_test_raw, *norm)
                m = compute_metrics(y_test, s_test, thr["t_flag"])

                lat_mean, lat_med = measure_latency(sm, raw_test, n=n_lat)
                n_sv = getattr(est, "n_support_vectors_", len(getattr(est, "support_", [])))

                if seed == seeds[0]:
                    assert np.allclose(sm.score(raw_val[:20]), s_val[:20], atol=1e-9), (
                        f"Cached vs uncached wrapper mismatch for {name}|{fs}|q600"
                    )
                    art_path = art_dir / f"{slug(name)}__{fs}__q600.pkl"
                    joblib.dump(sm, art_path)
                    reloaded = joblib.load(art_path)
                    assert np.allclose(reloaded.score(raw_val[:10]), s_val[:10], atol=1e-9)

                    registry_entries.append({
                        "id": f"{name}|{fs}|q600",
                        "name": name,
                        "family": FAMILY[name],
                        "supervision": SUPERVISION[name],
                        "kind": KIND[name],
                        "score_semantics": SCORE_SEMANTICS[name],
                        "artifact": art_path.relative_to(C.ROOT).as_posix(),
                        "feature_set": fs,
                        "train_set": "q600",
                        "n_features": len(selected_feats),
                        "feature_names": selected_feats,
                        "n_qubits": len(selected_feats) if FAMILY[name] == "Simulated Quantum" else 0,
                        "n_support_vectors": int(n_sv) if n_sv else None,
                        "thresholds": {
                            "t_flag": thr["t_flag"],
                            "t_high": thr["t_high"],
                            "fpr_target": thr["fpr_target"],
                        },
                        "best_params": params,
                        "seed": seed,
                    })
                    curves.setdefault(fs, {})[name] = s_test

                rows.append({
                    "model": name,
                    "family": FAMILY[name],
                    "supervision": SUPERVISION[name],
                    "feature_set": fs,
                    "train_set": "q600",
                    "seed": seed,
                    "n_train": len(ytr),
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
                    "n_features": len(selected_feats),
                    "peak_mem_mb": peak_mb,
                    "n_support_vectors": int(n_sv) if n_sv else 0,
                    "t_flag": thr["t_flag"],
                    "t_high": thr["t_high"],
                    "val_pr_auc": float(average_precision_score(y_val, s_val)),
                })

            print(
                f"[{time.time() - t_start:6.1f}s] done q600 | {fs:26s} | {name:14s} | "
                f"sv={n_sv or '-':>3} | params={params}",
                flush=True,
            )

    df = pd.DataFrame(rows)
    df.to_csv(C.RESULTS_DIR / f"benchmark_quantum{tag}.csv", index=False)
    with open(C.RESULTS_DIR / f"quantum_best_params{tag}.json", "w") as f:
        json.dump(best_params, f, indent=2, default=str)
    if not tag:
        upsert_many(registry_entries)

    for fs, model_scores in curves.items():
        fig, ax = plt.subplots(figsize=(6.5, 5))
        for nm, sc in model_scores.items():
            p, r, _ = precision_recall_curve(y_test, sc)
            ls = "-" if FAMILY[nm] == "Simulated Quantum" else "--"
            ax.plot(r, p, ls=ls, label=f"{nm} [{FAMILY[nm]}] (AP={average_precision_score(y_test, sc):.3f})")
        ax.axhline(y_test.mean(), color="grey", ls=":", lw=1, label=f"chance ({y_test.mean():.2f})")
        ax.set(
            xlabel="Recall",
            ylabel="Precision",
            ylim=(0, 1.02),
            title=f"Test PR curves (6 QUBO features) | {fs} | q600 | seed 0",
        )
        ax.legend(fontsize=7.5)
        fig.tight_layout()
        fig.savefig(C.RESULTS_DIR / f"quantum_pr_q600_{fs}{tag}.png", dpi=130)
        plt.close(fig)

    g = df.groupby(["feature_set", "family", "model"])
    table = pd.DataFrame({
        "PR-AUC": g["pr_auc"].apply(lambda s: fmt_ms(s.mean(), s.std())),
        "Recall": g["recall"].apply(lambda s: fmt_ms(s.mean(), s.std())),
        "FPR": g["fpr"].apply(lambda s: fmt_ms(s.mean(), s.std())),
        "F1": g["f1"].apply(lambda s: fmt_ms(s.mean(), s.std())),
        "Lat ms/tx": g["latency_ms_per_tx"].apply(lambda s: fmt_ms(s.mean(), s.std())),
        "Train s": g["train_time_s"].apply(lambda s: f"{s.mean():.2f}"),
    })
    print("\n=========== QUANTUM & KERNEL BENCHMARK (TEST set, 6 qubits, q600) ===========")
    print(table.to_string())
    print(f"\nSaved to results/: benchmark_quantum{tag}.csv, quantum_best_params{tag}.json, quantum_pr_q600_*{tag}.png")
    print(
        f"Models saved to: {art_dir.relative_to(C.ROOT).as_posix()}/"
        + ("  (registry updated)" if not tag else "  (registry NOT updated: quick/partial run)")
    )
    print(f"Total time: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()