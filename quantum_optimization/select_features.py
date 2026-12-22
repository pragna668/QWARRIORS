"""QWARRIORS Phase 4 - QUBO Feature Selection (Exact vs Simulated Annealing vs QAOA).

Run from the project root:
    python quantum_optimization/select_features.py --quick
    python quantum_optimization/select_features.py
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dimod
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dwave.samplers import SimulatedAnnealingSampler
from qiskit import transpile
from qiskit.circuit.library import QAOAAnsatz
from qiskit.primitives import StatevectorEstimator, StatevectorSampler
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

import config as C
from data_utils import load_splits
from quantum_optimization.qubo_builder import (
    build_qubo,
    compute_feature_stats,
    evaluate_qubo,
    exact_qubo_solve,
    qubo_to_ising,
    verify_qubo_ising_equivalence,
)


def solve_simulated_annealing(
    Q: np.ndarray,
    constant_offset: float,
    k: int,
    num_reads: int = 500,
    seed: int = 42,
) -> dict:
    """Quantum-inspired classical solver via dimod + dwave-samplers SimulatedAnnealingSampler."""
    n = Q.shape[0]
    qubo_dict = {
        (i, j): float(Q[i, j])
        for i in range(n)
        for j in range(i, n)
        if abs(Q[i, j]) > 0.0
    }
    bqm = dimod.BinaryQuadraticModel.from_qubo(qubo_dict, offset=constant_offset)
    sampler = SimulatedAnnealingSampler()

    t0 = time.perf_counter()
    sampleset = sampler.sample(bqm, num_reads=num_reads, seed=seed)
    runtime_s = time.perf_counter() - t0

    feasible_samples = []
    for sample, energy in sampleset.data(["sample", "energy"]):
        x = np.array([int(sample[i]) for i in range(n)], dtype=int)
        if int(x.sum()) == k:
            feasible_samples.append((float(energy), x))

    feasible_rate = len(feasible_samples) / float(len(sampleset))
    if feasible_samples:
        feasible_samples.sort(key=lambda item: item[0])
        best_energy, best_x = feasible_samples[0]
        feasible_found = True
    else:
        best_rec = sampleset.first
        best_x = np.array([int(best_rec.sample[i]) for i in range(n)], dtype=int)
        best_energy = float(best_rec.energy)
        feasible_found = False

    return {
        "solver": "Simulated Annealing",
        "family": "Quantum-Inspired Classical",
        "x": best_x,
        "energy": float(best_energy),
        "feasible_found": feasible_found,
        "feasible_rate": float(feasible_rate),
        "runtime_s": float(runtime_s),
    }


def solve_qaoa(
    Q: np.ndarray,
    constant_offset: float,
    k: int,
    reps: int = 2,
    maxiter: int = 120,
    n_starts: int = 3,
    shots: int = 2048,
    seed: int = 42,
) -> dict:
    """Simulated quantum QAOA using Qiskit V2 StatevectorEstimator & StatevectorSampler."""
    n = Q.shape[0]
    h_op, ising_offset = qubo_to_ising(Q, constant_offset)
    verify_qubo_ising_equivalence(Q, constant_offset, h_op, ising_offset, seed=seed)
    raw_ansatz = QAOAAnsatz(cost_operator=h_op, reps=reps, flatten=True)
    ansatz = transpile(
        raw_ansatz,
        basis_gates=["h", "rx", "rz", "rzz", "cx"],
        optimization_level=1,
    )
    assert "PauliEvolution" not in str(ansatz.count_ops()), (
        f"Unsynthesized PauliEvolutionGate left in circuit: {ansatz.count_ops()}"
    )
    estimator = StatevectorEstimator()
    sampler = StatevectorSampler(seed=seed)
    rng = np.random.default_rng(seed)

    def cost_fn(params: np.ndarray) -> float:
        pub = (ansatz, h_op, params)
        res = estimator.run([pub]).result()
        return float(np.asarray(res[0].data.evs).item()) + ising_offset

    t0 = time.perf_counter()
    best_opt_val = float("inf")
    best_params = None

    print(f"    [QAOA] {n}q k={k} p={reps} | gates={dict(ansatz.count_ops())}", flush=True)
    for s_idx in range(n_starts):
        init_params = rng.uniform(0.0, 2.0 * np.pi, size=ansatz.num_parameters)
        opt = minimize(
            cost_fn,
            init_params,
            method="COBYLA",
            options={"maxiter": maxiter},
        )
        print(
            f"      start {s_idx + 1}/{n_starts} elapsed={time.perf_counter() - t0:.1f}s "
            f"(E_exp={float(opt.fun):.4f})",
            flush=True,
        )
        if float(opt.fun) < best_opt_val:
            best_opt_val = float(opt.fun)
            best_params = opt.x
            best_params = opt.x

    meas_circuit = ansatz.copy()
    meas_circuit.measure_all()
    job = sampler.run([(meas_circuit, best_params)], shots=shots)
    counts = job.result()[0].data.meas.get_counts()
    runtime_s = time.perf_counter() - t0

    feasible_shots = 0
    best_feas_x = None
    best_feas_e = float("inf")
    best_any_x = None
    best_any_e = float("inf")

    for bitstring, count in counts.items():
        x = np.array([int(bitstring[n - 1 - i]) for i in range(n)], dtype=int)
        energy = evaluate_qubo(Q, x, constant_offset)
        if energy < best_any_e:
            best_any_e = energy
            best_any_x = x
        if int(x.sum()) == k:
            feasible_shots += int(count)
            if energy < best_feas_e:
                best_feas_e = energy
                best_feas_x = x

    feasible_rate = feasible_shots / float(shots)
    if best_feas_x is not None:
        return {
            "solver": f"QAOA (p={reps})",
            "family": "Simulated Quantum",
            "x": best_feas_x,
            "energy": float(best_feas_e),
            "feasible_found": True,
            "feasible_rate": float(feasible_rate),
            "runtime_s": float(runtime_s),
        }

    return {
        "solver": f"QAOA (p={reps})",
        "family": "Simulated Quantum",
        "x": best_any_x,
        "energy": float(best_any_e),
        "feasible_found": False,
        "feasible_rate": 0.0,
        "runtime_s": float(runtime_s),
    }


def eval_selected_on_val(
    feature_set: str,
    selected_idx: list[int],
    seed: int = 42,
) -> tuple[float, float]:
    """Quick leakage-free validation check (full 3000 & q600 XGBoost PR-AUC on val.csv).
    test.csv is intentionally NOT touched in Phase 4."""
    d_full = load_splits(feature_set, scaled=True, quantum_train=False)
    d_q600 = load_splits(feature_set, scaled=True, quantum_train=True)

    scores = []
    for d in (d_full, d_q600):
        X_tr = d["X_train"][:, selected_idx]
        y_tr = d["y_train"]
        X_val = d["X_val"][:, selected_idx]
        y_val = d["y_val"]
        pos = int((y_tr == 1).sum())
        neg = int((y_tr == 0).sum())
        clf = XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=neg / max(pos, 1),
            eval_metric="logloss",
            random_state=seed,
            n_jobs=-1,
        )
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_val)[:, 1]
        scores.append(float(average_precision_score(y_val, proba)))
    return scores[0], scores[1]


def save_selection_plot(
    df: pd.DataFrame,
    relevance_map: dict[str, pd.Series],
    out_path: Path,
) -> None:
    """Create a 2-panel summary plot: (1) mRMR relevance on no_artifacts + (2) Optimality Gap & Runtime."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # Panel 1: Feature relevance on no_artifacts (or first available feature set)
    target_fs = "no_artifacts" if "no_artifacts" in relevance_map else list(relevance_map.keys())[0]
    rel = relevance_map[target_fs].sort_values(ascending=True)
    axes[0].barh(rel.index, rel.values, color="#3b82f6", alpha=0.85)
    axes[0].set_title(f"Train-Only Feature Relevance (MI)\n[{target_fs}]")
    axes[0].set_xlabel("Normalized Mutual Information (train)")
    axes[0].grid(axis="x", alpha=0.3)

    # Panel 2: Runtime comparison across solvers (log scale)
    sub = df[df["solver"] != "Exact"].copy()
    if len(sub):
        labels = [f"{r['feature_set']}\nk={r['k']}" for _, r in sub.iterrows()]
        solvers = sub["solver"].unique()
        x_pos = np.arange(len(sub["feature_set"].unique()) * len(sub["k"].unique()))
        # Simple grouped view by (feature_set, k, solver)
        piv_rt = sub.pivot_table(
            index=["feature_set", "k"], columns="solver", values="runtime_s", aggfunc="mean"
        )
        piv_rt.plot(kind="bar", ax=axes[1], logy=True)
        axes[1].set_title("QUBO Solver Runtime (CPU, log scale)")
        axes[1].set_ylabel("Wall Time (seconds, log)")
        axes[1].set_xlabel("(feature_set, k)")
        axes[1].tick_params(axis="x", rotation=30)
        axes[1].grid(axis="y", alpha=0.3)
    else:
        axes[1].text(0.5, 0.5, "No solver rows", ha="center", va="center")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="QWARRIORS Phase 4: QUBO Feature Selection")
    parser.add_argument("--quick", action="store_true", help="Fast smoke test (writes *_quick files).")
    parser.add_argument("--k-values", type=int, nargs="+", default=[4, 6, 8], help="Target qubit budgets.")
    parser.add_argument("--primary-k", type=int, default=6, help="Primary feature budget for Phase 5.")
    parser.add_argument("--reps", type=int, default=2, help="QAOA depth p.")
    parser.add_argument("--maxiter", type=int, default=120, help="COBYLA max iterations per start.")
    parser.add_argument("--n-starts", type=int, default=3, help="Random initial angle restarts for QAOA.")
    parser.add_argument("--shots", type=int, default=2048, help="QAOA StatevectorSampler shots.")
    parser.add_argument("--all-qaoa", action="store_true", help="Also run QAOA on 14 & 17 qubits (slow).")
    args = parser.parse_args()

    C.RESULTS_DIR.mkdir(exist_ok=True)
    suffix = "_quick" if args.quick else ""

    if args.quick:
        feature_sets = ["no_artifacts"]
        k_values = [6]
        reps, maxiter, n_starts, shots = 1, 40, 1, 1024
        qaoa_sets = {"no_artifacts"}
    else:
        feature_sets = ["no_artifacts", "no_synthetic_no_artifacts", "all", "no_synthetic"]
        k_values = args.k_values
        reps, maxiter, n_starts, shots = args.reps, args.maxiter, args.n_starts, args.shots
        qaoa_sets = {"no_artifacts", "no_synthetic_no_artifacts"}
        if args.all_qaoa:
            qaoa_sets.update({"all", "no_synthetic"})

    rows = []
    selection_export: dict = {
        "metadata": {
            "seed": C.SEED,
            "primary_k": args.primary_k,
            "alpha": 1.0,
            "beta": 0.5,
            "qaoa_reps": reps,
            "qaoa_shots": shots,
            "note": "All relevance/redundancy stats computed on TRAIN only; val PR-AUC uses val.csv only.",
        },
        "selections": {},
    }
    relevance_map: dict[str, pd.Series] = {}

    for fs in feature_sets:
        data = load_splits(fs, scaled=True, quantum_train=False)
        X_tr, y_tr = data["X_train"], data["y_train"]
        feat_names = data["feature_names"]
        n = len(feat_names)

        stats = compute_feature_stats(X_tr, y_tr, feat_names, seed=C.SEED)
        relevance_map[fs] = pd.Series(stats["relevance"], index=feat_names)
        selection_export["selections"][fs] = {}

        print(f"\n=== Feature Set: {fs} (n={n} candidate features) ===")
        for k in k_values:
            if k >= n:
                print(f"  [skip k={k}: requires k < n={n}]")
                continue

            Q, offset, penalty = build_qubo(stats["relevance"], stats["redundancy"], k=k, alpha=1.0, beta=0.5)

            # 1. Exact Brute-Force Reference
            t0 = time.perf_counter()
            exact_x, exact_e, _, _ = exact_qubo_solve(Q, offset, k=k)
            exact_rt = time.perf_counter() - t0
            solvers_out = [{
                "solver": "Exact",
                "family": "Classical Exact",
                "x": exact_x,
                "energy": exact_e,
                "feasible_found": True,
                "feasible_rate": 1.0,
                "runtime_s": float(exact_rt),
            }]

            # 2. Simulated Annealing (Quantum-Inspired Classical)
            sa_out = solve_simulated_annealing(Q, offset, k=k, num_reads=500, seed=C.SEED)
            solvers_out.append(sa_out)

            # 3. QAOA (Simulated Quantum)
            if fs in qaoa_sets:
                qaoa_out = solve_qaoa(
                    Q, offset, k=k, reps=reps, maxiter=maxiter, n_starts=n_starts, shots=shots, seed=C.SEED
                )
                solvers_out.append(qaoa_out)

            k_key = str(k)
            selection_export["selections"][fs][k_key] = {}

            for res in solvers_out:
                sel_idx = [int(i) for i in np.where(res["x"] == 1)[0]]
                sel_names = [feat_names[i] for i in sel_idx]
                val_full, val_q600 = eval_selected_on_val(fs, sel_idx, seed=C.SEED)
                gap = float(res["energy"] - exact_e)

                rows.append({
                    "feature_set": fs,
                    "n_total_features": n,
                    "k_target": k,
                    "k_selected": len(sel_names),
                    "solver": res["solver"],
                    "family": res["family"],
                    "qubo_energy": round(res["energy"], 6),
                    "exact_energy": round(exact_e, 6),
                    "optimality_gap": round(gap, 6),
                    "feasible_found": bool(res["feasible_found"]),
                    "feasible_rate": round(res["feasible_rate"], 4),
                    "runtime_s": round(res["runtime_s"], 4),
                    "val_pr_auc_xgb_full": round(val_full, 4),
                    "val_pr_auc_xgb_q600": round(val_q600, 4),
                    "selected_features": "|".join(sel_names),
                })

                selection_export["selections"][fs][k_key][res["solver"]] = {
                    "family": res["family"],
                    "indices": sel_idx,
                    "features": sel_names,
                    "qubo_energy": float(res["energy"]),
                    "optimality_gap": gap,
                    "feasible_found": bool(res["feasible_found"]),
                    "val_pr_auc_xgb_full": val_full,
                    "val_pr_auc_xgb_q600": val_q600,
                }

                print(
                    f"  k={k} | {res['solver']:20s} ({res['family']:26s}) | "
                    f"E={res['energy']:7.4f} (gap={gap:6.4f}) | feas={res['feasible_rate']*100:5.1f}% | "
                    f"t={res['runtime_s']:6.2f}s | val_PRAUC(full/q600)={val_full:.3f}/{val_q600:.3f} | "
                    f"{sel_names}"
                )

    out_df = pd.DataFrame(rows)
    csv_path = C.RESULTS_DIR / f"qubo_comparison{suffix}.csv"
    json_path = C.RESULTS_DIR / f"qubo_feature_selection{suffix}.json"
    plot_path = C.RESULTS_DIR / f"qubo_selection_plot{suffix}.png"

    out_df.to_csv(csv_path, index=False)
    with open(json_path, "w") as f:
        json.dump(selection_export, f, indent=2)

    # Pivot helper needs column 'k'
    plot_df = out_df.rename(columns={"k_target": "k"})
    save_selection_plot(plot_df, relevance_map, plot_path)

    print(f"\nSaved:\n  {csv_path}\n  {json_path}\n  {plot_path}")


if __name__ == "__main__":
    main()