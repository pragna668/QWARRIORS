"""
QWARRIORS Phase 7 - Unified Comparative Benchmark, Charts, and Scientific Analysis.

Consolidates Phase 3 (classical), Phase 5 (quantum + classical kernel counterparts), and
Phase 6 (hybrid) benchmarks, computes prevalence-adjusted precision at PaySim's true 0.1291%
fraud rate, verifies all registry.json artifacts, generates 5 figures, and writes a
measurement-only scientific findings summary.

Run from the project root:
    python evaluation/run_benchmark.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

import config as C
from data_utils import load_frame
from evaluation.metrics import compute_metrics
from registry import load_registry

ARENA_CORE_MODELS = [
    "Logistic Regression",
    "Random Forest",
    "XGBoost",
    "Isolation Forest",
    "QSVC",
    "QSVDD",
    "VQC",
    "Hybrid",
]
ALL_MODELS_ORDER = [
    "Logistic Regression",
    "Random Forest",
    "XGBoost",
    "Isolation Forest",
    "RBF-SVM",
    "One-Class SVM",
    "QSVC",
    "QSVDD",
    "VQC",
    "Hybrid",
]
FAMILY_PALETTE = {
    "Classical ML": "#3b82f6",
    "Simulated Quantum": "#8b5cf6",
    "Hybrid (Simulated Quantum + Classical)": "#10b981",
}
REAL_PAYSIM_PREVALENCE = 0.001291  # 8,213 / 6,362,620 measured in Phase 2


def require_csv(path: Path, hint: str) -> pd.DataFrame:
    if not path.exists():
        sys.exit(f"[ERROR] Missing required file:\n  {path}\n{hint}")
    return pd.read_csv(path)


def bayes_precision(recall: float, fpr: float, prevalence: float = REAL_PAYSIM_PREVALENCE) -> float:
    """Adjust precision from enriched benchmark (10%) to true prevalence using Bayes' theorem."""
    tp_rate = prevalence * recall
    fp_rate = (1.0 - prevalence) * fpr
    denom = tp_rate + fp_rate
    return float(tp_rate / denom) if denom > 0.0 else 0.0


def fmt_ms(mean: float, std: float, digits: int = 3) -> str:
    s = 0.0 if pd.isna(std) else std
    return f"{mean:.{digits}f}±{s:.{digits}f}"


def load_and_consolidate() -> pd.DataFrame:
    df_cls = require_csv(
        C.RESULTS_DIR / "benchmark_classical.csv",
        "Run full Phase 3 first: python classical_ml/train_classical.py",
    )
    df_qnt = require_csv(
        C.RESULTS_DIR / "benchmark_quantum.csv",
        "Run full Phase 5 first: python quantum_ml/train_quantum.py",
    )
    df_hyb = require_csv(
        C.RESULTS_DIR / "benchmark_hybrid.csv",
        "Run full Phase 6 first: python hybrid_model/train_hybrid.py",
    )

    common_cols = [
        "model", "family", "supervision", "feature_set", "train_set", "seed",
        "n_train", "pr_auc", "roc_auc", "recall", "fpr", "f1", "precision",
        "accuracy", "train_time_s", "latency_ms_per_tx", "latency_ms_median",
        "n_features", "peak_mem_mb", "t_flag", "t_high", "val_pr_auc",
    ]
    df = pd.concat([df_cls[common_cols], df_qnt[common_cols], df_hyb[common_cols]], ignore_index=True)
    df["is_arena_core"] = df["model"].isin(ARENA_CORE_MODELS)
    df["precision_at_paysim_013pct"] = [
        bayes_precision(r, f, REAL_PAYSIM_PREVALENCE) for r, f in zip(df["recall"], df["fpr"])
    ]
    return df


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["model", "family", "supervision", "feature_set", "train_set", "is_arena_core", "n_features"]
    metrics = [
        "pr_auc", "roc_auc", "recall", "fpr", "f1", "precision",
        "precision_at_paysim_013pct", "accuracy", "train_time_s",
        "latency_ms_per_tx", "peak_mem_mb",
    ]
    agg_dict = {}
    for m in metrics:
        agg_dict[f"{m}_mean"] = (m, "mean")
        agg_dict[f"{m}_std"] = (m, "std")
    agg_dict["n_seeds"] = ("seed", "count")

    summary = df.groupby(group_cols, as_index=False).agg(**agg_dict)
    for col in summary.columns:
        if col.endswith("_std"):
            summary[col] = summary[col].fillna(0.0)
    return summary


def plot_arena_bars(summary: pd.DataFrame, out_path: Path) -> None:
    """Figure 1: Matched-budget (q600) PR-AUC and Latency across models on artifact-free sets."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    target_sets = ["no_artifacts", "no_synthetic_no_artifacts"]

    for row_idx, fs in enumerate(target_sets):
        sub = summary[(summary["feature_set"] == fs) & (summary["train_set"] == "q600")].copy()
        order = [m for m in ALL_MODELS_ORDER if m in set(sub["model"])]
        sub["model"] = pd.Categorical(sub["model"], categories=order, ordered=True)
        sub = sub.sort_values("model")
        colors = [FAMILY_PALETTE.get(f, "#64748b") for f in sub["family"]]

        # Left: PR-AUC with std error bars
        ax_l = axes[row_idx, 0]
        ax_l.bar(sub["model"], sub["pr_auc_mean"], yerr=sub["pr_auc_std"], capsize=3, color=colors, alpha=0.9)
        ax_l.axhline(0.10, color="#94a3b8", ls="--", lw=1, label="Chance (0.10)")
        ax_l.set_ylim(0, 1.05)
        ax_l.set_ylabel("Test PR-AUC")
        ax_l.set_title(f"Matched-Budget (q600) Test PR-AUC | {fs}")
        ax_l.tick_params(axis="x", rotation=32)
        ax_l.grid(axis="y", alpha=0.25)

        # Right: Inference Latency (log scale)
        ax_r = axes[row_idx, 1]
        ax_r.bar(sub["model"], sub["latency_ms_per_tx_mean"], yerr=sub["latency_ms_per_tx_std"],
                 capsize=3, color=colors, alpha=0.9)
        ax_r.set_yscale("log")
        ax_r.set_ylabel("Latency ms/tx (log scale)")
        ax_r.set_title(f"Single-Transaction CPU Inference Latency | {fs}")
        ax_r.tick_params(axis="x", rotation=32)
        ax_r.grid(axis="y", alpha=0.25)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_PALETTE.values()]
    fig.legend(handles, FAMILY_PALETTE.keys(), loc="upper center", ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_ablation_heatmap(summary: pd.DataFrame, out_path: Path) -> None:
    """Figure 2: PR-AUC heatmap across all 4 feature sets (q600 matched budget)."""
    sub = summary[summary["train_set"] == "q600"].copy()
    fs_order = ["all", "no_synthetic", "no_artifacts", "no_synthetic_no_artifacts"]
    piv = sub.pivot(index="model", columns="feature_set", values="pr_auc_mean")
    piv = piv.reindex(index=[m for m in ALL_MODELS_ORDER if m in piv.index],
                      columns=[f for f in fs_order if f in piv.columns])

    fig, ax = plt.subplots(figsize=(9.5, 6))
    sns.heatmap(piv, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0.4, vmax=1.0, linewidths=0.5, ax=ax)
    ax.set_title("Ablation Heatmap: Mean Test PR-AUC (q600, 5 seeds)\nNote: all/no_synthetic saturate from PaySim artifacts")
    ax.set_xlabel("Feature Set")
    ax.set_ylabel("Model")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_hybrid_weights(out_path: Path) -> None:
    """Figure 5: Learned Hybrid OOF Meta-Weights across feature sets and training regimes."""
    w_path = C.RESULTS_DIR / "hybrid_weights.csv"
    if not w_path.exists():
        return
    w_df = pd.read_csv(w_path)
    piv = w_df.pivot(index=["train_set", "feature_set"], columns="component", values="standardized_coef")
    ax = piv.plot(kind="barh", figsize=(9.5, 5.2), width=0.75)
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_title("Hybrid Meta-Learner Learned Standardized Weights (Seed 0, Train OOF)")
    ax.set_xlabel("Logistic Regression Coefficient (Standardized OOF Score)")
    ax.set_ylabel("(train_set, feature_set)")
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def evaluate_registry_and_plot_curves(cm_path: Path, curves_path: Path) -> list[dict]:
    """Verify every model in registry.json loads & scores test.csv; plot Arena curves on no_artifacts|q600."""
    reg = load_registry()
    raw_test_df = load_frame("test")
    X_test_raw = raw_test_df[C.ALL_FEATURES].to_numpy(dtype="float64")
    y_test = raw_test_df[C.TARGET].to_numpy()

    by_id = {m["id"]: m for m in reg["models"]}
    if not by_id:
        sys.exit("[ERROR] models/registry.json is empty.")

    # Verify every registered artifact loads cleanly
    verified_count = 0
    for mid, meta in by_id.items():
        art_file = C.ROOT / meta["artifact"]
        if not art_file.exists():
            raise FileNotFoundError(f"Registry artifact missing: {art_file}")
        mdl = joblib.load(art_file)
        s_probe = mdl.score(X_test_raw[:5])
        assert s_probe.shape == (5,) and np.all(np.isfinite(s_probe)), f"Bad output from {mid}"
        verified_count += 1
    print(f"Verified {verified_count} model artifacts in models/registry.json load and score cleanly.")

    # Plot Confusion Matrices & ROC/PR curves for the 8 core Arena models on no_artifacts|q600
    fig_cm, axes_cm = plt.subplots(2, 4, figsize=(15, 7.2))
    fig_cv, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(13, 5.4))
    arena_records = []

    for idx, model_name in enumerate(ARENA_CORE_MODELS):
        mid = f"{model_name}|no_artifacts|q600"
        meta = by_id[mid]
        mdl = joblib.load(C.ROOT / meta["artifact"])
        scores = mdl.score(X_test_raw)
        thr = meta["thresholds"]["t_flag"]
        m = compute_metrics(y_test, scores, thr)
        arena_records.append({"id": mid, **m})

        # Confusion matrix
        pred = (scores >= thr).astype(int)
        cm = confusion_matrix(y_test, pred)
        ax_c = axes_cm.flat[idx]
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax_c,
                    xticklabels=["Legit", "Fraud"], yticklabels=["Legit", "Fraud"])
        ax_c.set_title(f"{model_name}\nPR-AUC={m['pr_auc']:.3f} | F1={m['f1']:.3f}", fontsize=9.5)
        ax_c.set_xlabel("Predicted")
        ax_c.set_ylabel("Actual")

        # PR & ROC curves
        color = FAMILY_PALETTE.get(meta["family"], "#475569")
        p_c, r_c, _ = precision_recall_curve(y_test, scores)
        ax_pr.plot(r_c, p_c, lw=1.8, label=f"{model_name} (AP={m['pr_auc']:.3f})")
        fpr_c, tpr_c, _ = roc_curve(y_test, scores)
        ax_roc.plot(fpr_c, tpr_c, lw=1.8, label=f"{model_name} (AUC={m['roc_auc']:.3f})")

    fig_cm.suptitle("Test Confusion Matrices (8 Core Arena Models | no_artifacts | q600 | Seed 0)", fontsize=12)
    fig_cm.tight_layout()
    fig_cm.savefig(cm_path, dpi=150)
    plt.close(fig_cm)

    ax_pr.axhline(y_test.mean(), color="grey", ls=":", lw=1, label=f"Chance ({y_test.mean():.2f})")
    ax_pr.set(xlabel="Recall", ylabel="Precision", ylim=(0, 1.02),
              title="8-Model Arena PR Curves (no_artifacts | q600 | Seed 0)")
    ax_pr.legend(fontsize=8)
    ax_pr.grid(alpha=0.25)

    ax_roc.plot([0, 1], [0, 1], color="grey", ls=":", lw=1)
    ax_roc.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
               title="8-Model Arena ROC Curves (no_artifacts | q600 | Seed 0)")
    ax_roc.legend(fontsize=8)
    ax_roc.grid(alpha=0.25)

    fig_cv.tight_layout()
    fig_cv.savefig(curves_path, dpi=150)
    plt.close(fig_cv)
    return arena_records


def write_scientific_findings(df: pd.DataFrame, summary: pd.DataFrame, out_path: Path) -> None:
    """Write a strictly measurement-driven summary (no fabricated claims)."""
    lines = [
        "# QWARRIORS Phase 7: Automated Scientific Findings Summary",
        "",
        "> **Scope & Disclosure:** All quantum classifiers (QSVC, QSVDD, VQC) and QAOA executed on local CPU statevector/shot simulators, not real QPU hardware. Simulated Annealing (QUBO) is quantum-inspired classical optimization. The benchmark subset uses 10% fraud enrichment (PaySim raw rate is 0.1291%), and `no_artifacts` includes 3 synthetic UPI context features (`syn_*`).",
        "",
        "## 1. Matched-Budget (`q600`) Comparison on Artifact-Free Sets",
        "",
    ]
    for fs in ("no_artifacts", "no_synthetic_no_artifacts"):
        sub = summary[(summary["feature_set"] == fs) & (summary["train_set"] == "q600")].sort_values(
            "pr_auc_mean", ascending=False
        )
        lines.append(f"### Feature Set: `{fs}`")
        lines.append("| Model | Family | Features | PR-AUC | Recall | FPR | F1 | Prec @ 10% | Prec @ 0.129% | Lat (ms/tx) |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for _, r in sub.iterrows():
            lines.append(
                f"| {r['model']} | {r['family']} | {int(r['n_features'])} | "
                f"{r['pr_auc_mean']:.3f}±{r['pr_auc_std']:.3f} | "
                f"{r['recall_mean']:.3f}±{r['recall_std']:.3f} | "
                f"{r['fpr_mean']:.3f}±{r['fpr_std']:.3f} | "
                f"{r['f1_mean']:.3f}±{r['f1_std']:.3f} | "
                f"{r['precision_mean']:.3f} | "
                f"{r['precision_at_paysim_013pct_mean']:.3f} | "
                f"{r['latency_ms_per_tx_mean']:.2f} |"
            )
        lines.append("")

    # Full vs q600 check for Hybrid & XGBoost
    lines.append("## 2. Full (3,000 rows) vs. Matched-Budget (`q600`) for Classical & Hybrid")
    lines.append("| Model | Feature Set | Train Set | PR-AUC | F1 | Lat (ms/tx) |")
    lines.append("| :--- | :--- | :--- | ---: | ---: | ---: |")
    sub2 = summary[summary["model"].isin(["XGBoost", "Hybrid"]) & summary["feature_set"].isin(
        ["no_artifacts", "no_synthetic_no_artifacts"]
    )].sort_values(["feature_set", "model", "train_set"])
    for _, r in sub2.iterrows():
        lines.append(
            f"| {r['model']} | {r['feature_set']} | {r['train_set']} | "
            f"{r['pr_auc_mean']:.3f}±{r['pr_auc_std']:.3f} | "
            f"{r['f1_mean']:.3f}±{r['f1_std']:.3f} | "
            f"{r['latency_ms_per_tx_mean']:.2f} |"
        )

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    C.RESULTS_DIR.mkdir(exist_ok=True)
    df = load_and_consolidate()
    summary = build_summary(df)

    # Save unified CSVs (benchmark_results.csv matches Phase 8 Arena schema)
    arena_cols = [
        "model", "family", "supervision", "feature_set", "train_set", "is_arena_core",
        "seed", "pr_auc", "recall", "fpr", "f1", "precision", "precision_at_paysim_013pct",
        "roc_auc", "accuracy", "train_time_s", "latency_ms_per_tx", "n_features", "peak_mem_mb",
    ]
    df[arena_cols].to_csv(C.RESULTS_DIR / "benchmark_results.csv", index=False)
    df.to_csv(C.RESULTS_DIR / "benchmark_all_runs.csv", index=False)
    summary.to_csv(C.RESULTS_DIR / "benchmark_summary.csv", index=False)

    # Figures
    plot_arena_bars(summary, C.RESULTS_DIR / "fig1_arena_pr_auc_vs_latency.png")
    plot_ablation_heatmap(summary, C.RESULTS_DIR / "fig2_ablation_heatmap.png")
    evaluate_registry_and_plot_curves(
        C.RESULTS_DIR / "fig3_confusion_matrices_no_artifacts.png",
        C.RESULTS_DIR / "fig4_roc_pr_comparison_no_artifacts.png",
    )
    plot_hybrid_weights(C.RESULTS_DIR / "fig5_hybrid_weights.png")
    write_scientific_findings(df, summary, C.RESULTS_DIR / "scientific_findings.md")

    # Console print: key tables
    for fs in ("no_artifacts", "no_synthetic_no_artifacts"):
        sub = summary[(summary["feature_set"] == fs) & (summary["train_set"] == "q600")].sort_values(
            "pr_auc_mean", ascending=False
        )
        disp = pd.DataFrame({
            "Model": sub["model"],
            "Family": sub["family"],
            "Feats": sub["n_features"],
            "PR-AUC": [fmt_ms(m, s) for m, s in zip(sub["pr_auc_mean"], sub["pr_auc_std"])],
            "Recall": [fmt_ms(m, s) for m, s in zip(sub["recall_mean"], sub["recall_std"])],
            "FPR": [fmt_ms(m, s) for m, s in zip(sub["fpr_mean"], sub["fpr_std"])],
            "F1": [fmt_ms(m, s) for m, s in zip(sub["f1_mean"], sub["f1_std"])],
            "P@0.13%": [f"{v:.3f}" for v in sub["precision_at_paysim_013pct_mean"]],
            "Lat ms/tx": [fmt_ms(m, s, 2) for m, s in zip(sub["latency_ms_per_tx_mean"], sub["latency_ms_per_tx_std"])],
        })
        print(f"\n=========== UNIFIED BENCHMARK (q600 | {fs}) ===========")
        print(disp.to_string(index=False))

    print("\n=========== FULL vs Q600 (XGBoost & Hybrid on Artifact-Free Sets) ===========")
    sub_fh = summary[summary["model"].isin(["XGBoost", "Hybrid"]) & summary["feature_set"].isin(
        ["no_artifacts", "no_synthetic_no_artifacts"]
    )].sort_values(["feature_set", "model", "train_set"])
    disp_fh = pd.DataFrame({
        "Feature Set": sub_fh["feature_set"],
        "Model": sub_fh["model"],
        "Train": sub_fh["train_set"],
        "PR-AUC": [fmt_ms(m, s) for m, s in zip(sub_fh["pr_auc_mean"], sub_fh["pr_auc_std"])],
        "Recall": [fmt_ms(m, s) for m, s in zip(sub_fh["recall_mean"], sub_fh["recall_std"])],
        "FPR": [fmt_ms(m, s) for m, s in zip(sub_fh["fpr_mean"], sub_fh["fpr_std"])],
        "F1": [fmt_ms(m, s) for m, s in zip(sub_fh["f1_mean"], sub_fh["f1_std"])],
    })
    print(disp_fh.to_string(index=False))
    print(
        "\nSaved Phase 7 outputs in results/:\n"
        "  benchmark_results.csv, benchmark_summary.csv, benchmark_all_runs.csv,\n"
        "  fig1_arena_pr_auc_vs_latency.png, fig2_ablation_heatmap.png,\n"
        "  fig3_confusion_matrices_no_artifacts.png, fig4_roc_pr_comparison_no_artifacts.png,\n"
        "  fig5_hybrid_weights.png, scientific_findings.md"
    )


if __name__ == "__main__":
    main()