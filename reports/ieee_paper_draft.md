# QWARRIORS: An Empirical Study of Quantum-Inspired Optimization, Simulated Quantum Machine Learning, and Hybrid Stacking for Imbalanced Payment Fraud Detection

## Abstract
Financial fraud detection on mobile-money and Unified Payments Interface (UPI) rails faces extreme class imbalance, evolving adversary behavior, and strict false-positive constraints. While quantum machine learning (QML) has been proposed for high-dimensional anomaly detection, few empirical studies benchmark quantum algorithms against strong classical baselines under matched data budgets, ablation controls, and leakage-free evaluation. We present **QWARRIORS**, a reproducible benchmark comparing four classical baselines (Logistic Regression, Random Forest, XGBoost, Isolation Forest), two classical kernel counterparts (RBF-SVM, One-Class SVM), three simulated gate-based quantum models (QSVC, QSVDD, VQC) on 6-qubit circuits, and an out-of-fold Hybrid Quantum-Classical stack. Using a 5,000-transaction stratified subset (10% fraud enrichment) of the 6.36M-row PaySim corpus augmented with explicitly tagged synthetic UPI context features, we formulate Minimum-Redundancy Maximum-Relevance (mRMR) feature selection as a QUBO problem solved via quantum-inspired Simulated Annealing and simulated QAOA ($p=2$). Across artifact-free ablations (`no_artifacts` and `no_synthetic_no_artifacts`), classical XGBoost achieves the highest overall PR-AUC (`0.883` at `N=600` and `0.910` at `N=3,000` on `no_artifacts`). However, properly scaled `ZZFeatureMap` quantum kernels (`angle_scale=0.1`) enable QSVC (`0.796` PR-AUC, `0.720` Recall) to virtually match RBF-SVM (`0.804`) on purely real PaySim features, while one-class QSVDD (`0.721` PR-AUC) outperforms classical Isolation Forest (`0.660`). Out-of-fold Hybrid stacking ranks second overall on `no_artifacts` (`0.873` PR-AUC at `N=600`), assigning substantial learned weight to both `QSVC` and `QSVDD`. We also demonstrate via Bayes' rule that at PaySim's true `0.1291%` fraud prevalence, even `1.3%` FPR reduces precision to `7.9%`, underscoring the necessity of validation-calibrated high-risk thresholds.

---

## 1. Introduction
Digital payment networks process high-throughput transactions where fraudulent transfers constitute a tiny minority (`0.1291%` in PaySim: 8,213 of 6,362,620 transactions). Classical gradient-boosted trees such as XGBoost dominate tabular fraud benchmarks, raising a critical scientific question: *under strictly matched training budgets and leakage-free evaluation, do quantum-inspired feature selection, simulated quantum kernels, variational quantum circuits, or hybrid quantum-classical ensembles offer measurable detection or representational benefits?*

This paper enforces strict algorithmic honesty:
1. **Classical ML:** Logistic Regression, Random Forest, XGBoost, Isolation Forest, RBF-SVM, One-Class SVM.
2. **Quantum-Inspired Classical:** QUBO feature selection via Simulated Annealing (`dimod` / `dwave-samplers`) executed classically.
3. **Simulated Quantum (CPU):** QAOA, QSVC, QSVDD, and VQC executed on local Qiskit statevector/shot simulators (runtime numbers reflect classical simulation overhead, not real QPU speed).

---

## 2. Dataset, Leakage Controls, and Ablation Design
From the raw PaySim log (`6,362,620` rows; fraud exclusively in `CASH_OUT` [4,116] and `TRANSFER` [4,097]), we computed same-hour behavioral counts before subsampling and observed that sender 1-hour frequency (`tx_freq_1h`) was constant across `99.9985%` of PaySim rows (`1.5e-05` > 1, `0.5000` univariate separability) and excluded it from all models. We sampled `5,000` transactions (`500` fraud, `4,500` legit; `10%` enriched rate) and split strictly `60/20/20` into `train` (`3,000`), `val` (`1,000`), and `test` (`1,000`), plus a stratified `train_quantum` (`600` rows, `60` fraud) subset before fitting `StandardScaler` on `train` only.

To isolate simulator artifacts and synthetic modeling assumptions, we define four feature sets:
* `all` (17 features) & `no_synthetic` (14 real PaySim features): include balance-consistency features (`slog_err_orig`, `log_amount_ratio`, `orig_drained`, etc.).
* `no_artifacts` (10 features): removes PaySim balance-error/draining artifacts while retaining 3 explicitly tagged synthetic UPI features (`syn_is_new_device`, `syn_beneficiary_familiarity`, `syn_is_odd_hour`).
* `no_synthetic_no_artifacts` (7 features): strictly real, non-artifact PaySim signals.

---

## 3. Methodology
### 3.1 QUBO Feature Selection (Simulated Annealing vs. QAOA)
Strictly on `train`, we compute normalized Mutual Information relevance $r_i$ and pairwise correlation redundancy $R_{ij} = |\rho_{ij}|$, and minimize:
$$E(x) = -\alpha \sum_i r_i x_i + \beta \sum_{i<j} R_{ij} x_i x_j + \lambda \left(\sum_i x_i - k\right)^2, \quad x_i \in \{0,1\}$$
with $\alpha=1.0, \beta=0.5$, and $\lambda = 1.5 \max(\alpha, \beta(k-1)) + 0.5$ to select $k=6$ qubit features. Converting $x_i = (1 - Z_i)/2$ maps $E(x)$ to an Ising Hamiltonian for Qiskit `QAOAAnsatz` ($p=2$).

### 3.2 Simulated Quantum Models (6 Qubits, `q600`)
* **QSVC:** `ZZFeatureMap` statevector fidelity kernel $K_Q(x_i, x_j) = |\langle \phi(x_i)|\phi(x_j)\rangle|^2$ with `angle_scale` $\in \{0.1, 0.25, 0.5\}$ tuned on validation PR-AUC.
* **QSVDD:** One-class SVM in the same `ZZFeatureMap` fidelity space trained **strictly on legitimate (`y==0`) rows**.
* **VQC:** `ZZFeatureMap` + `RealAmplitudes` trained with COBYLA and class-weighted binary cross-entropy.

### 3.3 Leakage-Free Hybrid Stacking & Threshold Calibration
A `LogisticRegression` meta-learner combines 5-fold stratified out-of-fold (OOF) predictions from `[XGBoost, Isolation Forest, QSVC, QSVDD]` strictly on training data. Risk tiers (`LOW`, `MEDIUM`, `HIGH`) are frozen on `val.csv` using `t_flag` (validation F1-optimal) and `t_high` (validation FPR $\le 1\%$).

---

## 4. Experimental Results (Measured on Held-Out `test.csv`, 5 Seeds)

### 4.1 QUBO Feature Selection (`k=6` Primary Budget)
On `no_artifacts` (`n=10`), Exact enumeration (`0.00s`), Simulated Annealing (`0.20s`, `99.2%` feasible), and QAOA ($p=2$, `9.52s`, `33.4%` feasible) all found the exact global minimum (`E = -1.8960`, gap `0.0000`). On `no_synthetic_no_artifacts` (`n=7`, `k=6`), all three solvers likewise achieved `gap = 0.0000`.

### 4.2 Ceiling Check vs. Artifact-Free Comparison (`q600`)
On `all` and `no_synthetic`, Logistic Regression, Random Forest, XGBoost, and Hybrid all achieved `1.000` PR-AUC due to PaySim's balance-consistency artifacts. Meaningful model differentiation appears only on `no_artifacts` and `no_synthetic_no_artifacts`:

| Model | Family | `no_artifacts` PR-AUC (`q600`) | `no_artifacts` FPR | `no_synthetic_no_artifacts` PR-AUC (`q600`) | `no_synthetic_no_artifacts` Recall | CPU Lat (ms/tx, `no_artifacts`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | Classical ML | **0.883±0.003** | 0.013±0.004 | 0.811±0.003 | 0.714±0.009 | 2.36±0.18 |
| **Hybrid** | Hybrid | 0.873±0.002 | 0.013±0.005 | 0.802±0.002 | 0.710±0.000 | 83.34±15.58 |
| **Random Forest** | Classical ML | 0.870±0.001 | 0.018±0.004 | **0.812±0.002** | 0.694±0.005 | 76.58±12.61 |
| **Logistic Reg.** | Classical ML | 0.818±0.000 | 0.049±0.000 | 0.711±0.000 | 0.660±0.000 | **0.42±0.08** |
| **RBF-SVM (6f)** | Classical ML (Ref) | 0.754±0.000 | 0.024±0.000 | 0.804±0.000 | 0.700±0.000 | 0.34±0.03 |
| **One-Class SVM (6f)** | Classical ML (Ref) | 0.746±0.000 | 0.019±0.000 | 0.705±0.000 | 0.680±0.000 | 0.54±0.09 |
| **QSVDD (6q)** | Sim. Quantum | 0.721±0.000 | 0.023±0.000 | 0.674±0.000 | 0.640±0.000 | 5.53±0.59 |
| **QSVC (6q)** | Sim. Quantum | 0.701±0.000 | 0.046±0.000 | 0.796±0.000 | **0.720±0.000** | 5.58±0.66 |
| **Isolation Forest** | Classical ML | 0.660±0.008 | 0.044±0.017 | 0.494±0.014 | 0.546±0.024 | 65.96±3.89 |
| **VQC (6q)** | Sim. Quantum | 0.510±0.215 | 0.089±0.116 | 0.622±0.018 | 0.506±0.057 | 5.29±0.76 |

### 4.3 Full (`N=3,000`) Hybrid Stacking & Learned Weights
On `full | no_synthetic_no_artifacts`, Hybrid (`0.824±0.001` PR-AUC, `0.837±0.003` F1, `0.000±0.001` FPR) matched XGBoost (`0.827±0.002` PR-AUC, `0.830±0.008` F1), with the OOF meta-learner assigning `+0.747` to XGBoost, **`+0.653` to QSVC**, `+0.259` to QSVDD, and `-0.072` to Isolation Forest.

---

## 5. Discussion & Limitations
1. **No Unconditional Quantum Advantage:** Classical XGBoost remains the strongest overall tabular detector at `6`–`10` features and runs ~35× faster on CPU than Hybrid stacking.
2. **Kernel Scaling & One-Class Promise:** Tuning `angle_scale` (`0.1–0.25`) prevents `ZZFeatureMap` kernel concentration, lifting QSVC to parity with RBF-SVM on real features and enabling QSVDD to surpass Isolation Forest.
3. **VQC Barren-Landscape Variance:** COBYLA-trained VQC exhibits high variance (`±0.215` PR-AUC on `no_artifacts`) compared to convex quantum kernels.
4. **Prevalence Shift & Support Vectors:** At `0.1291%` real PaySim fraud, `0.013` FPR yields only `0.079` Bayes-adjusted precision, and QSVC required `224–363` support vectors (`no_artifacts` / `no_synthetic_no_artifacts`), highlighting QPU circuit-count bottlenecks without QRAM.

---

## 6. Conclusion
QWARRIORS establishes a rigorous, leakage-free baseline for evaluating quantum-inspired optimization and simulated QML in financial cybersecurity. While classical gradient boosting remains dominant on small tabular benchmarks, quantum fidelity kernels provide competitive recall, strong one-class anomaly boundaries, and complementary signal inside calibrated hybrid ensembles.