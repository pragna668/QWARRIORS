# QWARRIORS: Architecture Diagram, 12-Slide PPT Outline & Viva Q&A Guide

## 1. End-to-End Architecture Diagram

```mermaid
flowchart LR
    A["PaySim Raw CSV (6.36M rows) + Synthetic UPI Context (syn_*)"] --> B["Stratified 60/20/20 Split + Train-Only StandardScaler"]
    B --> C["Phase 3: Classical Baselines (LR, RF, XGBoost, IForest)"]
    B --> D["Phase 4: Train-Only mRMR QUBO -> Simulated Annealing & QAOA (6 Qubits)"]
    D --> E["Phase 5: Simulated Quantum ML (QSVC, QSVDD, VQC) + RBF/OC-SVM Refs"]
    C --> F["Phase 6: Train-OOF Hybrid Stack + Val-Calibrated Risk Tiers"]
    E --> F
    C --> G["Phase 7: Unified Benchmark + Bayes Prevalence Adjustment"]
    E --> G
    F --> G
    G --> H["Phase 8: Flask API + SQLite (qwarriors.db) + Chart.js Arena"]
```

---

## 2. 12-Slide Presentation (PPT) Outline
1. **Title & Motivation:** Real-time UPI/digital payment fraud scale, `0.1291%` class imbalance, why raw accuracy misleads.
2. **Research Questions & Scientific Honesty:** Classical ML vs. Quantum-Inspired Classical vs. Simulated Quantum CPU execution.
3. **Dataset & Leakage-Free Pipeline:** PaySim `6.36M` rows, `tx_freq_1h` degeneracy (`0.0015% > 1`), `10%` enriched `3000/1000/1000/600` splits, train-only `StandardScaler`.
4. **Ablation Design (`all` vs. `no_artifacts` vs. `no_synthetic_no_artifacts`):** Why `all` hits `1.000` PR-AUC from simulator balance artifacts.
5. **QUBO Feature Selection (Phase 4):** mRMR formulation, Exact vs. Simulated Annealing vs. QAOA ($p=2$), `0.0000` optimality gap at `k=6`.
6. **Quantum ML Models (Phase 5):** `ZZFeatureMap`, fidelity kernel ($|\langle\phi(x_i)|\phi(x_j)\rangle|^2$), QSVC vs. RBF-SVM, QSVDD vs. Isolation Forest, VQC.
7. **Fixing Kernel Concentration:** Impact of `angle_scale` (`0.5` -> `0.1`) on QSVC (`0.361` -> `0.701–0.796` PR-AUC).
8. **Hybrid Quantum-Classical Architecture (Phase 6):** 5-fold OOF stacking (zero leakage) + learned weights (`xgb`, `qsvc`, `qsvdd`, `iforest`).
9. **Validation-Calibrated Risk Tiers:** `t_flag` (val F1-optimal) and `t_high` (val FPR $\le 1\%$), never arbitrary `0.5`.
10. **Unified 8-Model Arena Results (Phase 7):** PR-AUC, Recall, FPR, log-scale CPU latency, and Bayes-adjusted precision at `0.1291%`.
11. **Live Full-Stack Dashboard Demo (Phase 8):** Flask + SQLite + Chart.js Arena & 8-model disagreement card + NPCI/GPay disclaimer.
12. **Conclusions, Limitations & Future Work:** Honest takeaway (XGBoost wins overall; QSVDD beats IForest; QSVC ties RBF-SVM on real features), QRAM/support-vector bottleneck, real UPI logs as future work.

---

## 3. Tough B.Tech Viva Questions & Honest Answers

1. **Q: Did quantum models beat XGBoost? If not, why is your project still valuable?**
   **A:** No—XGBoost led on `no_artifacts` (`0.883` q600 / `0.910` full PR-AUC). Reporting negative/nuanced results honestly is core science: we proved *where* quantum helps (QSVDD beat Isolation Forest `0.721` vs `0.660`; QSVC tied RBF-SVM on real features `0.796` vs `0.804` with `0.720` Recall) and *where* it struggles (VQC optimizer variance and CPU simulation latency).
2. **Q: Is QUBO Simulated Annealing a quantum algorithm?**
   **A:** No. Simulated annealing (`dimod`/`dwave-samplers`) is a **quantum-inspired classical** heuristic running on CPU. Only QAOA, QSVC, QSVDD, and VQC are genuine quantum circuit algorithms (executed here on a classical CPU simulator).
3. **Q: Why did you run quantum models on 600 training rows instead of 3,000?**
   **A:** Quantum kernel matrices scale quadratically $O(N^2)$ with training size. To isolate algorithmic differences from sample-size effects, we also benchmarked all classical models on the exact same `600`-row `train_quantum.csv` subset (`q600`).
4. **Q: Why did `all` and `no_synthetic` reach `1.000` PR-AUC?**
   **A:** PaySim's simulated fraud introduces near-deterministic post-transaction balance discrepancies (`slog_err_orig`, `log_amount_ratio`). Keeping those yields trivial `1.000` scores even for Logistic Regression, so our main evaluation focuses on `no_artifacts` and `no_synthetic_no_artifacts`.
5. **Q: Why did you add `RBF-SVM` and `One-Class SVM`?**
   **A:** Without them, a reviewer couldn't tell whether QSVC's performance came from the quantum feature map or merely from using a kernel SVM. Comparing QSVC against RBF-SVM on the exact same 6 features isolates the kernel's contribution.
6. **Q: How did you prevent data leakage?**
   **A:** Stratified 60/20/20 splitting happened *before* scaling, QUBO feature selection, OOF stacking, and threshold calibration. `test.csv` was touched once per benchmark after freezing all hyperparameters and thresholds on `val.csv`.
7. **Q: Why does `P@0.13%` drop to `0.079` when `no_artifacts` precision is ~`0.85`?**
   **A:** Precision depends on base-rate prevalence. Our benchmark subset is enriched to `10%` fraud, whereas raw PaySim is `0.1291%`. By Bayes' rule, a `1.3%` FPR at `0.1291%` prevalence generates roughly 11–12 false alarms per true fraud.
8. **Q: Why did `QSVC` fail with `angle_scale=0.5` initially and improve at `0.1`?**
   **A:** `ZZFeatureMap` encodes features as periodic rotation angles and pairwise products. Large standard-scaled values cause phase wraparound and exponential kernel concentration ($K_{ij} \approx 2^{-n}$), making training points look orthogonal.
9. **Q: What is `QSVDD` and how does it differ from `QSVC`?**
   **A:** `QSVDD` is a one-class anomaly detector trained *only* on legitimate transactions (`y == 0`), whereas `QSVC` is supervised on both classes. Because $|\langle \phi(x)|\phi(x)\rangle|^2 = 1$ for pure states, SVDD and One-Class SVM are mathematically equivalent on quantum fidelity kernels.
10. **Q: Why not use hand-picked weights in the Hybrid model?**
    **A:** Hand-picked weights are arbitrary. We used 5-fold out-of-fold predictions strictly inside `train` so a regularized `LogisticRegression` meta-learner learns objective weights (`+0.653` on QSVC alongside `+0.747` on XGBoost on `full | no_synthetic_no_artifacts`).
11. **Q: Does your web app connect to NPCI, GPay, PhonePe, or Paytm?**
    **A:** No. All transactions are simulated using PaySim + synthetic UPI extensions, and the dashboard displays a fixed compliance banner on every tab.
12. **Q: Why couldn't you deploy `QSVC` as-is onto a real NISQ QPU for millisecond payments?**
    **A:** Without quantum RAM (QRAM), scoring one transaction requires running a pairwise quantum circuit against every support vector (`224–363` support vectors in our models), which exceeds real-time UPI latency budgets on today's QPUs.