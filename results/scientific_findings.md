# QWARRIORS Phase 7: Automated Scientific Findings Summary

> **Scope & Disclosure:** All quantum classifiers (QSVC, QSVDD, VQC) and QAOA executed on local CPU statevector/shot simulators, not real QPU hardware. Simulated Annealing (QUBO) is quantum-inspired classical optimization. The benchmark subset uses 10% fraud enrichment (PaySim raw rate is 0.1291%), and `no_artifacts` includes 3 synthetic UPI context features (`syn_*`).

## 1. Matched-Budget (`q600`) Comparison on Artifact-Free Sets

### Feature Set: `no_artifacts`
| Model | Family | Features | PR-AUC | Recall | FPR | F1 | Prec @ 10% | Prec @ 0.129% | Lat (ms/tx) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost | Classical ML | 10 | 0.883±0.003 | 0.794±0.013 | 0.013±0.004 | 0.831±0.011 | 0.872 | 0.079 | 2.36 |
| Hybrid | Hybrid (Simulated Quantum + Classical) | 10 | 0.873±0.002 | 0.758±0.036 | 0.013±0.005 | 0.808±0.009 | 0.868 | 0.079 | 83.34 |
| Random Forest | Classical ML | 10 | 0.870±0.001 | 0.788±0.022 | 0.018±0.004 | 0.810±0.007 | 0.834 | 0.057 | 76.58 |
| Logistic Regression | Classical ML | 10 | 0.818±0.000 | 0.750±0.000 | 0.049±0.000 | 0.685±0.000 | 0.630 | 0.019 | 0.42 |
| RBF-SVM | Classical ML | 6 | 0.754±0.000 | 0.710±0.000 | 0.024±0.000 | 0.736±0.000 | 0.763 | 0.036 | 0.34 |
| One-Class SVM | Classical ML | 6 | 0.746±0.000 | 0.670±0.000 | 0.019±0.000 | 0.728±0.000 | 0.798 | 0.044 | 0.54 |
| QSVDD | Simulated Quantum | 6 | 0.721±0.000 | 0.650±0.000 | 0.023±0.000 | 0.699±0.000 | 0.756 | 0.035 | 5.53 |
| QSVC | Simulated Quantum | 6 | 0.701±0.000 | 0.640±0.000 | 0.046±0.000 | 0.624±0.000 | 0.610 | 0.018 | 5.58 |
| Isolation Forest | Classical ML | 10 | 0.660±0.008 | 0.598±0.040 | 0.044±0.017 | 0.600±0.020 | 0.610 | 0.019 | 65.96 |
| VQC | Simulated Quantum | 6 | 0.510±0.215 | 0.548±0.144 | 0.089±0.116 | 0.504±0.156 | 0.521 | 0.016 | 5.29 |

### Feature Set: `no_synthetic_no_artifacts`
| Model | Family | Features | PR-AUC | Recall | FPR | F1 | Prec @ 10% | Prec @ 0.129% | Lat (ms/tx) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | Classical ML | 7 | 0.812±0.002 | 0.694±0.005 | 0.000±0.000 | 0.819±0.004 | 1.000 | 1.000 | 84.32 |
| XGBoost | Classical ML | 7 | 0.811±0.003 | 0.714±0.009 | 0.002±0.002 | 0.825±0.003 | 0.979 | 0.474 | 2.22 |
| RBF-SVM | Classical ML | 6 | 0.804±0.000 | 0.700±0.000 | 0.001±0.000 | 0.819±0.000 | 0.986 | 0.449 | 0.35 |
| Hybrid | Hybrid (Simulated Quantum + Classical) | 7 | 0.802±0.002 | 0.710±0.000 | 0.005±0.001 | 0.809±0.005 | 0.939 | 0.158 | 75.46 |
| QSVC | Simulated Quantum | 6 | 0.796±0.000 | 0.720±0.000 | 0.009±0.000 | 0.800±0.000 | 0.900 | 0.095 | 3.07 |
| Logistic Regression | Classical ML | 7 | 0.711±0.000 | 0.660±0.000 | 0.007±0.000 | 0.767±0.000 | 0.917 | 0.113 | 0.43 |
| One-Class SVM | Classical ML | 6 | 0.705±0.000 | 0.680±0.000 | 0.046±0.000 | 0.651±0.000 | 0.624 | 0.019 | 0.52 |
| QSVDD | Simulated Quantum | 6 | 0.674±0.000 | 0.640±0.000 | 0.040±0.000 | 0.640±0.000 | 0.640 | 0.020 | 4.91 |
| VQC | Simulated Quantum | 6 | 0.622±0.018 | 0.506±0.057 | 0.030±0.030 | 0.575±0.049 | 0.715 | 0.046 | 4.53 |
| Isolation Forest | Classical ML | 7 | 0.494±0.014 | 0.546±0.024 | 0.048±0.009 | 0.553±0.012 | 0.563 | 0.015 | 63.73 |

## 2. Full (3,000 rows) vs. Matched-Budget (`q600`) for Classical & Hybrid
| Model | Feature Set | Train Set | PR-AUC | F1 | Lat (ms/tx) |
| :--- | :--- | :--- | ---: | ---: | ---: |
| Hybrid | no_artifacts | full | 0.896±0.002 | 0.833±0.007 | 66.55 |
| Hybrid | no_artifacts | q600 | 0.873±0.002 | 0.808±0.009 | 83.34 |
| XGBoost | no_artifacts | full | 0.910±0.003 | 0.865±0.006 | 2.44 |
| XGBoost | no_artifacts | q600 | 0.883±0.003 | 0.831±0.011 | 2.36 |
| Hybrid | no_synthetic_no_artifacts | full | 0.824±0.001 | 0.837±0.003 | 31.15 |
| Hybrid | no_synthetic_no_artifacts | q600 | 0.802±0.002 | 0.809±0.005 | 75.46 |
| XGBoost | no_synthetic_no_artifacts | full | 0.827±0.002 | 0.830±0.008 | 1.85 |
| XGBoost | no_synthetic_no_artifacts | q600 | 0.811±0.003 | 0.825±0.003 | 2.22 |