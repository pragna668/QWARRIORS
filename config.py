"""Central configuration for QWARRIORS. Every script imports from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

RAW_CSV = DATASET_DIR / "PS_20174392719_1491204439457_log.csv"

# ---------------- Reproducibility ----------------
SEED = 42

# ---------------- Benchmark subset ----------------
N_TOTAL = 5000                   # total rows in the benchmark subset
FRAUD_RATE = 0.10                # ENRICHED rate (real PaySim is ~0.13%) - must be disclosed in the paper
RESTRICT_TO_FRAUD_TYPES = True   # PaySim fraud occurs only in TRANSFER / CASH_OUT
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.60, 0.20, 0.20
QUANTUM_TRAIN_SIZE = 600         # stratified subset of train used by quantum-kernel models

TARGET = "isFraud"

# ---------------- Synthetic UPI context (ASSUMPTIONS, not real data) ----------------
# Probabilities / distributions below are OUR modelling assumptions. They deliberately overlap
# between fraud and legit so the features are informative but not trivially separable.
SYN_PARAMS = {
    "new_device_p": {"fraud": 0.55, "legit": 0.08},
    "odd_hour_p": {"fraud": 0.35, "legit": 0.10},          # odd hour = 1 AM - 5 AM
    "familiarity_beta": {"fraud": (2.0, 3.5), "legit": (3.5, 2.5)},  # Beta(a, b), range [0, 1]; ~0.79 AUC alone (simulated check)
}

# ---------------- Feature groups ----------------
REAL_FEATURES = [
    "is_transfer",                 # 1 = TRANSFER, 0 = CASH_OUT
    "log_amount",
    "slog_oldbalanceOrg",
    "slog_newbalanceOrig",
    "slog_oldbalanceDest",
    "slog_newbalanceDest",
    "log_amount_ratio",            # log1p(amount / (oldbalanceOrg + 1))
    "slog_err_orig",               # signed-log(newbalanceOrig + amount - oldbalanceOrg)
    "slog_err_dest",               # signed-log(oldbalanceDest + amount - newbalanceDest)
    "orig_drained",                # sender account emptied
    "dest_empty",                  # receiver balance 0 before and after
    "log_amount_velocity_1h",      # log1p(sum of sender amounts in same step)
    "log_dest_tx_count_1h",        # log1p(receiver transactions in same step)
    "log_dest_amount_velocity_1h", # log1p(sum of amounts received in same step)
]

# Measured on real PaySim: only ~0.0015% of rows have sender frequency > 1, so this feature is
# (almost) constant. It stays in the CSVs for transparency but is excluded from every model.
DEGENERATE_FEATURES = ["tx_freq_1h"]

SYNTHETIC_FEATURES = [
    "syn_is_new_device",
    "syn_beneficiary_familiarity",
    "syn_is_odd_hour",
]

# PaySim-specific near-deterministic fraud signals (simulator artifacts) - used for ablation
# Added after the real data report: slog_oldbalanceOrg (0.93) and log_amount_ratio (0.90) were the
# strongest single signals, reflecting how PaySim generates account-draining fraud. Draining exists in
# real fraud too, so "no_artifacts" is a deliberately conservative (pessimistic) ablation.
ARTIFACT_FEATURES = [
    "slog_oldbalanceOrg",
    "log_amount_ratio",
    "slog_newbalanceOrig",
    "slog_err_orig",
    "slog_err_dest",
    "orig_drained",
    "dest_empty",
]

ALL_FEATURES = REAL_FEATURES + SYNTHETIC_FEATURES

FEATURE_SETS = {
    "all": ALL_FEATURES,
    "no_synthetic": REAL_FEATURES,
    "no_artifacts": [f for f in ALL_FEATURES if f not in ARTIFACT_FEATURES],
    "no_synthetic_no_artifacts": [f for f in REAL_FEATURES if f not in ARTIFACT_FEATURES],
}
