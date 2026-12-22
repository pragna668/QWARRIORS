"""
QWARRIORS Phase 8 - Flask REST API + SQLite Persistence.

Serves the frontend dashboard, reads Phase 7 benchmark CSVs (no hardcoded numbers),
scores simulated transactions across all 8 core Arena models loaded from models/registry.json,
and persists monitoring logs to database/qwarriors.db.

Run from the project root:
    python backend/app.py
"""
import json
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

import config as C
from evaluation.metrics import assign_tier
from registry import load_registry

FRONTEND_DIR = C.ROOT / "frontend"
DB_PATH = C.ROOT / "database" / "qwarriors.db"

ARENA_CORE_ORDER = [
    "Logistic Regression",
    "Random Forest",
    "XGBoost",
    "Isolation Forest",
    "QSVC",
    "QSVDD",
    "VQC",
    "Hybrid",
]

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")
CORS(app)

_MODEL_CACHE: dict = {}
_REGISTRY_INDEX: dict = {}


def signed_log1p(x: float) -> float:
    return float(np.sign(x) * np.log1p(abs(x)))


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                label TEXT NOT NULL,
                feature_set TEXT NOT NULL,
                train_set TEXT NOT NULL,
                tx_type TEXT NOT NULL,
                amount REAL NOT NULL,
                consensus_tier TEXT NOT NULL,
                disagreement INTEGER NOT NULL,
                spread REAL NOT NULL,
                raw_features_json TEXT NOT NULL,
                predictions_json TEXT NOT NULL
            )
            """
        )
        conn.commit()


def refresh_registry_index() -> dict:
    global _REGISTRY_INDEX
    reg = load_registry()
    _REGISTRY_INDEX = {m["id"]: m for m in reg.get("models", [])}
    return _REGISTRY_INDEX


def get_loaded_model(model_id: str):
    if model_id not in _REGISTRY_INDEX:
        refresh_registry_index()
    meta = _REGISTRY_INDEX.get(model_id)
    if meta is None:
        return None, None
    if model_id not in _MODEL_CACHE:
        art_path = C.ROOT / meta["artifact"]
        _MODEL_CACHE[model_id] = joblib.load(art_path)
    return _MODEL_CACHE[model_id], meta


def build_feature_vector(payload: dict) -> tuple[np.ndarray, dict]:
    """Deterministically transform raw PaySim + synthetic UPI fields into config.ALL_FEATURES order.
    Matches dataset/prepare_data.py exactly (no learned statistics)."""
    tx_type = str(payload.get("type", "TRANSFER")).upper()
    amount = float(payload.get("amount", 0.0))
    old_org = float(payload.get("oldbalanceOrg", 0.0))
    new_org = float(payload.get("newbalanceOrig", 0.0))
    old_dest = float(payload.get("oldbalanceDest", 0.0))
    new_dest = float(payload.get("newbalanceDest", 0.0))
    amt_vel = float(payload.get("amount_velocity_1h", amount))
    dest_cnt = float(payload.get("dest_tx_count_1h", 1.0))
    dest_vel = float(payload.get("dest_amount_velocity_1h", amount * max(dest_cnt, 1.0)))

    syn_new_dev = int(bool(int(payload.get("syn_is_new_device", 0))))
    syn_fam = float(np.clip(float(payload.get("syn_beneficiary_familiarity", 0.5)), 0.0, 1.0))
    syn_odd = int(bool(int(payload.get("syn_is_odd_hour", 0))))

    feat_map = {
        "is_transfer": 1.0 if tx_type == "TRANSFER" else 0.0,
        "log_amount": float(np.log1p(max(amount, 0.0))),
        "slog_oldbalanceOrg": signed_log1p(old_org),
        "slog_newbalanceOrig": signed_log1p(new_org),
        "slog_oldbalanceDest": signed_log1p(old_dest),
        "slog_newbalanceDest": signed_log1p(new_dest),
        "log_amount_ratio": float(np.log1p(max(amount, 0.0) / (max(old_org, 0.0) + 1.0))),
        "slog_err_orig": signed_log1p(new_org + amount - old_org),
        "slog_err_dest": signed_log1p(old_dest + amount - new_dest),
        "orig_drained": 1.0 if (new_org == 0.0 and old_org > 0.0) else 0.0,
        "dest_empty": 1.0 if (old_dest == 0.0 and new_dest == 0.0) else 0.0,
        "log_amount_velocity_1h": float(np.log1p(max(amt_vel, 0.0))),
        "log_dest_tx_count_1h": float(np.log1p(max(dest_cnt, 0.0))),
        "log_dest_amount_velocity_1h": float(np.log1p(max(dest_vel, 0.0))),
        "syn_is_new_device": float(syn_new_dev),
        "syn_beneficiary_familiarity": syn_fam,
        "syn_is_odd_hour": float(syn_odd),
    }
    vec = np.array([[feat_map[f] for f in C.ALL_FEATURES]], dtype="float64")
    return vec, feat_map


@app.route("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/api/health")
def health():
    idx = refresh_registry_index()
    return jsonify({
        "status": "ok",
        "registered_models": len(idx),
        "benchmark_ready": (C.RESULTS_DIR / "benchmark_summary.csv").exists(),
        "db_path": str(DB_PATH.relative_to(C.ROOT).as_posix()),
        "compliance_notice": (
            "Transactions are simulated on PaySim + synthetic UPI extensions. "
            "No connection to NPCI, Google Pay, PhonePe, or Paytm."
        ),
    })


@app.route("/api/benchmark")
def get_benchmark():
    summary_path = C.RESULTS_DIR / "benchmark_summary.csv"
    if not summary_path.exists():
        return jsonify({
            "missing": True,
            "message": "Run the benchmark first: python evaluation/run_benchmark.py",
        }), 404

    feature_set = request.args.get("feature_set", "no_artifacts")
    train_mode = request.args.get("train_mode", "q600")  # 'q600' or 'best_available'
    include_refs = request.args.get("include_refs", "false").lower() == "true"

    df = pd.read_csv(summary_path)
    df = df[df["feature_set"] == feature_set].copy()

    if train_mode == "q600":
        df = df[df["train_set"] == "q600"]
    else:
        # 'best_available': full for Classical/Hybrid where available, q600 for Quantum
        full_rows = df[df["train_set"] == "full"]
        q600_only = df[(df["train_set"] == "q600") & (~df["model"].isin(full_rows["model"]))]
        df = pd.concat([full_rows, q600_only], ignore_index=True)

    if not include_refs:
        df = df[df["is_arena_core"] == True]

    order_map = {m: i for i, m in enumerate(ARENA_CORE_ORDER)}
    df["_ord"] = df["model"].map(lambda m: order_map.get(m, 99))
    df = df.sort_values("_ord").drop(columns=["_ord"])

    weights_path = C.RESULTS_DIR / "hybrid_weights.csv"
    weights = []
    if weights_path.exists():
        wdf = pd.read_csv(weights_path)
        ts_w = "full" if train_mode == "best_available" else "q600"
        sub_w = wdf[(wdf["feature_set"] == feature_set) & (wdf["train_set"] == ts_w)]
        weights = sub_w.to_dict(orient="records")

    qubo_path = C.RESULTS_DIR / "qubo_feature_selection.json"
    qubo_feats = []
    if qubo_path.exists():
        with open(qubo_path) as f:
            qdata = json.load(f)
        k_block = qdata.get("selections", {}).get(feature_set, {}).get("6", {})
        if "Simulated Annealing" in k_block:
            qubo_feats = k_block["Simulated Annealing"]["features"]

    return jsonify({
        "missing": False,
        "feature_set": feature_set,
        "train_mode": train_mode,
        "models": df.to_dict(orient="records"),
        "hybrid_weights": weights,
        "qubo_features_6q": qubo_feats,
    })


@app.route("/api/sample-transactions")
def sample_transactions():
    test_csv = C.DATASET_DIR / "test.csv"
    if not test_csv.exists():
        return jsonify({"samples": []}), 404
    df = pd.read_csv(test_csv)
    frauds = df[df[C.TARGET] == 1].head(4)
    legits = df[df[C.TARGET] == 0].head(4)
    combined = pd.concat([frauds, legits], ignore_index=True)

    cols = [
        "tx_id", "type", "amount", "oldbalanceOrg", "newbalanceOrig",
        "oldbalanceDest", "newbalanceDest", "amount_velocity_1h",
        "dest_tx_count_1h", "dest_amount_velocity_1h",
        "syn_is_new_device", "syn_beneficiary_familiarity", "syn_is_odd_hour",
        C.TARGET,
    ]
    return jsonify({"samples": combined[cols].to_dict(orient="records")})


@app.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json(force=True) or {}
    feature_set = payload.get("feature_set", "no_artifacts")
    train_mode = payload.get("train_mode", "q600")
    label = str(payload.get("label", "Custom Simulated Tx"))

    if feature_set not in C.FEATURE_SETS:
        return jsonify({"error": f"Invalid feature_set '{feature_set}'"}), 400

    vec, feat_map = build_feature_vector(payload)
    refresh_registry_index()

    cards = []
    hybrid_explain = None

    for model_name in ARENA_CORE_ORDER:
        # Quantum models always run on q600; classical & hybrid honor train_mode
        ts = "q600"
        if train_mode == "best_available" and model_name not in ("QSVC", "QSVDD", "VQC"):
            candidate = f"{model_name}|{feature_set}|full"
            if candidate in _REGISTRY_INDEX:
                ts = "full"

        model_id = f"{model_name}|{feature_set}|{ts}"
        mdl, meta = get_loaded_model(model_id)
        if mdl is None:
            continue

        t0 = time.perf_counter()
        score_val = float(mdl.score(vec)[0])
        lat_ms = (time.perf_counter() - t0) * 1000.0

        t_flag = float(meta["thresholds"]["t_flag"])
        t_high = float(meta["thresholds"]["t_high"])
        tier = assign_tier(score_val, t_flag, t_high)
        flagged = score_val >= t_flag

        if model_name == "Hybrid" and hasattr(mdl, "explain_components"):
            exp = mdl.explain_components(vec)
            hybrid_explain = {
                "xgb": float(exp["xgb"][0]),
                "iforest": float(exp["iforest"][0]),
                "qsvc": float(exp["qsvc"][0]),
                "qsvdd": float(exp["qsvdd"][0]),
                "hybrid": float(exp["hybrid"][0]),
                "classical_quantum_disagreement": float(exp["classical_quantum_disagreement"][0]),
                "weights": exp["standardized_weights"],
            }

        cards.append({
            "id": model_id,
            "model": model_name,
            "family": meta["family"],
            "supervision": meta["supervision"],
            "train_set": ts,
            "n_features": meta["n_features"],
            "n_qubits": meta.get("n_qubits", 0),
            "score": round(score_val, 4),
            "tier": tier,
            "flagged": bool(flagged),
            "t_flag": round(t_flag, 4),
            "t_high": round(t_high, 4),
            "latency_ms": round(lat_ms, 3),
            "score_semantics": meta["score_semantics"],
        })

    tiers = [c["tier"] for c in cards]
    flags = [c["flagged"] for c in cards]
    scores = [c["score"] for c in cards]
    disagreement = len(set(flags)) > 1 or len(set(tiers)) > 1
    spread = float(max(scores) - min(scores)) if scores else 0.0

    # Consensus tier by majority/worst-case tie-break
    tier_rank = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
    inv_rank = {0: "LOW", 1: "MEDIUM", 2: "HIGH"}
    if cards:
        hyb_card = next((c for c in cards if c["model"] == "Hybrid"), None)
        consensus_tier = hyb_card["tier"] if hyb_card else inv_rank[max(tier_rank[t] for t in tiers)]
    else:
        consensus_tier = "LOW"

    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO transactions (
                created_at, label, feature_set, train_set, tx_type, amount,
                consensus_tier, disagreement, spread, raw_features_json, predictions_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now_iso,
                label,
                feature_set,
                train_mode,
                str(payload.get("type", "TRANSFER")).upper(),
                float(payload.get("amount", 0.0)),
                consensus_tier,
                int(disagreement),
                round(spread, 4),
                json.dumps(feat_map),
                json.dumps(cards),
            ),
        )
        conn.commit()

    return jsonify({
        "timestamp": now_iso,
        "feature_set": feature_set,
        "train_mode": train_mode,
        "consensus_tier": consensus_tier,
        "disagreement": disagreement,
        "flagged_count": int(sum(flags)),
        "total_models": len(cards),
        "score_spread": round(spread, 4),
        "cards": cards,
        "hybrid_explain": hybrid_explain,
    })


@app.route("/api/history")
def history():
    limit = min(int(request.args.get("limit", 30)), 200)
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, created_at, label, feature_set, train_set, tx_type, amount, "
            "consensus_tier, disagreement, spread, predictions_json "
            "FROM transactions ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    out = []
    for r in rows:
        item = dict(r)
        item["predictions"] = json.loads(item.pop("predictions_json"))
        out.append(item)
    return jsonify({"rows": out})


@app.route("/api/figures/<path:filename>")
def serve_figure(filename: str):
    return send_from_directory(C.RESULTS_DIR, filename)


if __name__ == "__main__":
    init_db()
    refresh_registry_index()
    print("QWARRIORS API running at http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)