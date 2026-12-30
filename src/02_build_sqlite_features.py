"""
Stage 2: Relational SQLite Ingestion & Causal SQL Feature Engineering
=====================================================================
1. Loads the 55 interpretable raw transaction columns and key identity/device
   columns into a local relational SQLite database (`data/fraud_risk.db`).
2. Executes `sql/feature_engineering.sql` to build `model_features` via a
   LEFT JOIN and strictly past-only SQL window functions.
3. Runs automated zero-leakage assertions and verifies fraud-rate lift across
   the newly engineered SQL features.
"""

from pathlib import Path
import json
import sqlite3
import time
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
DB_PATH = PROJECT_ROOT / "data" / "fraud_risk.db"
SQL_PATH = PROJECT_ROOT / "sql" / "feature_engineering.sql"
OUT_DIR = PROJECT_ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

IDENTITY_KEEP_COLS = [
    "TransactionID", "DeviceType", "DeviceInfo",
    "id_01", "id_02", "id_12", "id_15", "id_28", "id_29",
    "id_30", "id_31", "id_35", "id_36", "id_37", "id_38",
]


def main() -> None:
    t0 = time.time()
    print("=" * 72)
    print("STAGE 2: SQLITE INGESTION & CAUSAL SQL FEATURE ENGINEERING")
    print("=" * 72)

    txn_path = RAW_DIR / "train_transaction.csv"
    id_path = RAW_DIR / "train_identity.csv"

    # Load only interpretable transaction columns (exclude 339 black-box V-cols)
    all_txn_cols = pd.read_csv(txn_path, nrows=0).columns.tolist()
    core_txn_cols = [c for c in all_txn_cols if not c.startswith("V")]

    print(f"[1] Reading CSVs ({len(core_txn_cols)} txn cols + {len(IDENTITY_KEEP_COLS)} identity cols)...")
    tx = pd.read_csv(txn_path, usecols=core_txn_cols)
    ident = pd.read_csv(id_path, usecols=IDENTITY_KEEP_COLS)

    # Rebuild fresh SQLite database
    if DB_PATH.exists():
        DB_PATH.unlink()

    print(f"[2] Ingesting into SQLite -> {DB_PATH.name}...")
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode = OFF;")
    conn.execute("PRAGMA synchronous = OFF;")
    conn.execute("PRAGMA temp_store = MEMORY;")

    tx.to_sql("raw_transactions", conn, if_exists="replace", index=False, chunksize=50_000)
    ident.to_sql("raw_identity", conn, if_exists="replace", index=False, chunksize=50_000)

    print("[3] Creating primary-key indexes on raw tables...")
    conn.execute("CREATE UNIQUE INDEX idx_raw_tx_id ON raw_transactions (TransactionID);")
    conn.execute("CREATE UNIQUE INDEX idx_raw_id_id ON raw_identity (TransactionID);")
    conn.commit()

    print(f"[4] Executing causal SQL pipeline -> {SQL_PATH.name}...")
    sql_start = time.time()
    sql_script = SQL_PATH.read_text(encoding="utf-8")
    conn.executescript(sql_script)
    conn.commit()
    print(f"    SQL execution completed in {time.time() - sql_start:.1f}s")

    # -------------------------------------------------------------------------
    # Automated Zero-Leakage & Integrity Assertions
    # -------------------------------------------------------------------------
    print("\n[5] Running Automated Zero-Leakage & Integrity Checks")
    row_count, fraud_count = conn.execute(
        "SELECT COUNT(*), SUM(isFraud) FROM model_features;"
    ).fetchone()
    assert row_count == len(tx), f"Row mismatch: {row_count} vs {len(tx)}"
    assert fraud_count == int(tx["isFraud"].sum()), "Fraud count mismatch!"

    # Check 1: Every entity's first transaction MUST have zero prior history & NULL prior avg
    bad_first_rows = conn.execute(
        """
        SELECT COUNT(*) FROM model_features
        WHERE is_first_ent_txn = 1
          AND (ent_prior_amt_avg IS NOT NULL OR ent_secs_since_prev IS NOT NULL OR ent_txn_cnt_1h > 0)
        """
    ).fetchone()[0]
    assert bad_first_rows == 0, f"Leakage detected in {bad_first_rows} first-txn rows!"

    # Check 2: No negative time deltas (strictly causal ordering)
    neg_deltas = conn.execute(
        """
        SELECT COUNT(*) FROM model_features
        WHERE ent_secs_since_prev < 0 OR card1_secs_since_prev < 0
        """
    ).fetchone()[0]
    assert neg_deltas == 0, f"Negative time delta detected in {neg_deltas} rows!"

    # Column count of final engineered table
    cols = [r[1] for r in conn.execute("PRAGMA table_info(model_features);").fetchall()]
    print(f"    PASS: Row count exact match         = {row_count:,} (frauds: {fraud_count:,})")
    print(f"    PASS: Total engineered table cols   = {len(cols)}")
    print(f"    PASS: First-txn zero-leakage check  = 0 violations")
    print(f"    PASS: Non-negative time delta check = 0 violations")

    # Spot-check our real teaching entity (10023_204)
    print("\n[6] Spot-Check Real Entity '10023_204' (First 5 Transactions):")
    spot = pd.read_sql_query(
        """
        SELECT TransactionID, isFraud, TransactionAmt, ProductCD,
               ent_prior_txn_cnt, ROUND(ent_prior_amt_avg, 2) AS prior_avg,
               ent_amt_to_hist_ratio AS amt_ratio,
               ent_txn_cnt_24h AS cnt_24h,
               ROUND(ent_secs_since_prev / 60.0, 1) AS mins_since_prev
        FROM model_features
        WHERE card_entity = '10023_204'
        ORDER BY TransactionDT, TransactionID
        LIMIT 5;
        """,
        conn,
    )
    print(spot.to_string(index=False))

    # Signal verification: fraud rate lift on our newly engineered SQL features
    print("\n[7] Fraud-Rate Signal Verification on New SQL Features (Baseline = 3.50%):")
    signal_queries = {
        "has_identity_record = 1": "has_identity_record = 1",
        "email_domain_mismatch = 1": "email_domain_mismatch = 1",
        "is_addr_missing = 1": "is_addr_missing = 1",
        "ent_txn_cnt_1h >= 2 (burst velocity)": "ent_txn_cnt_1h >= 2",
        "ent_txn_cnt_24h >= 5 (high 24h velocity)": "ent_txn_cnt_24h >= 5",
        "ent_amt_to_hist_ratio >= 3.0 (3x+ spend spike)": "ent_amt_to_hist_ratio >= 3.0",
        "is_night_hour = 1": "is_night_hour = 1",
        "is_round_dollar = 0 (odd cents / FX)": "is_round_dollar = 0",
        "card1_addr_changed = 1 (billing region shift)": "card1_addr_changed = 1",
    }
    signal_summary = {}
    for label, cond in signal_queries.items():
        cnt, frd = conn.execute(
            f"SELECT COUNT(*), SUM(isFraud) FROM model_features WHERE {cond};"
        ).fetchone()
        rate = frd / cnt if cnt else 0.0
        lift = rate / (fraud_count / row_count)
        signal_summary[label] = {
            "txns": int(cnt),
            "frauds": int(frd),
            "fraud_rate": round(rate, 4),
            "lift_vs_baseline": round(lift, 2),
        }
        print(f"    {label:<46s} | {cnt:>7,} txns | {rate:6.2%} fraud ({lift:4.2f}x baseline)")

    # Save Stage 2 summary JSON
    out = {
        "sqlite_db": "data/fraud_risk.db",
        "table_name": "model_features",
        "row_count": int(row_count),
        "fraud_count": int(fraud_count),
        "column_count": len(cols),
        "leakage_checks_passed": True,
        "sql_signal_verification": signal_summary,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    out_file = OUT_DIR / "02_sql_features_summary.json"
    with open(out_file, "w") as f:
        json.dump(out, f, indent=2)

    conn.close()
    print(f"\nSaved SQL feature summary -> {out_file} (Total elapsed: {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
