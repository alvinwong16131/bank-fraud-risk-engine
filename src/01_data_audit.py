"""
Stage 1: Raw Data Provenance, Schema & Quality Audit
====================================================
Audits the IEEE-CIS (Vesta Corporation) real-world e-commerce card payment
dataset BEFORE touching any modeling or feature engineering.

Why banks run this stage first:
1. Verify primary-key integrity and relational join coverage across tables.
2. Quantify exact class imbalance (counts AND dollar exposure).
3. Verify the timestamp range (`TransactionDT`) and check for non-stationarity
   (fraud rate shifting over time -> proves why chronological OOT splits matter).
4. Separate human-interpretable banking/payment columns from black-box
   proprietary columns (`V1`-`V339`) for transparent model governance.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUT_DIR = PROJECT_ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    txn_path = RAW_DIR / "train_transaction.csv"
    id_path = RAW_DIR / "train_identity.csv"

    print("=" * 72)
    print("STAGE 1: DATA PROVENANCE & QUALITY AUDIT (IEEE-CIS / VESTA CORP)")
    print("=" * 72)

    # Read headers first so we know full schema without loading 339 V-cols unnecessarily twice
    txn_cols = pd.read_csv(txn_path, nrows=0).columns.tolist()
    id_cols = pd.read_csv(id_path, nrows=0).columns.tolist()

    v_cols = [c for c in txn_cols if c.startswith("V")]
    c_cols = [c for c in txn_cols if c.startswith("C")]
    d_cols = [c for c in txn_cols if c.startswith("D")]
    m_cols = [c for c in txn_cols if c.startswith("M")]
    card_cols = [c for c in txn_cols if c.startswith("card")]

    print(f"\n[1] Raw Table Schema")
    print(f"    train_transaction.csv : {len(txn_cols)} columns")
    print(f"      - Keys / Target     : TransactionID, isFraud, TransactionDT")
    print(f"      - Payment / Product : TransactionAmt, ProductCD")
    print(f"      - Card attributes   : {len(card_cols)} ({card_cols})")
    print(f"      - Address / Dist    : addr1, addr2, dist1, dist2")
    print(f"      - Email domains     : P_emaildomain, R_emaildomain")
    print(f"      - Count / Delta / M : {len(c_cols)} C-cols, {len(d_cols)} D-cols, {len(m_cols)} M-cols")
    print(f"      - Vesta V-features  : {len(v_cols)} anonymized proprietary columns (V1..V339)")
    print(f"    train_identity.csv    : {len(id_cols)} columns (DeviceType, DeviceInfo, id_01..id_38)")

    # Load interpretable columns from transaction table + full identity table
    core_txn_cols = [c for c in txn_cols if not c.startswith("V")]
    print(f"\nLoading {len(core_txn_cols)} core transaction columns + {len(id_cols)} identity columns...")
    tx = pd.read_csv(txn_path, usecols=core_txn_cols)
    ident = pd.read_csv(id_path)

    n_tx = len(tx)
    n_id = len(ident)
    tx_pk_unique = tx["TransactionID"].is_unique
    id_pk_unique = ident["TransactionID"].is_unique
    matched_ids = tx["TransactionID"].isin(ident["TransactionID"]).sum()
    id_match_rate = matched_ids / n_tx

    print(f"\n[2] Primary Key & Relational Join Integrity")
    print(f"    Transaction rows      : {n_tx:,} (TransactionID unique: {tx_pk_unique})")
    print(f"    Identity rows         : {n_id:,} (TransactionID unique: {id_pk_unique})")
    print(f"    LEFT JOIN match rate  : {matched_ids:,} / {n_tx:,} ({id_match_rate:.2%})")
    print(f"    Exact duplicate rows  : {tx.duplicated().sum():,}")

    # Target & Dollar Exposure
    fraud_mask = tx["isFraud"] == 1
    n_fraud = int(fraud_mask.sum())
    n_legit = int((~fraud_mask).sum())
    fraud_rate = n_fraud / n_tx

    total_vol = float(tx["TransactionAmt"].sum())
    fraud_vol = float(tx.loc[fraud_mask, "TransactionAmt"].sum())
    legit_vol = float(tx.loc[~fraud_mask, "TransactionAmt"].sum())

    print(f"\n[3] Class Balance & Financial Exposure (USD)")
    print(f"    Legitimate (0)        : {n_legit:,} ({1 - fraud_rate:.2%}) | Volume: ${legit_vol:,.2f}")
    print(f"    Fraud      (1)        : {n_fraud:,} ({fraud_rate:.2%})  | Volume: ${fraud_vol:,.2f} ({fraud_vol/total_vol:.2%} of $ volume)")
    print(f"    Legit Amount (median / mean / p95) : ${tx.loc[~fraud_mask, 'TransactionAmt'].median():,.2f} / ${tx.loc[~fraud_mask, 'TransactionAmt'].mean():,.2f} / ${tx.loc[~fraud_mask, 'TransactionAmt'].quantile(0.95):,.2f}")
    print(f"    Fraud Amount (median / mean / p95) : ${tx.loc[fraud_mask, 'TransactionAmt'].median():,.2f} / ${tx.loc[fraud_mask, 'TransactionAmt'].mean():,.2f} / ${tx.loc[fraud_mask, 'TransactionAmt'].quantile(0.95):,.2f}")

    # Check fraud rate with vs without identity table match (real business insight!)
    tx["has_identity"] = tx["TransactionID"].isin(ident["TransactionID"]).astype(int)
    id_fraud_rates = tx.groupby("has_identity")["isFraud"].agg(["count", "sum", "mean"])
    print(f"\n[4] Identity Coverage vs. Fraud Rate (Why LEFT JOIN matters)")
    for k, row in id_fraud_rates.iterrows():
        label = "Has Identity Record" if k == 1 else "No Identity Record "
        print(f"    {label} : {int(row['count']):>7,} txns | {int(row['sum']):>6,} fraud ({row['mean']:.2%})")

    # Time span & monthly stability
    min_dt = int(tx["TransactionDT"].min())
    max_dt = int(tx["TransactionDT"].max())
    span_days = (max_dt - min_dt) / 86400.0
    is_monotonic = bool(tx["TransactionDT"].is_monotonic_increasing)
    tx["month_bin"] = ((tx["TransactionDT"] - min_dt) // (30 * 86400)).astype(int) + 1
    monthly = tx.groupby("month_bin").agg(
        txns=("isFraud", "count"),
        frauds=("isFraud", "sum"),
        fraud_rate=("isFraud", "mean"),
        fraud_usd=("TransactionAmt", lambda s: s[tx.loc[s.index, "isFraud"] == 1].sum()),
    )

    print(f"\n[5] Chronological Time Span & Temporal Drift Check")
    print(f"    TransactionDT range   : {min_dt:,}s to {max_dt:,}s ({span_days:.1f} days ~ {span_days/30:.1f} months)")
    print(f"    Sorted chronologically: {is_monotonic}")
    print(f"    30-Day Period Breakdown:")
    for m, row in monthly.iterrows():
        print(f"      Month {m}: {int(row['txns']):>7,} txns | {int(row['frauds']):>5,} fraud ({row['fraud_rate']:.2%}) | Fraud $: ${row['fraud_usd']:>11,.2f}")

    # ProductCD breakdown
    prod = tx.groupby("ProductCD")["isFraud"].agg(["count", "sum", "mean"]).sort_values("mean", ascending=False)
    print(f"\n[6] Fraud Rate by Product Category (ProductCD)")
    for p, row in prod.iterrows():
        print(f"    Product {p}: {int(row['count']):>7,} txns | {int(row['sum']):>5,} fraud ({row['mean']:.2%})")

    # Proxy Card Entity feasibility for SQL window functions
    # In real payments, card1 (card issuer/account bin proxy) + addr1 (billing region) approximates a cardholder entity
    entity_key = tx["card1"].astype(str) + "_" + tx["addr1"].fillna(-1).astype(int).astype(str)
    entity_counts = entity_key.value_counts()
    repeat_txn_share = entity_key.isin(entity_counts[entity_counts >= 2].index).mean()
    multi5_txn_share = entity_key.isin(entity_counts[entity_counts >= 5].index).mean()

    print(f"\n[7] Proxy Card Entity Key (card1 + addr1) for Causal SQL Features")
    print(f"    Unique (card1, addr1) entities : {entity_counts.shape[0]:,}")
    print(f"    Txns with >=2 entity history   : {repeat_txn_share:.2%}")
    print(f"    Txns with >=5 entity history   : {multi5_txn_share:.2%}")

    # Missingness overview on key interpretable columns
    key_check = [
        "TransactionAmt", "ProductCD", "card1", "card2", "card3", "card4", "card5", "card6",
        "addr1", "addr2", "dist1", "P_emaildomain", "R_emaildomain", "D1", "D10", "D15",
        "M1", "M4", "M6", "C1", "C13"
    ]
    print(f"\n[8] Missingness Check (Selected Core Payment Columns)")
    missing_summary = {}
    for col in key_check:
        pct = float(tx[col].isna().mean())
        missing_summary[col] = round(pct, 4)
        print(f"    {col:<16s}: {pct:6.2%} missing")

    # Save machine-readable audit report
    summary = {
        "dataset": "IEEE-CIS Fraud Detection (Vesta Corporation)",
        "n_transactions": n_tx,
        "n_identity_rows": n_id,
        "identity_match_rate": round(id_match_rate, 4),
        "n_raw_transaction_cols": len(txn_cols),
        "n_raw_identity_cols": len(id_cols),
        "n_vesta_v_cols": len(v_cols),
        "n_fraud": n_fraud,
        "n_legit": n_legit,
        "fraud_rate": round(fraud_rate, 6),
        "total_volume_usd": round(total_vol, 2),
        "fraud_volume_usd": round(fraud_vol, 2),
        "fraud_volume_share": round(fraud_vol / total_vol, 4),
        "time_span_days": round(span_days, 2),
        "unique_card_addr_entities": int(entity_counts.shape[0]),
        "repeat_entity_txn_share": round(float(repeat_txn_share), 4),
        "monthly_breakdown": {
            f"month_{int(m)}": {
                "txns": int(r["txns"]),
                "frauds": int(r["frauds"]),
                "fraud_rate": round(float(r["fraud_rate"]), 5),
                "fraud_usd": round(float(r["fraud_usd"]), 2),
            }
            for m, r in monthly.iterrows()
        },
        "missing_rates_core": missing_summary,
    }
    out_file = OUT_DIR / "01_data_audit_summary.json"
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved audit report -> {out_file}")


if __name__ == "__main__":
    main()
