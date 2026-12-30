"""
Stage 3: Exploratory Risk Analysis & Chronological Out-of-Time (OOT) Split
==========================================================================
1. Reads engineered features from SQLite (`data/fraud_risk.db` -> `model_features`).
2. Enforces a strict chronological Out-of-Time split:
     - Train      : Months 1-4 (`month_bin <= 4`)
     - Validation : Month 5    (`month_bin == 5`) -> tuning & threshold calibration
     - OOT Test   : Months 6-7 (`month_bin >= 6`) -> locked future holdout
3. Produces two publication-grade EDA charts (`outputs/`) and saves verified
   split statistics to `outputs/03_eda_split_summary.json`.
"""

from pathlib import Path
import json
import sqlite3
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "data" / "fraud_risk.db"
OUT_DIR = PROJECT_ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Clean corporate banking palette
NAVY = "#1B365D"
BLUE = "#2B6CB0"
TEAL = "#0D9488"
AMBER = "#D97706"
CRIMSON = "#C53030"
SLATE = "#64748B"
LIGHT_BG = "#F8FAFC"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
})


def main() -> None:
    print("=" * 72)
    print("STAGE 3: EDA & CHRONOLOGICAL OUT-OF-TIME (OOT) SPLIT")
    print("=" * 72)

    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        """
        SELECT TransactionID, isFraud, TransactionDT, month_bin, TransactionAmt,
               ProductCD, has_identity_record, is_addr_missing,
               ent_txn_cnt_1h, ent_txn_cnt_24h, ent_amt_to_hist_ratio,
               is_night_hour, email_domain_mismatch, DeviceType
        FROM model_features
        ORDER BY TransactionDT, TransactionID
        """,
        conn,
    )
    conn.close()

    # -------------------------------------------------------------------------
    # 1. Strict Chronological Split (Months 1-4 / Month 5 / Months 6-7)
    # -------------------------------------------------------------------------
    train_mask = df["month_bin"] <= 4
    val_mask = df["month_bin"] == 5
    test_mask = df["month_bin"] >= 6

    splits = {
        "train_m1_m4": df[train_mask],
        "val_m5": df[val_mask],
        "oot_test_m6_m7": df[test_mask],
    }

    # Automated chronological boundary assertions (zero overlap!)
    assert splits["train_m1_m4"]["TransactionDT"].max() < splits["val_m5"]["TransactionDT"].min()
    assert splits["val_m5"]["TransactionDT"].max() < splits["oot_test_m6_m7"]["TransactionDT"].min()
    assert sum(len(s) for s in splits.values()) == len(df)

    print("\n[1] Verified Chronological Out-of-Time (OOT) Split (Zero Time Overlap)")
    print(f"    {'Split':<18s} | {'Rows':>9s} | {'Share':>6s} | {'Frauds':>7s} | {'Rate':>6s} | {'Fraud Loss (USD)':>16s}")
    print("    " + "-" * 74)
    split_summary = {}
    for name, sub in splits.items():
        n = len(sub)
        f = int(sub["isFraud"].sum())
        r = f / n
        f_usd = float(sub.loc[sub["isFraud"] == 1, "TransactionAmt"].sum())
        tot_usd = float(sub["TransactionAmt"].sum())
        split_summary[name] = {
            "rows": int(n),
            "row_share": round(n / len(df), 4),
            "frauds": f,
            "fraud_rate": round(r, 5),
            "total_usd": round(tot_usd, 2),
            "fraud_usd": round(f_usd, 2),
            "min_dt": int(sub["TransactionDT"].min()),
            "max_dt": int(sub["TransactionDT"].max()),
        }
        print(f"    {name:<18s} | {n:>9,} | {n/len(df):6.1%} | {f:>7,} | {r:6.2%} | ${f_usd:>15,.2f}")

    # -------------------------------------------------------------------------
    # 2. Chart 1: Temporal Concept Drift + SQL Signal Lift (2-panel)
    # -------------------------------------------------------------------------
    monthly = df.groupby("month_bin").agg(
        txns=("isFraud", "count"),
        frauds=("isFraud", "sum"),
        fraud_rate=("isFraud", "mean"),
    ).reset_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: Monthly Volume & Fraud Rate Drift with OOT Split Shading
    ax1.set_facecolor(LIGHT_BG)
    bar_colors = [BLUE if m <= 4 else (AMBER if m == 5 else CRIMSON) for m in monthly["month_bin"]]
    ax1.bar(monthly["month_bin"], monthly["txns"] / 1000.0, color=bar_colors, alpha=0.35, width=0.62, label="Txns (k)")
    ax1.set_xlabel("Chronological 30-Day Period (Month)", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_ylabel("Transaction Volume (Thousands)", fontsize=10, color=SLATE)
    ax1.set_xticks(monthly["month_bin"])
    ax1.set_xticklabels([f"M{m}" for m in monthly["month_bin"]])
    ax1.set_ylim(0, 160)
    ax1.grid(axis="y")

    ax1_r = ax1.twinx()
    ax1_r.plot(monthly["month_bin"], monthly["fraud_rate"] * 100, color=NAVY, marker="o", linewidth=2.4, markersize=6.5, label="Fraud Rate (%)")
    for _, row in monthly.iterrows():
        ax1_r.annotate(
            f"{row['fraud_rate']*100:.2f}%",
            (row["month_bin"], row["fraud_rate"] * 100),
            textcoords="offset points", xytext=(0, 8), ha="center",
            fontsize=8.5, fontweight="bold", color=NAVY,
        )
    ax1_r.set_ylabel("Monthly Fraud Rate (%)", fontsize=10, fontweight="bold", color=NAVY)
    ax1_r.set_ylim(0, 5.6)
    ax1_r.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))

    # Split dividers & regime labels
    ax1.axvline(4.5, color=AMBER, linestyle="--", linewidth=1.4)
    ax1.axvline(5.5, color=CRIMSON, linestyle="--", linewidth=1.4)
    ax1.text(2.5, 148, "TRAIN (M1–M4)\n70.2%", ha="center", va="top", fontsize=8.5, fontweight="bold", color=BLUE,
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=BLUE, alpha=0.9))
    ax1.text(5.0, 148, "VAL\n(M5)", ha="center", va="top", fontsize=8.5, fontweight="bold", color=AMBER,
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=AMBER, alpha=0.9))
    ax1.text(6.5, 148, "OOT TEST\n(M6–M7)", ha="center", va="top", fontsize=8.5, fontweight="bold", color=CRIMSON,
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=CRIMSON, alpha=0.9))
    ax1.set_title("A. Monthly Concept Drift & Strict Chronological OOT Split", fontsize=11.5, fontweight="bold", color=NAVY, pad=12)

    # Panel B: Fraud Rate & Lift Across Key SQL-Engineered Signals (Computed on Train M1-M4 only!)
    tr = splits["train_m1_m4"]
    base_tr = tr["isFraud"].mean()
    sig_rows = [
        ("Missing Billing Addr\n(is_addr_missing=1)", tr["is_addr_missing"] == 1),
        ("Product Code = C\n(High-Risk Digital)", tr["ProductCD"] == "C"),
        ("Device/Identity Logged\n(LEFT JOIN matched)", tr["has_identity_record"] == 1),
        ("1-Hour Burst Velocity\n(ent_txn_cnt_1h >= 2)", tr["ent_txn_cnt_1h"] >= 2),
        ("24-Hour High Velocity\n(ent_txn_cnt_24h >= 5)", tr["ent_txn_cnt_24h"] >= 5),
        ("3x+ Spend Spike\n(amt_to_hist_ratio >= 3)", tr["ent_amt_to_hist_ratio"] >= 3.0),
        ("All Train Baseline\n(M1–M4 Overall)", pd.Series(True, index=tr.index)),
    ]
    sig_df = pd.DataFrame([
        {
            "label": lbl,
            "rate": tr.loc[mask, "isFraud"].mean() * 100,
            "lift": tr.loc[mask, "isFraud"].mean() / base_tr,
            "cnt": int(mask.sum()),
        }
        for lbl, mask in sig_rows
    ]).iloc[::-1]

    ax2.set_facecolor(LIGHT_BG)
    colors_b = [SLATE if "Baseline" in l else (CRIMSON if r >= 10 else (AMBER if r >= 6 else TEAL))
                for l, r in zip(sig_df["label"], sig_df["rate"])]
    bars = ax2.barh(sig_df["label"], sig_df["rate"], color=colors_b, height=0.62, alpha=0.9)
    ax2.axvline(base_tr * 100, color=NAVY, linestyle="--", linewidth=1.2)
    for bar, (_, r) in zip(bars, sig_df.iterrows()):
        ax2.text(
            bar.get_width() + 0.25, bar.get_y() + bar.get_height() / 2,
            f"{r['rate']:.2f}% ({r['lift']:.1f}x)",
            va="center", fontsize=8.8, fontweight="bold", color=NAVY,
        )
    ax2.set_xlim(0, 15.2)
    ax2.set_xlabel("Train-Set Fraud Rate (%) & Lift vs. Baseline", fontsize=10, fontweight="bold", color=NAVY)
    ax2.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2.grid(axis="x")
    ax2.set_title("B. Fraud Risk Lift of Causal SQL Signals (Train M1–M4)", fontsize=11.5, fontweight="bold", color=NAVY, pad=12)

    plt.tight_layout(pad=2.0)
    chart1 = OUT_DIR / "01_eda_temporal_drift_and_split.png"
    plt.savefig(chart1, dpi=300, bbox_inches="tight")
    plt.close()

    # -------------------------------------------------------------------------
    # 3. Chart 2: Product Exposure (Rate vs. Dollar Loss) & Amount Band Risk
    # -------------------------------------------------------------------------
    prod = tr.groupby("ProductCD").agg(
        txns=("isFraud", "count"),
        frauds=("isFraud", "sum"),
        fraud_rate=("isFraud", "mean"),
        fraud_usd=("TransactionAmt", lambda s: s[tr.loc[s.index, "isFraud"] == 1].sum()),
    ).sort_values("fraud_usd", ascending=False)

    bins = [0, 25, 50, 100, 250, 500, 1e9]
    labels = ["<$25", "$25–50", "$50–100", "$100–250", "$250–500", "$500+"]
    tr_copy = tr[["TransactionAmt", "isFraud"]].copy()
    tr_copy["amt_band"] = pd.cut(tr_copy["TransactionAmt"], bins=bins, labels=labels, right=False)
    amt_grp = tr_copy.groupby("amt_band", observed=False).agg(
        txns=("isFraud", "count"),
        frauds=("isFraud", "sum"),
        fraud_rate=("isFraud", "mean"),
        fraud_usd=("TransactionAmt", lambda s: s[tr_copy.loc[s.index, "isFraud"] == 1].sum()),
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.0), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: ProductCD Dollar Loss vs Fraud Rate
    ax1.set_facecolor(LIGHT_BG)
    x = np.arange(len(prod))
    ax1.bar(x, prod["fraud_usd"] / 1000.0, width=0.55, color=BLUE, alpha=0.82, label="Fraud Loss ($k)")
    for i, (code, r) in enumerate(prod.iterrows()):
        ax1.text(i, r["fraud_usd"] / 1000.0 + 25, f"${r['fraud_usd']/1000:.0f}k", ha="center", fontsize=8.8, fontweight="bold", color=BLUE)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Product {c}" for c in prod.index], fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Total Fraud Loss ($ Thousands, Train M1–M4)", fontsize=9.8, fontweight="bold", color=BLUE)
    ax1.set_ylim(0, prod["fraud_usd"].max() / 1000.0 * 1.22)
    ax1.grid(axis="y")

    ax1_r = ax1.twinx()
    ax1_r.plot(x, prod["fraud_rate"] * 100, color=CRIMSON, marker="s", linewidth=2.2, markersize=7, label="Fraud Rate (%)")
    for i, (_, r) in enumerate(prod.iterrows()):
        ax1_r.annotate(f"{r['fraud_rate']*100:.1f}%", (i, r["fraud_rate"] * 100),
                       textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.8, fontweight="bold", color=CRIMSON)
    ax1_r.set_ylabel("Fraud Rate (%)", fontsize=9.8, fontweight="bold", color=CRIMSON)
    ax1_r.set_ylim(0, 15.0)
    ax1_r.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax1.set_title("A. Product Risk: High Fraud Rate (C) vs. Largest $ Loss (W)", fontsize=11, fontweight="bold", color=NAVY, pad=12)

    # Panel B: Amount Band Fraud Rate & Dollar Share
    ax2.set_facecolor(LIGHT_BG)
    xb = np.arange(len(amt_grp))
    total_tr_fraud_usd = amt_grp["fraud_usd"].sum()
    ax2.bar(xb, amt_grp["fraud_usd"] / total_tr_fraud_usd * 100, width=0.58, color=TEAL, alpha=0.82)
    for i, (_, r) in enumerate(amt_grp.iterrows()):
        pct_usd = r["fraud_usd"] / total_tr_fraud_usd * 100
        # Place tall bar labels cleanly inside the lower-middle of the bar, well clear of the orange line
        if pct_usd >= 20:
            ax2.text(i, pct_usd * 0.45, f"{pct_usd:.1f}%", ha="center", va="center", fontsize=9.0, fontweight="bold", color="white")
        else:
            ax2.text(i, pct_usd + 0.9, f"{pct_usd:.1f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=TEAL)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels, fontsize=9.2, fontweight="bold")
    ax2.set_ylabel("Share of Total Fraud $ Losses (%)", fontsize=9.8, fontweight="bold", color=TEAL)
    ax2.set_ylim(0, 38)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2.grid(axis="y")

    ax2_r = ax2.twinx()
    ax2_r.plot(xb, amt_grp["fraud_rate"] * 100, color=AMBER, marker="o", linewidth=2.3, markersize=6.5)
    for i, (_, r) in enumerate(amt_grp.iterrows()):
        ax2_r.annotate(
            f"{r['fraud_rate']*100:.1f}%",
            (i, r["fraud_rate"] * 100),
            textcoords="offset points", xytext=(0, 9), ha="center",
            fontsize=8.5, fontweight="bold", color=AMBER,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85),
        )
    ax2_r.set_ylabel("Fraud Rate (%)", fontsize=9.8, fontweight="bold", color=AMBER)
    ax2_r.set_ylim(0, 8.6)
    ax2_r.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2.set_title("B. Dollar Loss Concentration by Ticket Size (Train M1–M4)", fontsize=11, fontweight="bold", color=NAVY, pad=12)

    plt.tight_layout(pad=2.0)
    chart2 = OUT_DIR / "02_eda_product_and_amount_risk.png"
    plt.savefig(chart2, dpi=300, bbox_inches="tight")
    plt.close()

    # Print key EDA takeaways
    print("\n[2] Train-Set Product Risk Breakdown (M1–M4):")
    for code, r in prod.iterrows():
        print(f"    Product {code}: {int(r['txns']):>7,} txns | {r['fraud_rate']:6.2%} rate | ${r['fraud_usd']:>11,.2f} fraud loss")

    print("\n[3] Train-Set Ticket-Size Dollar Concentration (M1–M4):")
    for band, r in amt_grp.iterrows():
        print(f"    {str(band):<10s}: {int(r['txns']):>7,} txns | {r['fraud_rate']:6.2%} rate | {r['fraud_usd']/total_tr_fraud_usd:5.1%} of total fraud $")

    # Save summary JSON
    summary = {
        "split_rule": "Chronological Out-of-Time: Train (M1-M4), Validation (M5), OOT Test (M6-M7)",
        "zero_time_overlap_verified": True,
        "splits": split_summary,
        "train_product_breakdown": {
            code: {
                "txns": int(r["txns"]),
                "frauds": int(r["frauds"]),
                "fraud_rate": round(float(r["fraud_rate"]), 4),
                "fraud_usd": round(float(r["fraud_usd"]), 2),
            }
            for code, r in prod.iterrows()
        },
        "train_amount_band_breakdown": {
            str(band): {
                "txns": int(r["txns"]),
                "fraud_rate": round(float(r["fraud_rate"]), 4),
                "fraud_usd_share": round(float(r["fraud_usd"] / total_tr_fraud_usd), 4),
            }
            for band, r in amt_grp.iterrows()
        },
        "charts": [str(chart1.name), str(chart2.name)],
    }
    out_file = OUT_DIR / "03_eda_split_summary.json"
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved charts -> {chart1.name}, {chart2.name}")
    print(f"Saved split summary -> {out_file}")


if __name__ == "__main__":
    main()
