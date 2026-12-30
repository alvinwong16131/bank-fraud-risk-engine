"""
Stage 5: Operational Capacity & Dollar-Cost Policy Calibration
===============================================================
Uses ONLY Validation (Month 5) to calibrate decision thresholds and rules,
then evaluates ONCE on the untouched Out-of-Time Test Set (Months 6-7).

Implements three banking-grade operational decision tracks:
  1. Capacity-Constrained Queue : Fixed FPR <= 1.0% and <= 2.0% alert caps.
  2. Dollar-Cost Minimization   : Minimizes
       Total Cost = Missed Fraud Losses ($) + C_review * Total Alerts
     across C_review = $5, $15 (Base Case), and $30, comparing:
       (a) No-Model Baseline (absorb all fraud)
       (b) v1 Classroom Oversampled LogReg @ 0.50 cutoff
       (c) v2 LightGBM @ Default 0.50 cutoff
       (d) v2 LightGBM @ Val-Optimal Probability Threshold (p >= t*)
       (e) v2 LightGBM @ Expected-Loss Rule (p * TransactionAmt >= C_review)
  3. 3-Tier Banking Action Policy: Auto-Approve / Automated Step-Up Auth /
     Manual Analyst Hold (balancing bank P&L with small-ticket customer safety).
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from sklearn.calibration import calibration_curve

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUT_DIR = PROJECT_ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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


def compute_cost_metrics(y_true: np.ndarray, amts: np.ndarray, flagged: np.ndarray, c_review: float) -> dict:
    flagged = flagged.astype(bool)
    is_fraud = y_true == 1
    tp = int((flagged & is_fraud).sum())
    fp = int((flagged & ~is_fraud).sum())
    fn = int((~flagged & is_fraud).sum())
    tn = int((~flagged & ~is_fraud).sum())

    total_fraud_usd = float(amts[is_fraud].sum())
    caught_fraud_usd = float(amts[flagged & is_fraud].sum())
    missed_fraud_usd = float(amts[~flagged & is_fraud].sum())
    review_cost_usd = float((tp + fp) * c_review)
    total_cost_usd = missed_fraud_usd + review_cost_usd
    savings_vs_nomodel_usd = total_fraud_usd - total_cost_usd
    savings_vs_nomodel_pct = savings_vs_nomodel_usd / total_fraud_usd if total_fraud_usd > 0 else 0.0

    return {
        "alerts": tp + fp,
        "alert_rate": round((tp + fp) / len(y_true), 5),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "fpr": round(fp / (fp + tn), 5) if (fp + tn) else 0.0,
        "precision": round(tp / (tp + fp), 4) if (tp + fp) else 0.0,
        "recall": round(tp / (tp + fn), 4) if (tp + fn) else 0.0,
        "dollar_capture": round(caught_fraud_usd / total_fraud_usd, 4) if total_fraud_usd else 0.0,
        "caught_fraud_usd": round(caught_fraud_usd, 2),
        "missed_fraud_usd": round(missed_fraud_usd, 2),
        "review_cost_usd": round(review_cost_usd, 2),
        "total_cost_usd": round(total_cost_usd, 2),
        "net_savings_vs_nomodel_usd": round(savings_vs_nomodel_usd, 2),
        "net_savings_vs_nomodel_pct": round(savings_vs_nomodel_pct, 4),
    }


def main() -> None:
    print("=" * 76)
    print("STAGE 5: OPERATIONAL CAPACITY & DOLLAR-COST POLICY CALIBRATION")
    print("=" * 76)

    bundle = joblib.load(DATA_DIR / "stage4_artifacts.joblib")
    val_df = bundle["val_preds"]
    oot_df = bundle["oot_preds"]

    y_val = val_df["isFraud"].values.astype(int)
    amt_val = val_df["TransactionAmt"].values.astype(float)
    p_val = val_df["p_lgb_v2"].values.astype(float)

    y_oot = oot_df["isFraud"].values.astype(int)
    amt_oot = oot_df["TransactionAmt"].values.astype(float)
    p_oot = oot_df["p_lgb_v2"].values.astype(float)
    p_v1_oot = oot_df["p_v1_lr_os"].values.astype(float)
    p_lr_oot = oot_df["p_lr_bal"].values.astype(float)

    nomodel_val_loss = float(amt_val[y_val == 1].sum())
    nomodel_oot_loss = float(amt_oot[y_oot == 1].sum())

    print(f"Validation (M5)     : {len(val_df):,} txns | {y_val.sum():,} frauds | No-Model Loss = ${nomodel_val_loss:,.2f}")
    print(f"OOT Test   (M6–M7)  : {len(oot_df):,} txns | {y_oot.sum():,} frauds | No-Model Loss = ${nomodel_oot_loss:,.2f}")

    # =========================================================================
    # TRACK 1: CAPACITY-CONSTRAINED QUEUE (FPR <= 1% & 2% Calibrated on Val M5)
    # =========================================================================
    print("\n" + "-" * 76)
    print("[TRACK 1] Capacity-Constrained Queue (Thresholds Locked on Val M5 -> OOT M6–M7)")
    print("-" * 76)

    cap_results = {}
    for target_fpr, label in [(0.01, "fpr_1pct"), (0.02, "fpr_2pct")]:
        th = float(np.quantile(p_val[y_val == 0], 1.0 - target_fpr))
        m_val = compute_cost_metrics(y_val, amt_val, p_val >= th, c_review=15.0)
        m_oot = compute_cost_metrics(y_oot, amt_oot, p_oot >= th, c_review=15.0)
        lift = m_oot["precision"] / y_oot.mean()
        cap_results[label] = {
            "target_fpr": target_fpr,
            "val_locked_threshold": round(th, 5),
            "val_m5": m_val,
            "oot_m6_m7": m_oot,
            "oot_precision_lift": round(lift, 2),
        }
        print(
            f"  Target FPR <= {target_fpr:.0%} | Locked t = {th:.4f} | OOT Actual FPR = {m_oot['fpr']:.2%} | "
            f"Alerts = {m_oot['alerts']:,} ({m_oot['alert_rate']:.2%}) | "
            f"Prec = {m_oot['precision']:.1%} ({lift:.1f}x lift) | "
            f"Rec = {m_oot['recall']:.1%} | $ Caught = ${m_oot['caught_fraud_usd']:,.0f} ({m_oot['dollar_capture']:.1%})"
        )

    # =========================================================================
    # TRACK 2: DOLLAR-COST MINIMIZATION ACROSS $5 / $15 (BASE) / $30 REVIEW COST
    # =========================================================================
    print("\n" + "-" * 76)
    print("[TRACK 2] Dollar-Cost Minimization (Sensitivity: C_review = $5, $15, $30)")
    print("-" * 76)

    thresholds = np.linspace(0.01, 0.85, 169)
    cost_sensitivity = {}
    val_curves = {}
    oot_curves = {}

    for c_rev in [5.0, 15.0, 30.0]:
        # 1. Sweep flat probability threshold strictly on Validation M5
        val_costs = [compute_cost_metrics(y_val, amt_val, p_val >= t, c_rev)["total_cost_usd"] for t in thresholds]
        oot_costs = [compute_cost_metrics(y_oot, amt_oot, p_oot >= t, c_rev)["total_cost_usd"] for t in thresholds]
        best_idx = int(np.argmin(val_costs))
        t_star = float(thresholds[best_idx])

        val_curves[c_rev] = val_costs
        oot_curves[c_rev] = oot_costs

        # 2. Expected-Loss (Bayes-Optimal Dollar) Rule: flag if p * TransactionAmt >= k*
        #    Test theoretical k = C_review AND tune multiplier alpha on Val M5 for robustness
        alphas = np.linspace(0.6, 1.8, 25)
        el_val_costs = [
            compute_cost_metrics(y_val, amt_val, (p_val * amt_val) >= (a * c_rev), c_rev)["total_cost_usd"]
            for a in alphas
        ]
        best_alpha = float(alphas[int(np.argmin(el_val_costs))])
        k_star = best_alpha * c_rev

        # Evaluate all strategies ONCE on untouched OOT M6–M7
        m_nomodel = compute_cost_metrics(y_oot, amt_oot, np.zeros(len(y_oot), dtype=bool), c_rev)
        m_v1_050 = compute_cost_metrics(y_oot, amt_oot, p_v1_oot >= 0.50, c_rev)
        m_v2_050 = compute_cost_metrics(y_oot, amt_oot, p_oot >= 0.50, c_rev)
        m_v2_tstar = compute_cost_metrics(y_oot, amt_oot, p_oot >= t_star, c_rev)
        m_v2_el_theory = compute_cost_metrics(y_oot, amt_oot, (p_oot * amt_oot) >= c_rev, c_rev)
        m_v2_el_tuned = compute_cost_metrics(y_oot, amt_oot, (p_oot * amt_oot) >= k_star, c_rev)

        cost_sensitivity[f"c_{int(c_rev)}"] = {
            "c_review_usd": c_rev,
            "val_optimal_flat_threshold": round(t_star, 4),
            "val_optimal_el_multiplier": round(best_alpha, 2),
            "val_optimal_el_cutoff_usd": round(k_star, 2),
            "oot_no_model": m_nomodel,
            "oot_v1_oversampled_lr_050": m_v1_050,
            "oot_v2_lgb_default_050": m_v2_050,
            "oot_v2_lgb_flat_tstar": m_v2_tstar,
            "oot_v2_lgb_expected_loss_theory": m_v2_el_theory,
            "oot_v2_lgb_expected_loss_tuned": m_v2_el_tuned,
        }

        print(f"\n  Scenario: Investigation Cost = ${c_rev:.0f} / alert")
        print(f"    No-Model Baseline (do nothing)       | Cost: ${m_nomodel['total_cost_usd']:>10,.2f} | Alerts:      0")
        print(f"    v1 Classroom LogReg (oversamp, 0.50) | Cost: ${m_v1_050['total_cost_usd']:>10,.2f} | Alerts: {m_v1_050['alerts']:>6,} | Savings vs No-Model: {m_v1_050['net_savings_vs_nomodel_pct']:+6.1%}")
        print(f"    v2 LightGBM @ Default 0.50 cutoff    | Cost: ${m_v2_050['total_cost_usd']:>10,.2f} | Alerts: {m_v2_050['alerts']:>6,} | Savings vs No-Model: {m_v2_050['net_savings_vs_nomodel_pct']:+6.1%}")
        print(f"    v2 LightGBM @ Val Flat t*={t_star:.3f}     | Cost: ${m_v2_tstar['total_cost_usd']:>10,.2f} | Alerts: {m_v2_tstar['alerts']:>6,} | Savings vs No-Model: {m_v2_tstar['net_savings_vs_nomodel_pct']:+6.1%}")
        print(f"    v2 LightGBM @ Expected Loss >= ${c_rev:<4.0f}  | Cost: ${m_v2_el_theory['total_cost_usd']:>10,.2f} | Alerts: {m_v2_el_theory['alerts']:>6,} | Savings vs No-Model: {m_v2_el_theory['net_savings_vs_nomodel_pct']:+6.1%} (Recall {m_v2_el_theory['recall']:.1%}, $Cap {m_v2_el_theory['dollar_capture']:.1%}, FPR {m_v2_el_theory['fpr']:.2%})")
        print(f"    v2 LightGBM @ Tuned EL >= ${k_star:<6.2f}    | Cost: ${m_v2_el_tuned['total_cost_usd']:>10,.2f} | Alerts: {m_v2_el_tuned['alerts']:>6,} | Savings vs No-Model: {m_v2_el_tuned['net_savings_vs_nomodel_pct']:+6.1%}")

    # =========================================================================
    # TRACK 3: 3-TIER BANKING ACTION POLICY (Auto-Approve / Step-Up / Manual Hold)
    # Solves bank P&L + small-ticket customer trust simultaneously!
    # =========================================================================
    print("\n" + "-" * 76)
    print("[TRACK 3] 3-Tier Banking Action Policy (OOT Test M6–M7, Base Case $15 Manual / $1 Step-Up)")
    print("-" * 76)

    # Rules locked cleanly from Base Case ($15 manual review, $1 automated 3DS/OTP step-up):
    # - Tier 3 (Manual Hold & Review): Expected Loss >= $15 (worth $15 analyst labor)
    # - Tier 2 (Automated Step-Up OTP/3DS): Not Tier 3, AND probability >= t_2pct_fpr (catches small-ticket fraud & card-testing cheaply!)
    # - Tier 1 (Auto-Approve): All remaining safe transactions
    t_stepup = cap_results["fpr_2pct"]["val_locked_threshold"]
    tier3_mask = (p_oot * amt_oot) >= 15.0
    tier2_mask = (~tier3_mask) & (p_oot >= t_stepup)
    tier1_mask = (~tier3_mask) & (~tier2_mask)

    tier_rows = []
    for name, mask in [
        ("Tier 1: Auto-Approve", tier1_mask),
        ("Tier 2: Automated Step-Up (OTP/3DS)", tier2_mask),
        ("Tier 3: Manual Analyst Hold", tier3_mask),
    ]:
        n_tx = int(mask.sum())
        n_frd = int(y_oot[mask].sum())
        usd_frd = float(amt_oot[mask & (y_oot == 1)].sum())
        tier_rows.append({
            "tier": name,
            "txns": n_tx,
            "txn_share": round(n_tx / len(y_oot), 4),
            "frauds": n_frd,
            "fraud_share": round(n_frd / y_oot.sum(), 4),
            "fraud_rate": round(n_frd / n_tx, 4) if n_tx else 0.0,
            "fraud_usd": round(usd_frd, 2),
            "fraud_usd_share": round(usd_frd / nomodel_oot_loss, 4),
        })
        print(
            f"  {name:<36s} | {n_tx:>6,} txns ({n_tx/len(y_oot):5.1%}) | "
            f"{n_frd:>4,} frauds ({n_frd/y_oot.sum():5.1%}) | "
            f"${usd_frd:>10,.0f} ({usd_frd/nomodel_oot_loss:5.1%} of fraud $)"
        )

    # Illustrative 3-tier P&L assuming 100% intervention on Tier 3 ($15/case) & 80% deterrence on Tier 2 ($1/OTP)
    t3_cost = tier_rows[2]["txns"] * 15.0
    t2_cost = tier_rows[1]["txns"] * 1.0 + tier_rows[1]["fraud_usd"] * 0.20
    t1_cost = tier_rows[0]["fraud_usd"]
    total_3tier_cost = t3_cost + t2_cost + t1_cost
    savings_3tier_pct = (nomodel_oot_loss - total_3tier_cost) / nomodel_oot_loss
    print(f"  -> 3-Tier Combined Cost (at $15 Manual, $1 OTP w/ 80% deterrence): ${total_3tier_cost:,.2f} "
          f"({savings_3tier_pct:.1%} total reduction vs No-Model; {tier_rows[0]['txn_share']:.1%} frictionless approvals!)")

    # =========================================================================
    # CHART 4: Dollar-Cost Threshold Curve & Review-Cost Sensitivity
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: Base-Case ($15) Cost Curve on OOT M6–M7
    c15 = cost_sensitivity["c_15"]
    t_star_15 = c15["val_optimal_flat_threshold"]
    ax1.set_facecolor(LIGHT_BG)
    ax1.plot(thresholds, np.array(oot_curves[15.0]) / 1000.0, color=NAVY, linewidth=2.5, label="v2 LightGBM Flat Threshold Cost (OOT)")
    ax1.axhline(nomodel_oot_loss / 1000.0, color=SLATE, linestyle="--", linewidth=1.4, label=f"No-Model Loss (${nomodel_oot_loss/1000:.1f}k)")
    ax1.axhline(c15["oot_v2_lgb_expected_loss_theory"]["total_cost_usd"] / 1000.0, color=TEAL, linestyle="-.", linewidth=2.2,
                label=f"Expected-Loss Rule p×Amt≥\\$15 (\\${c15['oot_v2_lgb_expected_loss_theory']['total_cost_usd']/1000:.1f}k, -{c15['oot_v2_lgb_expected_loss_theory']['net_savings_vs_nomodel_pct']*100:.1f}%)")

    # Mark Val-locked optimal flat threshold and default 0.50
    ax1.scatter([t_star_15], [c15["oot_v2_lgb_flat_tstar"]["total_cost_usd"] / 1000.0],
                color=AMBER, s=90, zorder=5, edgecolor="white", linewidth=1.2,
                label=f"Val-Locked Flat t*={t_star_15:.2f} (${c15['oot_v2_lgb_flat_tstar']['total_cost_usd']/1000:.1f}k)")
    ax1.scatter([0.50], [c15["oot_v2_lgb_default_050"]["total_cost_usd"] / 1000.0],
                color=CRIMSON, s=80, marker="X", zorder=5,
                label=f"Default 0.50 Cutoff (${c15['oot_v2_lgb_default_050']['total_cost_usd']/1000:.1f}k)")

    ax1.set_xlabel("Probability Decision Threshold (t)", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_ylabel("Total OOT Economic Cost ($ Thousands)", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_xlim(0.0, 0.85)
    ax1.set_ylim(200, 620)
    ax1.grid(True)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")
    ax1.set_title("A. Total Bank Cost vs. Threshold (OOT M6–M7, $15/Alert)", fontsize=11.3, fontweight="bold", color=NAVY, pad=12)

    # Panel B: Sensitivity Across $5 / $15 / $30 Investigation Costs
    ax2.set_facecolor(LIGHT_BG)
    scenarios = ["c_5", "c_15", "c_30"]
    scen_labels = ["$5 / Alert\n(Low / Digital)", "$15 / Alert\n(Base Case)", "$30 / Alert\n(Senior Analyst)"]
    x = np.arange(len(scenarios))
    w = 0.20

    nomodel_vals = [cost_sensitivity[s]["oot_no_model"]["total_cost_usd"] / 1000.0 for s in scenarios]
    v1_vals = [cost_sensitivity[s]["oot_v1_oversampled_lr_050"]["total_cost_usd"] / 1000.0 for s in scenarios]
    flat_vals = [cost_sensitivity[s]["oot_v2_lgb_flat_tstar"]["total_cost_usd"] / 1000.0 for s in scenarios]
    el_vals = [cost_sensitivity[s]["oot_v2_lgb_expected_loss_theory"]["total_cost_usd"] / 1000.0 for s in scenarios]

    b1 = ax2.bar(x - 1.5 * w, nomodel_vals, width=w, color=SLATE, alpha=0.75, label="No Model")
    b2 = ax2.bar(x - 0.5 * w, v1_vals, width=w, color=CRIMSON, alpha=0.82, label="v1 Classroom LogReg (0.50)")
    b3 = ax2.bar(x + 0.5 * w, flat_vals, width=w, color=AMBER, alpha=0.88, label="v2 LightGBM (Flat t*)")
    b4 = ax2.bar(x + 1.5 * w, el_vals, width=w, color=TEAL, alpha=0.92, label="v2 LightGBM (Expected Loss)")

    for bars in (b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 10, f"${h:.0f}k", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=NAVY)

    ax2.set_xticks(x)
    ax2.set_xticklabels(scen_labels, fontsize=9.2, fontweight="bold")
    ax2.set_ylabel("Total OOT Cost ($ Thousands — Lower Is Better)", fontsize=9.8, fontweight="bold", color=NAVY)
    ax2.set_ylim(0, max(v1_vals) * 1.16)
    ax2.grid(axis="y")
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white")
    ax2.set_title("B. Cost Sensitivity Across Review-Cost Assumptions (OOT)", fontsize=11.3, fontweight="bold", color=NAVY, pad=12)

    plt.tight_layout(pad=2.0)
    chart4 = OUT_DIR / "04_cost_threshold_optimization.png"
    plt.savefig(chart4, dpi=300, bbox_inches="tight")
    plt.close()

    # =========================================================================
    # CHART 5: Calibration Curve (v1 vs v2) & 3-Tier Operational Policy
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: Reliability / Calibration Curve
    ax1.set_facecolor(LIGHT_BG)
    prob_true_lgb, prob_pred_lgb = calibration_curve(y_oot, p_oot, n_bins=10, strategy="uniform")
    prob_true_v1, prob_pred_v1 = calibration_curve(y_oot, p_v1_oot, n_bins=10, strategy="uniform")
    ax1.plot([0, 1], [0, 1], color=SLATE, linestyle="--", linewidth=1.4, label="Perfect Calibration (45°)")
    ax1.plot(prob_pred_lgb, prob_true_lgb, color=TEAL, marker="o", linewidth=2.5, markersize=6.5,
             label="v2 LightGBM Natural (Brier = 0.0224)")
    ax1.plot(prob_pred_v1, prob_true_v1, color=CRIMSON, marker="s", linewidth=2.2, markersize=6,
             label="v1 Oversampled LogReg (Brier = 0.1663)")
    ax1.set_xlabel("Mean Predicted Fraud Probability", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_ylabel("Observed Actual Fraud Rate (OOT M6–M7)", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_xlim(0, 1.0)
    ax1.set_ylim(0, 1.0)
    ax1.grid(True)
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")
    ax1.set_title("A. Probability Calibration: Why v1 Oversampling Breaks $ Math", fontsize=11.0, fontweight="bold", color=NAVY, pad=12)

    # Panel B: 3-Tier Action Policy Breakdown
    ax2.set_facecolor(LIGHT_BG)
    t_names = ["Tier 1:\nAuto-Approve", "Tier 2:\nStep-Up OTP", "Tier 3:\nManual Hold"]
    tx_shares = [r["txn_share"] * 100 for r in tier_rows]
    usd_shares = [r["fraud_usd_share"] * 100 for r in tier_rows]
    xt = np.arange(len(t_names))
    wt = 0.34
    bars_tx = ax2.bar(xt - wt / 2, tx_shares, width=wt, color=BLUE, alpha=0.85, label="% of All Transactions")
    bars_usd = ax2.bar(xt + wt / 2, usd_shares, width=wt, color=AMBER, alpha=0.90, label="% of Total Fraud $ Exposure")

    for b in bars_tx:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", fontsize=8.8, fontweight="bold", color=BLUE)
    for b in bars_usd:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", fontsize=8.8, fontweight="bold", color=AMBER)

    ax2.set_xticks(xt)
    ax2.set_xticklabels(t_names, fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Share of OOT Portfolio (%)", fontsize=10, fontweight="bold", color=NAVY)
    ax2.set_ylim(0, 112)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2.grid(axis="y")
    ax2.legend(loc="upper right", fontsize=8.8, frameon=True, facecolor="white")
    ax2.set_title("B. 3-Tier Banking Action Policy (OOT M6–M7 Traffic vs. Fraud $)", fontsize=11.0, fontweight="bold", color=NAVY, pad=12)

    plt.tight_layout(pad=2.0)
    chart5 = OUT_DIR / "05_calibration_and_3tier_policy.png"
    plt.savefig(chart5, dpi=300, bbox_inches="tight")
    plt.close()

    # Save Stage 5 JSON summary
    summary = {
        "oot_no_model_fraud_loss_usd": round(nomodel_oot_loss, 2),
        "capacity_constrained_policies": cap_results,
        "dollar_cost_sensitivity": cost_sensitivity,
        "three_tier_policy_oot": {
            "rules": {
                "tier_3_manual_hold": "Expected Loss (p * TransactionAmt) >= $15.00",
                "tier_2_stepup_otp": f"Not Tier 3 AND p >= {t_stepup:.5f} (Val M5 2% FPR cutoff)",
                "tier_1_auto_approve": "All remaining transactions",
            },
            "tiers": tier_rows,
            "illustrative_3tier_total_cost_usd": round(total_3tier_cost, 2),
            "illustrative_3tier_savings_pct": round(savings_3tier_pct, 4),
        },
        "charts": [chart4.name, chart5.name],
    }
    out_file = OUT_DIR / "05_cost_policy_summary.json"
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved charts -> {chart4.name}, {chart5.name}")
    print(f"Saved Stage 5 summary -> {out_file}")


if __name__ == "__main__":
    main()
