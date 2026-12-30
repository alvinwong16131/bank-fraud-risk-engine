"""
Stage 6: SHAP Explainability & HKMA-Aligned Model Risk Drift Audit (PSI)
========================================================================
1. Computes exact TreeSHAP explanations on Out-of-Time Test (Months 6-7) for
   our champion LightGBM v2 model:
     - Global Top-15 risk drivers (color-coded: Causal SQL vs. Raw features)
     - 2 Individual Flagged Case Studies (1 Caught High-Dollar Fraud TP +
       1 False-Alarm Edge Case FP) for bank analyst / IT-audit trails
2. Computes Population Stability Index (PSI) between Train (M1-M4) and OOT
   Test (M6-M7) for both predicted risk scores and top features — visually
   demonstrating why bounded rolling windows (1h/24h/7d) remain stable while
   unbounded expanding counts (`ent_prior_txn_cnt`) trigger PSI > 0.25 drift!
"""

from pathlib import Path
import json
import sqlite3
import warnings
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "data" / "fraud_risk.db"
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
    "text.parse_math": False,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
})


def prepare_X(df: pd.DataFrame, features: list, cat_cols: list, cat_maps: dict) -> pd.DataFrame:
    X = df[features].copy()
    cat_set = set(cat_cols)
    for c in features:
        if c in cat_set:
            cats = cat_maps[c]
            keep = set(cats) - {"MISSING", "OTHER"}
            s = X[c].fillna("MISSING").astype(str)
            s = s.where(s.isin(keep), "OTHER")
            X[c] = pd.Categorical(s, categories=cats)
        else:
            X[c] = pd.to_numeric(X[c], errors="coerce").astype("float32")
    return X


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index using Train-defined quantile bin edges."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) == 0 or len(act) == 0:
        return 0.0

    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if len(edges) < 3:
        # Low-cardinality / discrete feature fallback
        vals = np.unique(np.concatenate([exp, act]))[:20]
        exp_pct = np.array([(exp == v).mean() for v in vals])
        act_pct = np.array([(act == v).mean() for v in vals])
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf
        exp_pct = np.histogram(exp, bins=edges)[0] / len(exp)
        act_pct = np.histogram(act, bins=edges)[0] / len(act)

    eps = 1e-6
    exp_pct = np.clip(exp_pct, eps, 1.0)
    act_pct = np.clip(act_pct, eps, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def psi_band(val: float) -> str:
    if val < 0.10:
        return "Stable (<0.10)"
    elif val < 0.25:
        return "Moderate Drift (0.10-0.25)"
    return "Severe Drift (>0.25)"


def main() -> None:
    print("=" * 76)
    print("STAGE 6: SHAP EXPLAINABILITY & HKMA-ALIGNED PSI DRIFT GOVERNANCE")
    print("=" * 76)

    bundle = joblib.load(DATA_DIR / "stage4_artifacts.joblib")
    model = bundle["lgb_v2"]
    features = bundle["all_features"]
    sql_features = set(bundle["sql_features"])
    cat_cols = bundle["cat_cols"]
    cat_maps = bundle["cat_maps"]
    val_preds = bundle["val_preds"]
    oot_preds = bundle["oot_preds"]

    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM model_features ORDER BY TransactionDT, TransactionID;", conn)
    conn.close()

    df_tr = df[df["month_bin"] <= 4].reset_index(drop=True)
    df_va = df[df["month_bin"] == 5].reset_index(drop=True)
    df_oot = df[df["month_bin"] >= 6].reset_index(drop=True)

    X_tr = prepare_X(df_tr, features, cat_cols, cat_maps)
    X_oot = prepare_X(df_oot, features, cat_cols, cat_maps)

    # =========================================================================
    # PART A: TREE-SHAP GLOBAL & LOCAL CASE EXPLANATIONS (OOT TEST M6-M7)
    # =========================================================================
    print("\n[1] Computing TreeSHAP on 5,000 OOT Test Transactions (Months 6-7)...")
    rng = np.random.RandomState(42)
    sample_idx = rng.choice(len(X_oot), size=5000, replace=False)
    X_shap_sample = X_oot.iloc[sample_idx]

    explainer = shap.TreeExplainer(model)
    shap_raw = explainer.shap_values(X_shap_sample)
    shap_vals = shap_raw[1] if isinstance(shap_raw, list) else shap_raw

    mean_abs_shap = pd.Series(np.abs(shap_vals).mean(axis=0), index=features).sort_values(ascending=False)
    top15 = mean_abs_shap.head(15)

    print("    Top 15 Global SHAP Drivers (Mean |SHAP| in Log-Odds on OOT M6-M7):")
    for feat, val in top15.items():
        tag = "[SQL]" if feat in sql_features else "[Raw]"
        print(f"      {tag} {feat:<26s}: {val:.4f}")

    # Pick 2 compelling real OOT Tier-3 cases for local analyst explanations:
    #   Case 1 (TP): Real caught fraud, $250-$1200, high risk probability (>=0.75)
    #   Case 2 (FP): Real false alarm, $200-$1000, Tier-3 flagged (p*Amt >= $15, p >= 0.45)
    p_oot = oot_preds["p_lgb_v2"].values
    y_oot = oot_preds["isFraud"].values
    amt_oot = oot_preds["TransactionAmt"].values

    tp_cands = np.where((y_oot == 1) & (p_oot >= 0.78) & (amt_oot >= 250) & (amt_oot <= 1200) & (df_oot["ent_txn_cnt_24h"].values >= 1))[0]
    if len(tp_cands) == 0:
        tp_cands = np.where((y_oot == 1) & (p_oot >= 0.75) & (amt_oot >= 200))[0]
    tp_idx = int(tp_cands[0])

    fp_cands = np.where((y_oot == 0) & (p_oot >= 0.45) & (p_oot <= 0.80) & (amt_oot >= 200) & (amt_oot <= 1000) & (df_oot["ent_txn_cnt_24h"].values >= 1))[0]
    if len(fp_cands) == 0:
        fp_cands = np.where((y_oot == 0) & (p_oot >= 0.40) & (amt_oot >= 150))[0]
    fp_idx = int(fp_cands[0])

    case_shaps_raw = explainer.shap_values(X_oot.iloc[[tp_idx, fp_idx]])
    case_shaps = case_shaps_raw[1] if isinstance(case_shaps_raw, list) else case_shaps_raw

    def summarize_case(row_idx: int, sv: np.ndarray, label: str) -> dict:
        row_raw = df_oot.iloc[row_idx]
        s = pd.Series(sv, index=features)
        top_pos = s.sort_values(ascending=False).head(5)
        top_neg = s.sort_values(ascending=True).head(3)
        top_abs = s.reindex(s.abs().sort_values(ascending=False).head(8).index)
        drivers = []
        for f, v in top_abs.items():
            raw_v = row_raw[f]
            val_str = "NULL" if pd.isna(raw_v) else (f"{raw_v:.2f}" if isinstance(raw_v, (float, np.floating)) else str(raw_v))
            drivers.append({"feature": f, "value": val_str, "shap": round(float(v), 4), "is_sql": f in sql_features})
        return {
            "label": label,
            "transaction_id": int(row_raw["TransactionID"]),
            "actual_fraud": int(y_oot[row_idx]),
            "amount_usd": round(float(amt_oot[row_idx]), 2),
            "product_cd": str(row_raw["ProductCD"]),
            "predicted_prob": round(float(p_oot[row_idx]), 4),
            "expected_loss_usd": round(float(p_oot[row_idx] * amt_oot[row_idx]), 2),
            "top_drivers": drivers,
            "top_positive_features": {k: round(float(v), 4) for k, v in top_pos.items()},
            "top_negative_features": {k: round(float(v), 4) for k, v in top_neg.items()},
        }

    tp_case = summarize_case(tp_idx, case_shaps[0], "Caught High-Value Fraud (True Positive)")
    fp_case = summarize_case(fp_idx, case_shaps[1], "False Alarm Edge Case (False Positive)")

    print(f"\n[2] Local SHAP Audit Case Studies (Real OOT Tier-3 Flagged Transactions):")
    for c in (tp_case, fp_case):
        print(f"    {c['label']}: Txn #{c['transaction_id']} | ${c['amount_usd']:.2f} | Product {c['product_cd']} | "
              f"P(fraud)={c['predicted_prob']:.1%} | Expected Loss=${c['expected_loss_usd']:.2f}")
        for d in c["top_drivers"][:5]:
            sign = "+" if d["shap"] >= 0 else ""
            print(f"       {d['feature']}={d['value']} -> {sign}{d['shap']:.3f} log-odds")

    # =========================================================================
    # CHART 6: Global SHAP + 2 Local Case Waterfall Panels
    # =========================================================================
    fig = plt.figure(figsize=(15.0, 6.8), dpi=300)
    fig.patch.set_facecolor("white")
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.12, 1.0], height_ratios=[1, 1], wspace=0.38, hspace=0.45)

    # Left: Global Top 15 SHAP
    ax_g = fig.add_subplot(gs[:, 0])
    ax_g.set_facecolor(LIGHT_BG)
    top15_plot = top15.iloc[::-1]
    colors_g = [TEAL if f in sql_features else BLUE for f in top15_plot.index]
    bars_g = ax_g.barh(top15_plot.index, top15_plot.values, color=colors_g, height=0.68, alpha=0.92)
    for bar, val in zip(bars_g, top15_plot.values):
        ax_g.text(val + 0.008, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.3, fontweight="bold", color=NAVY)
    ax_g.set_xlim(0, top15_plot.max() * 1.18)
    ax_g.set_xlabel("Mean |SHAP Value| (Impact on Fraud Log-Odds, OOT M6–M7)", fontsize=9.5, fontweight="bold", color=NAVY)
    ax_g.grid(axis="x")
    # Custom legend for Raw vs Causal SQL
    from matplotlib.patches import Patch
    ax_g.legend(
        handles=[
            Patch(facecolor=BLUE, label="Raw Payment / Vesta Feature"),
            Patch(facecolor=TEAL, label="Causal SQL Engineered Feature"),
        ],
        loc="lower right", fontsize=8.5, frameon=True, facecolor="white",
    )
    ax_g.set_title("A. Global Top 15 Fraud Risk Drivers (OOT M6–M7)", fontsize=11.3, fontweight="bold", color=NAVY, pad=10)

    # Right Top & Bottom: Local Case Studies
    for row_pos, case, panel_letter in [(0, tp_case, "B"), (1, fp_case, "C")]:
        ax_c = fig.add_subplot(gs[row_pos, 1])
        ax_c.set_facecolor(LIGHT_BG)
        dr = case["top_drivers"][:7][::-1]
        y_labels = [f"{d['feature']}={d['value'][:12]}" for d in dr]
        vals = [d["shap"] for d in dr]
        bar_cols = [CRIMSON if v > 0 else TEAL for v in vals]
        ax_c.barh(y_labels, vals, color=bar_cols, height=0.64, alpha=0.9)
        ax_c.axvline(0, color=NAVY, linewidth=1.0)
        xlim_pad = max(abs(min(vals)), abs(max(vals))) * 1.28
        ax_c.set_xlim(-xlim_pad, xlim_pad)
        for idx_b, v in enumerate(vals):
            offset = xlim_pad * 0.03 if v >= 0 else -xlim_pad * 0.03
            ha = "left" if v >= 0 else "right"
            ax_c.text(v + offset, idx_b, f"{v:+.2f}", va="center", ha=ha, fontsize=7.8, fontweight="bold", color=NAVY)
        ax_c.tick_params(axis="y", labelsize=8.2)
        ax_c.grid(axis="x")
        ax_c.set_xlabel("SHAP Contribution (+ Increases Fraud Risk / − Lowers Risk)", fontsize=8.5, color=SLATE)
        title_str = (
            f"{panel_letter}. {case['label']}\n"
            f"Txn #{case['transaction_id']} | ${case['amount_usd']:.2f} ({case['product_cd']}) | "
            f"P(fraud)={case['predicted_prob']:.1%} | Exp.Loss=${case['expected_loss_usd']:.2f}"
        )
        ax_c.set_title(title_str, fontsize=9.6, fontweight="bold", color=NAVY, pad=8)

    chart6 = OUT_DIR / "06_shap_explainability.png"
    plt.savefig(chart6, dpi=300, bbox_inches="tight")
    plt.close()

    # =========================================================================
    # PART B: POPULATION STABILITY INDEX (PSI) DRIFT AUDIT (HKMA MRM STANDARD)
    # =========================================================================
    print("\n[3] Computing Population Stability Index (PSI: Train M1-M4 vs. Val M5 & OOT M6-M7)...")
    p_tr = model.predict_proba(X_tr)[:, 1]
    p_va = val_preds["p_lgb_v2"].values

    score_psi_val = compute_psi(p_tr, p_va, bins=10)
    score_psi_oot = compute_psi(p_tr, p_oot, bins=10)
    print(f"    Model Score PSI (Train M1-4 vs Val M5)   : {score_psi_val:.4f} -> {psi_band(score_psi_val)}")
    print(f"    Model Score PSI (Train M1-4 vs OOT M6-7) : {score_psi_oot:.4f} -> {psi_band(score_psi_oot)}")

    # Compare Feature PSI: Stationary bounded SQL & core payment features vs Unbounded expanding features!
    drift_check_features = [
        ("Model Risk Score (p_lgb)", p_tr, p_oot, "Model Output"),
        ("TransactionAmt", df_tr["TransactionAmt"].values, df_oot["TransactionAmt"].values, "Raw Payment"),
        ("card1", df_tr["card1"].values, df_oot["card1"].values, "Raw Payment"),
        ("C13 (Vesta Counter)", df_tr["C13"].values, df_oot["C13"].values, "Raw Vesta"),
        ("D1 (Card Age Delta)", df_tr["D1"].values, df_oot["D1"].values, "Raw Vesta"),
        ("D15 (Time Delta)", df_tr["D15"].values, df_oot["D15"].values, "Raw Vesta"),
        ("ent_txn_cnt_1h (Bounded 1h)", df_tr["ent_txn_cnt_1h"].values, df_oot["ent_txn_cnt_1h"].values, "Bounded SQL"),
        ("ent_txn_cnt_24h (Bounded 24h)", df_tr["ent_txn_cnt_24h"].values, df_oot["ent_txn_cnt_24h"].values, "Bounded SQL"),
        ("ent_txn_cnt_7d (Bounded 7d)", df_tr["ent_txn_cnt_7d"].values, df_oot["ent_txn_cnt_7d"].values, "Bounded SQL"),
        ("ent_amt_to_hist_ratio", df_tr["ent_amt_to_hist_ratio"].values, df_oot["ent_amt_to_hist_ratio"].values, "SQL Ratio"),
        ("ent_prior_txn_cnt (Unbounded!)", df_tr["ent_prior_txn_cnt"].values, df_oot["ent_prior_txn_cnt"].values, "Unbounded SQL"),
    ]

    psi_rows = []
    print("\n    Feature / Score PSI Audit (Train M1-M4 vs. OOT M6-M7):")
    for lbl, arr_tr, arr_oot, grp in drift_check_features:
        val = compute_psi(arr_tr, arr_oot, bins=10)
        band = psi_band(val)
        psi_rows.append({"feature": lbl, "group": grp, "psi": round(val, 4), "status": band})
        print(f"      {lbl:<34s} | PSI = {val:6.4f} | {band}")

    psi_df = pd.DataFrame(psi_rows).sort_values("psi", ascending=True)

    # =========================================================================
    # CHART 7: PSI Drift Governance & Monthly Score Distribution Stability
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.4), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: Feature & Score PSI Horizontal Bar Chart
    ax1.set_facecolor(LIGHT_BG)
    bar_cols_psi = [CRIMSON if v >= 0.25 else (AMBER if v >= 0.10 else TEAL) for v in psi_df["psi"]]
    bars_p = ax1.barh(psi_df["feature"], psi_df["psi"], color=bar_cols_psi, height=0.65, alpha=0.92)
    ax1.axvline(0.10, color=AMBER, linestyle="--", linewidth=1.3, label="Moderate Drift (0.10)")
    ax1.axvline(0.25, color=CRIMSON, linestyle="--", linewidth=1.4, label="Severe Drift / Retrain (0.25)")
    for bar, val in zip(bars_p, psi_df["psi"]):
        ax1.text(val + 0.008, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.4, fontweight="bold", color=NAVY)
    ax1.set_xlim(0, max(0.32, psi_df["psi"].max() * 1.18))
    ax1.set_xlabel("Population Stability Index (PSI: Train M1–M4 vs. OOT M6–M7)", fontsize=9.5, fontweight="bold", color=NAVY)
    ax1.grid(axis="x")
    ax1.legend(loc="lower right", fontsize=8.3, frameon=True, facecolor="white")
    ax1.set_title("A. HKMA-Style Drift Audit: Bounded Windows Stable vs. Unbounded Drift", fontsize=10.5, fontweight="bold", color=NAVY, pad=12)

    # Panel B: Predicted Risk Score Decile Stability (Train vs Val vs OOT)
    ax2.set_facecolor(LIGHT_BG)
    # Use Train score deciles and compare population share in Val and OOT
    edges = np.quantile(p_tr, np.linspace(0, 1, 11))
    edges[0], edges[-1] = -np.inf, np.inf
    tr_shares = np.histogram(p_tr, bins=edges)[0] / len(p_tr) * 100
    va_shares = np.histogram(p_va, bins=edges)[0] / len(p_va) * 100
    oot_shares = np.histogram(p_oot, bins=edges)[0] / len(p_oot) * 100

    x = np.arange(1, 11)
    w = 0.27
    ax2.bar(x - w, tr_shares, width=w, color=SLATE, alpha=0.72, label="Train M1–M4 (Reference 10%)")
    ax2.bar(x, va_shares, width=w, color=BLUE, alpha=0.85, label=f"Val M5 (Score PSI = {score_psi_val:.4f})")
    ax2.bar(x + w, oot_shares, width=w, color=TEAL, alpha=0.90, label=f"OOT M6–M7 (Score PSI = {score_psi_oot:.4f})")
    ax2.axhline(10.0, color=NAVY, linestyle=":", linewidth=1.1)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"D{i}" for i in x], fontsize=9, fontweight="bold")
    ax2.set_xlabel("Train-Defined Predicted Risk Score Decile (D1 = Safest, D10 = Riskiest)", fontsize=9.2, fontweight="bold", color=NAVY)
    ax2.set_ylabel("Share of Transactions (%)", fontsize=9.8, fontweight="bold", color=NAVY)
    ax2.set_ylim(0, 15.5)
    ax2.grid(axis="y")
    ax2.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="white")
    ax2.set_title("B. Predicted Score Stability Across Time (All Deciles Near 10%)", fontsize=10.8, fontweight="bold", color=NAVY, pad=12)

    plt.tight_layout(pad=2.0)
    chart7 = OUT_DIR / "07_psi_drift_governance.png"
    plt.savefig(chart7, dpi=300, bbox_inches="tight")
    plt.close()

    # Save Stage 6 Summary JSON
    summary = {
        "shap_sample_size_oot": 5000,
        "global_top15_shap": [
            {"feature": f, "mean_abs_shap": round(float(v), 5), "is_sql": f in sql_features}
            for f, v in top15.items()
        ],
        "local_case_studies": {
            "caught_fraud_tp": tp_case,
            "false_alarm_fp": fp_case,
        },
        "psi_drift_audit": {
            "score_psi_train_vs_val": round(score_psi_val, 5),
            "score_psi_train_vs_oot": round(score_psi_oot, 5),
            "score_psi_status": psi_band(score_psi_oot),
            "feature_psi_train_vs_oot": psi_rows,
        },
        "charts": [chart6.name, chart7.name],
    }
    out_file = OUT_DIR / "06_explainability_drift_summary.json"
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved charts -> {chart6.name}, {chart7.name}")
    print(f"Saved Stage 6 summary -> {out_file}")


if __name__ == "__main__":
    main()
