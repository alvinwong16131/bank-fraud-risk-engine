"""
Stage 4: v1 Classroom Failure Diagnosis & v2 Production Model Benchmark
=======================================================================
1. Loads the SQLite feature table (`model_features`) and enforces the locked
   chronological Out-of-Time split:
     - Train      : Months 1-4 (414,542 rows)
     - Validation : Month 5    ( 83,571 rows) -> tuning, early stopping, selection
     - OOT Test   : Months 6-7 ( 92,427 rows) -> untouched future holdout
2. Part A (Before / v1 Failure Diagnosis):
   Reproduces the classroom playbook (random 80/20 split, 1:1 random oversampling,
   default 0.50 threshold) to quantify TWO real-world failure modes:
     (i)  Random-split optimism bias (overstating true future OOT performance)
     (ii) Alert fatigue & broken probability calibration (high FPR & poor Brier)
3. Part B (SQL-Feature Ablation):
   Quantifies the exact Validation PR-AUC lift added by our Stage 2 causal SQL
   behavioral features vs. raw columns alone.
4. Part C (After / v2 Production Benchmark):
   Benchmarks Logistic Regression (interpretable baseline), LightGBM (primary
   production workhorse), and XGBoost (challenger) on PR-AUC, ROC-AUC, Recall &
   Dollar Capture @ 1% / 2% FPR, and Brier Score.
"""

from pathlib import Path
import json
import sqlite3
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils import resample

import lightgbm as lgb
import xgboost as xgb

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

META_COLS = [
    "TransactionID", "isFraud", "TransactionDT", "month_bin",
    "card_entity", "card1_prev_addr1",
]

SQL_DERIVED_COLS = [
    "txn_hour", "txn_dow", "is_night_hour",
    "amt_cents", "is_round_dollar",
    "is_addr_missing", "is_p_email_missing", "is_r_email_missing",
    "email_domain_mismatch", "is_free_p_email",
    "has_identity_record", "device_os_family",
    "ent_txn_cnt_1h", "ent_txn_cnt_24h", "ent_txn_cnt_7d",
    "ent_amt_sum_24h", "ent_prior_txn_cnt", "ent_prior_amt_avg",
    "ent_secs_since_prev",
    "card1_txn_cnt_24h", "card1_prior_amt_avg", "card1_secs_since_prev",
    "ent_amt_to_hist_ratio", "ent_amt_diff_hist", "card1_amt_to_hist_ratio",
    "is_first_ent_txn", "card1_addr_changed",
]

CAT_COLS_ALL = [
    "ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain",
    "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9",
    "DeviceType", "device_os_family",
    "id_12", "id_15", "id_28", "id_29", "id_35", "id_36", "id_37", "id_38",
]


def prepare_tree_frames(df_tr: pd.DataFrame, df_va: pd.DataFrame, df_te: pd.DataFrame, feature_cols: list):
    """Fit category vocabularies strictly on Train (min_freq=50) -> zero leakage."""
    cat_cols = [c for c in CAT_COLS_ALL if c in feature_cols]
    X_tr = df_tr[feature_cols].copy()
    X_va = df_va[feature_cols].copy()
    X_te = df_te[feature_cols].copy()

    cat_maps = {}
    for c in cat_cols:
        tr_s = X_tr[c].fillna("MISSING").astype(str)
        vc = tr_s.value_counts()
        keep = set(vc[vc >= 50].index)
        cats = sorted(keep | {"MISSING", "OTHER"})
        cat_maps[c] = cats
        for frame in (X_tr, X_va, X_te):
            s = frame[c].fillna("MISSING").astype(str)
            s = s.where(s.isin(keep), "OTHER")
            frame[c] = pd.Categorical(s, categories=cats)

    num_cols = [c for c in feature_cols if c not in cat_cols]
    for frame in (X_tr, X_va, X_te):
        for c in num_cols:
            frame[c] = pd.to_numeric(frame[c], errors="coerce").astype("float32")

    return X_tr, X_va, X_te, cat_cols, num_cols, cat_maps


def threshold_for_fpr(y_true: np.ndarray, y_prob: np.ndarray, target_fpr: float) -> float:
    """Find threshold achieving <= target_fpr on Validation set (strictly no Test peeking)."""
    neg_scores = y_prob[y_true == 0]
    return float(np.quantile(neg_scores, 1.0 - target_fpr))


def eval_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, amts: np.ndarray, thresh: float) -> dict:
    y_pred = (y_prob >= thresh).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())

    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    alert_rate = (tp + fp) / len(y_true)
    total_fraud_usd = float(amts[y_true == 1].sum())
    captured_usd = float(amts[(y_pred == 1) & (y_true == 1)].sum())
    usd_capture = captured_usd / total_fraud_usd if total_fraud_usd > 0 else 0.0

    return {
        "threshold": round(thresh, 5),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "alerts": tp + fp,
        "alert_rate": round(alert_rate, 5),
        "fpr": round(fpr, 5),
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "dollar_capture": round(usd_capture, 4),
        "captured_usd": round(captured_usd, 2),
    }


def evaluate_model(
    name: str,
    y_val: np.ndarray, p_val: np.ndarray, amt_val: np.ndarray,
    y_oot: np.ndarray, p_oot: np.ndarray, amt_oot: np.ndarray,
) -> dict:
    # Calibrate 1% and 2% FPR thresholds strictly on Validation M5
    th_1pct = threshold_for_fpr(y_val, p_val, 0.01)
    th_2pct = threshold_for_fpr(y_val, p_val, 0.02)

    res = {
        "model": name,
        "val_m5": {
            "pr_auc": round(float(average_precision_score(y_val, p_val)), 4),
            "roc_auc": round(float(roc_auc_score(y_val, p_val)), 4),
            "brier": round(float(brier_score_loss(y_val, p_val)), 5),
            "at_0_50": eval_at_threshold(y_val, p_val, amt_val, 0.50),
            "at_1pct_fpr": eval_at_threshold(y_val, p_val, amt_val, th_1pct),
            "at_2pct_fpr": eval_at_threshold(y_val, p_val, amt_val, th_2pct),
        },
        "oot_m6_m7": {
            "pr_auc": round(float(average_precision_score(y_oot, p_oot)), 4),
            "roc_auc": round(float(roc_auc_score(y_oot, p_oot)), 4),
            "brier": round(float(brier_score_loss(y_oot, p_oot)), 5),
            "at_0_50": eval_at_threshold(y_oot, p_oot, amt_oot, 0.50),
            "at_1pct_fpr": eval_at_threshold(y_oot, p_oot, amt_oot, th_1pct),
            "at_2pct_fpr": eval_at_threshold(y_oot, p_oot, amt_oot, th_2pct),
        },
    }
    return res


def fit_logreg_pipeline(X_tr: pd.DataFrame, y_tr: np.ndarray, num_cols: list, cat_cols: list, class_weight=None):
    pre = ColumnTransformer([
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", StandardScaler()),
        ]), num_cols),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="MISSING")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=True)),
        ]), cat_cols),
    ])
    clf = LogisticRegression(
        max_iter=300,
        C=0.5,
        class_weight=class_weight,
        solver="lbfgs",
        random_state=42,
    )
    pipe = Pipeline([("pre", pre), ("clf", clf)])
    pipe.fit(X_tr, y_tr)
    return pipe


def main() -> None:
    t0 = time.time()
    print("=" * 76)
    print("STAGE 4: V1 CLASSROOM FAILURE DIAGNOSIS & V2 PRODUCTION MODEL BENCHMARK")
    print("=" * 76)

    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM model_features ORDER BY TransactionDT, TransactionID;", conn)
    conn.close()

    all_features = [c for c in df.columns if c not in META_COLS]
    raw_features = [c for c in all_features if c not in SQL_DERIVED_COLS]
    sql_features = [c for c in all_features if c in SQL_DERIVED_COLS]
    print(f"Loaded {len(df):,} rows | Full v2 features: {len(all_features)} "
          f"({len(raw_features)} raw + {len(sql_features)} causal SQL)")

    # Chronological OOT Split
    df_tr = df[df["month_bin"] <= 4].reset_index(drop=True)
    df_va = df[df["month_bin"] == 5].reset_index(drop=True)
    df_te = df[df["month_bin"] >= 6].reset_index(drop=True)

    y_tr = df_tr["isFraud"].values.astype(int)
    y_va = df_va["isFraud"].values.astype(int)
    y_te = df_te["isFraud"].values.astype(int)

    amt_va = df_va["TransactionAmt"].values.astype(float)
    amt_te = df_te["TransactionAmt"].values.astype(float)

    # =========================================================================
    # PART A: v1 CLASSROOM FAILURE DIAGNOSIS (BEFORE)
    # Reproduce IS3240 playbook: Random 80/20 split + 1:1 Random Oversampling
    # + Default 0.50 cutoff, then expose random-split optimism vs. OOT reality.
    # =========================================================================
    print("\n" + "-" * 76)
    print("[PART A] Reproducing Classroom v1 Failure Modes on Real Payment Data")
    print("-" * 76)

    # 1. Random 80/20 split on all 6 months (same-day / same-card leakage across train & test!)
    df_r_tr, df_r_te = train_test_split(df, test_size=0.20, stratify=df["isFraud"], random_state=42)
    X_r_tr, _, X_r_te, raw_cats, raw_nums, _ = prepare_tree_frames(df_r_tr, df_r_te, df_r_te, raw_features)
    y_r_tr = df_r_tr["isFraud"].values.astype(int)
    y_r_te = df_r_te["isFraud"].values.astype(int)
    amt_r_te = df_r_te["TransactionAmt"].values.astype(float)

    # v1-a: Random-split LightGBM (exposes how random split inflates PR-AUC vs OOT!)
    lgb_rand = lgb.LGBMClassifier(
        n_estimators=400, learning_rate=0.05, num_leaves=63,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
        random_state=42, n_jobs=-1, verbose=-1,
    )
    lgb_rand.fit(X_r_tr, y_r_tr)
    p_lgb_rand = lgb_rand.predict_proba(X_r_te)[:, 1]
    rand_lgb_pr = float(average_precision_score(y_r_te, p_lgb_rand))
    rand_lgb_roc = float(roc_auc_score(y_r_te, p_lgb_rand))

    # v1-b: Classroom Logistic Regression with 1:1 Random Oversampling + default 0.50 cutoff
    # Train on Train M1-M4 (oversampled 1:1) and evaluate at default 0.50 on OOT M6-M7
    X_tr_raw_lr = df_tr[raw_features].copy()
    X_te_raw_lr = df_te[raw_features].copy()
    for c in raw_cats:
        X_tr_raw_lr[c] = X_tr_raw_lr[c].astype(object)
        X_te_raw_lr[c] = X_te_raw_lr[c].astype(object)

    # 1:1 random oversampling on Train (matching IS3240 Cell 23!)
    maj_idx = np.where(y_tr == 0)[0]
    min_idx = np.where(y_tr == 1)[0]
    # Subsample majority slightly? No, reproduce exact 1:1 oversampling of minority to match majority
    # Use a 100k+100k balanced sample for fast exact reproduction of 1:1 prior distortion
    rng = np.random.RandomState(42)
    maj_sample = rng.choice(maj_idx, size=100_000, replace=False)
    min_oversampled = resample(min_idx, replace=True, n_samples=100_000, random_state=42)
    os_idx = np.concatenate([maj_sample, min_oversampled])
    X_os = X_tr_raw_lr.iloc[os_idx]
    y_os = y_tr[os_idx]

    v1_lr = fit_logreg_pipeline(X_os, y_os, raw_nums, raw_cats, class_weight=None)
    p_v1_lr_oot = v1_lr.predict_proba(X_te_raw_lr)[:, 1]
    v1_lr_050 = eval_at_threshold(y_te, p_v1_lr_oot, amt_te, 0.50)
    v1_lr_pr = float(average_precision_score(y_te, p_v1_lr_oot))
    v1_lr_roc = float(roc_auc_score(y_te, p_v1_lr_oot))
    v1_lr_brier = float(brier_score_loss(y_te, p_v1_lr_oot))

    print(f"    v1 Random-Split LightGBM (leaky split) : PR-AUC = {rand_lgb_pr:.4f} | ROC-AUC = {rand_lgb_roc:.4f}")
    print(f"    v1 Oversampled LogReg @ 0.50 (OOT Test): PR-AUC = {v1_lr_pr:.4f} | ROC-AUC = {v1_lr_roc:.4f} | Brier = {v1_lr_brier:.5f}")
    print(f"       -> At default 0.50 cutoff: Recall = {v1_lr_050['recall']:.1%}, Precision = {v1_lr_050['precision']:.1%}, "
          f"FPR = {v1_lr_050['fpr']:.1%} ({v1_lr_050['fp']:,} false alarms / {v1_lr_050['alerts']:,} total alerts!)")

    # =========================================================================
    # PART B: SQL-FEATURE ABLATION (RAW ONLY vs. RAW + CAUSAL SQL)
    # =========================================================================
    print("\n" + "-" * 76)
    print("[PART B] SQL-Feature Ablation (Same LightGBM on Chronological Split)")
    print("-" * 76)

    X_tr_raw, X_va_raw, X_te_raw, _, _, _ = prepare_tree_frames(df_tr, df_va, df_te, raw_features)
    X_tr_full, X_va_full, X_te_full, full_cats, full_nums, cat_maps = prepare_tree_frames(df_tr, df_va, df_te, all_features)

    lgb_params = dict(
        n_estimators=1500,
        learning_rate=0.03,
        num_leaves=63,
        min_child_samples=60,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    lgb_raw = lgb.LGBMClassifier(**lgb_params)
    lgb_raw.fit(
        X_tr_raw, y_tr,
        eval_set=[(X_va_raw, y_va)],
        callbacks=[lgb.early_stopping(60, verbose=False)],
    )
    p_lgb_raw_va = lgb_raw.predict_proba(X_va_raw)[:, 1]
    p_lgb_raw_te = lgb_raw.predict_proba(X_te_raw)[:, 1]
    res_lgb_raw = evaluate_model("LightGBM (Raw Only)", y_va, p_lgb_raw_va, amt_va, y_te, p_lgb_raw_te, amt_te)

    lgb_v2 = lgb.LGBMClassifier(**lgb_params)
    lgb_v2.fit(
        X_tr_full, y_tr,
        eval_set=[(X_va_full, y_va)],
        callbacks=[lgb.early_stopping(60, verbose=False)],
    )
    p_lgb_v2_va = lgb_v2.predict_proba(X_va_full)[:, 1]
    p_lgb_v2_te = lgb_v2.predict_proba(X_te_full)[:, 1]
    res_lgb_v2 = evaluate_model("LightGBM (v2: Raw + SQL)", y_va, p_lgb_v2_va, amt_va, y_te, p_lgb_v2_te, amt_te)

    ablation_val_delta = round(res_lgb_v2["val_m5"]["pr_auc"] - res_lgb_raw["val_m5"]["pr_auc"], 4)
    ablation_oot_delta = round(res_lgb_v2["oot_m6_m7"]["pr_auc"] - res_lgb_raw["oot_m6_m7"]["pr_auc"], 4)
    optimism_gap = round(rand_lgb_pr - res_lgb_raw["oot_m6_m7"]["pr_auc"], 4)

    print(f"    LightGBM Raw Only      | Val M5 PR-AUC = {res_lgb_raw['val_m5']['pr_auc']:.4f} | OOT M6-7 PR-AUC = {res_lgb_raw['oot_m6_m7']['pr_auc']:.4f} (best_iter={lgb_raw.best_iteration_})")
    print(f"    LightGBM Raw + SQL (v2)| Val M5 PR-AUC = {res_lgb_v2['val_m5']['pr_auc']:.4f} | OOT M6-7 PR-AUC = {res_lgb_v2['oot_m6_m7']['pr_auc']:.4f} (best_iter={lgb_v2.best_iteration_})")
    print(f"    -> Causal SQL Lift     : Val {ablation_val_delta:+.4f} PR-AUC | OOT {ablation_oot_delta:+.4f} PR-AUC")
    print(f"    -> Random-Split Mirage : Random PR-AUC ({rand_lgb_pr:.4f}) overstated true OOT PR-AUC ({res_lgb_raw['oot_m6_m7']['pr_auc']:.4f}) by +{optimism_gap:.4f}!")

    # =========================================================================
    # PART C: FULL v2 BENCHMARK (LogReg Interpretable vs. LightGBM vs. XGBoost)
    # =========================================================================
    print("\n" + "-" * 76)
    print("[PART C] v2 Production Model Benchmark (Chronological OOT Evaluation)")
    print("-" * 76)

    # Model 1: Interpretable Logistic Regression (class_weight='balanced' + calibrated reference)
    X_tr_lr = df_tr[all_features].copy()
    X_va_lr = df_va[all_features].copy()
    X_te_lr = df_te[all_features].copy()
    for c in full_cats:
        X_tr_lr[c] = X_tr_lr[c].astype(object)
        X_va_lr[c] = X_va_lr[c].astype(object)
        X_te_lr[c] = X_te_lr[c].astype(object)

    # Clip extreme numeric outliers on Train-fitted bounds for stable linear convergence
    for c in full_nums:
        lo, hi = np.nanpercentile(X_tr_lr[c], [0.5, 99.5])
        X_tr_lr[c] = np.clip(X_tr_lr[c], lo, hi)
        X_va_lr[c] = np.clip(X_va_lr[c], lo, hi)
        X_te_lr[c] = np.clip(X_te_lr[c], lo, hi)

    lr_bal = fit_logreg_pipeline(X_tr_lr, y_tr, full_nums, full_cats, class_weight="balanced")
    p_lr_bal_va = lr_bal.predict_proba(X_va_lr)[:, 1]
    p_lr_bal_te = lr_bal.predict_proba(X_te_lr)[:, 1]
    res_lr_bal = evaluate_model("Logistic Regression (Balanced)", y_va, p_lr_bal_va, amt_va, y_te, p_lr_bal_te, amt_te)

    # Unweighted Logistic Regression (for honest calibrated probabilities comparison)
    lr_cal = fit_logreg_pipeline(X_tr_lr, y_tr, full_nums, full_cats, class_weight=None)
    p_lr_cal_va = lr_cal.predict_proba(X_va_lr)[:, 1]
    p_lr_cal_te = lr_cal.predict_proba(X_te_lr)[:, 1]
    res_lr_cal = evaluate_model("Logistic Regression (Natural)", y_va, p_lr_cal_va, amt_va, y_te, p_lr_cal_te, amt_te)

    # Model 3: XGBoost (v2 Full SQL + Raw, native categoricals, early stopping on Val M5)
    xgb_v2 = xgb.XGBClassifier(
        n_estimators=1500,
        learning_rate=0.03,
        max_depth=7,
        min_child_weight=50,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=5.0,
        tree_method="hist",
        enable_categorical=True,
        eval_metric="aucpr",
        early_stopping_rounds=60,
        random_state=42,
        n_jobs=-1,
    )
    xgb_v2.fit(
        X_tr_full, y_tr,
        eval_set=[(X_va_full, y_va)],
        verbose=False,
    )
    p_xgb_v2_va = xgb_v2.predict_proba(X_va_full)[:, 1]
    p_xgb_v2_te = xgb_v2.predict_proba(X_te_full)[:, 1]
    res_xgb_v2 = evaluate_model("XGBoost (v2: Raw + SQL)", y_va, p_xgb_v2_va, amt_va, y_te, p_xgb_v2_te, amt_te)

    all_results = [res_lr_bal, res_lr_cal, res_lgb_raw, res_lgb_v2, res_xgb_v2]

    # Select Champion strictly by Validation M5 PR-AUC (zero Test peeking!)
    champion_res = max([res_lr_bal, res_lr_cal, res_lgb_v2, res_xgb_v2], key=lambda r: r["val_m5"]["pr_auc"])
    champion_name = champion_res["model"]

    print(f"\n    {'Model':<32s} | {'Val PR':>6s} | {'OOT PR':>6s} | {'OOT ROC':>7s} | {'Rec@1%FPR':>9s} | {'$Cap@1%':>7s} | {'Rec@2%FPR':>9s} | {'Brier':>7s}")
    print("    " + "-" * 105)
    for r in all_results:
        o = r["oot_m6_m7"]
        v = r["val_m5"]
        mark = " *" if r["model"] == champion_name else ""
        print(
            f"    {r['model']:<32s} | {v['pr_auc']:6.4f} | {o['pr_auc']:6.4f} | {o['roc_auc']:7.4f} | "
            f"{o['at_1pct_fpr']['recall']:8.1%}  | {o['at_1pct_fpr']['dollar_capture']:6.1%}  | "
            f"{o['at_2pct_fpr']['recall']:8.1%}  | {o['brier']:7.5f}{mark}"
        )
    print(f"\n    Champion selected strictly on Validation M5 PR-AUC -> {champion_name}")

    # =========================================================================
    # CHART 3: Publication-Grade PR Curve & ROC Curve (OOT Test M6-M7)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4), dpi=300)
    fig.patch.set_facecolor("white")

    plot_specs = [
        ("LightGBM v2 (Raw + SQL)", p_lgb_v2_te, NAVY, "-", 2.5),
        ("XGBoost v2 (Raw + SQL)", p_xgb_v2_te, TEAL, "--", 2.1),
        ("LightGBM (Raw Only)", p_lgb_raw_te, AMBER, ":", 1.9),
        ("Logistic Regression (v2)", p_lr_bal_te, SLATE, "-.", 1.7),
    ]

    # Panel A: Precision-Recall Curve
    ax1.set_facecolor(LIGHT_BG)
    base_oot = y_te.mean()
    for lbl, probs, col, ls, lw in plot_specs:
        prec, rec, _ = precision_recall_curve(y_te, probs)
        ap = average_precision_score(y_te, probs)
        ax1.plot(rec, prec, color=col, linestyle=ls, linewidth=lw, label=f"{lbl} (PR-AUC = {ap:.3f})")
    ax1.axhline(base_oot, color=CRIMSON, linestyle=":", linewidth=1.2, label=f"No-Skill Baseline ({base_oot:.2%})")
    ax1.set_xlabel("Recall (Share of Frauds Caught)", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_ylabel("Precision (Alert Accuracy)", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_xlim(0, 1.0)
    ax1.set_ylim(0, 1.02)
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white")
    ax1.set_title("A. Precision–Recall Curve (Out-of-Time Test M6–M7)", fontsize=11.5, fontweight="bold", color=NAVY, pad=12)

    # Panel B: ROC Curve (Zoomed Low-FPR Banking Operating Region 0–10% FPR!)
    ax2.set_facecolor(LIGHT_BG)
    for lbl, probs, col, ls, lw in plot_specs:
        fpr, tpr, _ = roc_curve(y_te, probs)
        auc = roc_auc_score(y_te, probs)
        ax2.plot(fpr * 100, tpr * 100, color=col, linestyle=ls, linewidth=lw, label=f"{lbl} (ROC-AUC = {auc:.3f})")
    ax2.axvline(1.0, color=CRIMSON, linestyle="--", linewidth=1.3, label="1% FPR Cap (Strict Ops)")
    ax2.axvline(2.0, color=AMBER, linestyle="--", linewidth=1.3, label="2% FPR Cap (Expanded Ops)")
    ax2.set_xlim(0, 10.0)
    ax2.set_ylim(0, 90.0)
    ax2.set_xlabel("False Positive Rate (%) — Zoomed to 0%–10% Bank Operating Zone", fontsize=9.8, fontweight="bold", color=NAVY)
    ax2.set_ylabel("Recall / True Positive Rate (%)", fontsize=10, fontweight="bold", color=NAVY)
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white")
    ax2.set_title("B. Low-FPR Operating Curve (Why 1%–2% FPR Caps Matter)", fontsize=11.5, fontweight="bold", color=NAVY, pad=12)

    plt.tight_layout(pad=2.0)
    chart3 = OUT_DIR / "03_model_benchmark_pr_roc.png"
    plt.savefig(chart3, dpi=300, bbox_inches="tight")
    plt.close()

    # =========================================================================
    # SAVE PREDICTIONS & ARTIFACTS FOR STAGE 5 (COST) & STAGE 6 (SHAP + PSI)
    # =========================================================================
    val_preds = pd.DataFrame({
        "TransactionID": df_va["TransactionID"].values,
        "TransactionDT": df_va["TransactionDT"].values,
        "TransactionAmt": amt_va,
        "ProductCD": df_va["ProductCD"].values,
        "isFraud": y_va,
        "p_lr_bal": p_lr_bal_va,
        "p_lr_cal": p_lr_cal_va,
        "p_lgb_raw": p_lgb_raw_va,
        "p_lgb_v2": p_lgb_v2_va,
        "p_xgb_v2": p_xgb_v2_va,
    })
    oot_preds = pd.DataFrame({
        "TransactionID": df_te["TransactionID"].values,
        "TransactionDT": df_te["TransactionDT"].values,
        "TransactionAmt": amt_te,
        "ProductCD": df_te["ProductCD"].values,
        "isFraud": y_te,
        "p_v1_lr_os": p_v1_lr_oot,
        "p_lr_bal": p_lr_bal_te,
        "p_lr_cal": p_lr_cal_te,
        "p_lgb_raw": p_lgb_raw_te,
        "p_lgb_v2": p_lgb_v2_te,
        "p_xgb_v2": p_xgb_v2_te,
    })

    artifact_bundle = {
        "champion_name": champion_name,
        "champion_model": lgb_v2 if champion_name == "LightGBM (v2: Raw + SQL)" else xgb_v2,
        "lgb_v2": lgb_v2,
        "xgb_v2": xgb_v2,
        "all_features": all_features,
        "raw_features": raw_features,
        "sql_features": sql_features,
        "cat_cols": full_cats,
        "num_cols": full_nums,
        "cat_maps": cat_maps,
        "val_preds": val_preds,
        "oot_preds": oot_preds,
    }
    joblib.dump(artifact_bundle, DATA_DIR / "stage4_artifacts.joblib", compress=3)

    summary = {
        "v1_failure_diagnosis": {
            "random_split_lgb_pr_auc": round(rand_lgb_pr, 4),
            "random_split_lgb_roc_auc": round(rand_lgb_roc, 4),
            "oot_raw_lgb_pr_auc": res_lgb_raw["oot_m6_m7"]["pr_auc"],
            "random_split_optimism_gap_pr_auc": optimism_gap,
            "v1_oversampled_lr_oot_pr_auc": round(v1_lr_pr, 4),
            "v1_oversampled_lr_oot_roc_auc": round(v1_lr_roc, 4),
            "v1_oversampled_lr_oot_brier": round(v1_lr_brier, 5),
            "v1_oversampled_lr_at_0_50_oot": v1_lr_050,
        },
        "sql_ablation": {
            "raw_feature_count": len(raw_features),
            "sql_feature_count": len(sql_features),
            "total_v2_feature_count": len(all_features),
            "val_pr_auc_raw": res_lgb_raw["val_m5"]["pr_auc"],
            "val_pr_auc_v2": res_lgb_v2["val_m5"]["pr_auc"],
            "val_pr_auc_lift": ablation_val_delta,
            "oot_pr_auc_raw": res_lgb_raw["oot_m6_m7"]["pr_auc"],
            "oot_pr_auc_v2": res_lgb_v2["oot_m6_m7"]["pr_auc"],
            "oot_pr_auc_lift": ablation_oot_delta,
        },
        "champion_selected_on_val": champion_name,
        "benchmark_models": all_results,
        "chart": chart3.name,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    out_file = OUT_DIR / "04_model_benchmark_summary.json"
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved benchmark chart -> {chart3.name}")
    print(f"Saved summary -> {out_file} (Elapsed: {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
