# Bank Transaction Fraud & Risk Scoring Engine (v2 Production-Oriented Rebuild)

**An end-to-end SQL + Python fraud risk scoring, expected-loss decisioning, and HKMA-aligned model risk governance pipeline on 590,540 real-world payment transactions.**

---

## 1. Executive Motivation: Why an "A" Classroom Model Fails in Production

In university, a group credit-card fraud project I contributed to earned an **A** for academic framing and honest limitation reporting. However, during the live presentation, the professor gave blunt, invaluable feedback: **the model itself would fail in real-world bank deployment** — its default `0.50` cutoff produced **10.0% precision** (9 false alarms for every 1 real fraud) on a synthetic 20k Kaggle file with no timestamps, 1:1 random oversampling, and test-set threshold leakage.

This repository is my **independent, production-oriented rebuild (v2)** designed from scratch to fix every deployment flaw on **590,540 real e-commerce card payments** (**US\$79.74M** volume; **US\$3.08M** fraud losses; **3.50%** fraud rate across **182 days**) from **Vesta Corporation (IEEE-CIS)**.

### Before (Classroom v1 Playbook) vs. After (Production-Oriented v2 Engine)

All "Before" vs. "After" numbers below are verified on the **exact same untouched Out-of-Time future test window (Months 6–7: 92,427 transactions, US\$487,462 fraud exposure)**:

| Dimension | Classroom v1 Playbook *(Before)* | Production-Oriented v2 Engine *(After)* | Verified Impact |
| :--- | :--- | :--- | :--- |
| **Data Provenance** | 20k synthetic CSV, no calendar dates | **590,540 real Vesta payment rows** across 2 relational tables (182 days) | Real temporal drift (`2.53% → 4.39%`) & real dollar amounts |
| **Validation Split** | Random 80/20 split *(leaks same-day/same-card bursts)* | **Strict Chronological OOT Split** (`M1–M4 Train → M5 Val → M6–M7 Test`) | Exposed **+0.2237 PR-AUC optimism bias** from random splitting |
| **Feature Pipeline** | Flat CSV in pandas | **SQLite `LEFT JOIN` + causal past-only SQL window functions** (`1 PRECEDING`) | Zero-leakage audit passed (`0` violations) + auditable risk flags |
| **Imbalance Handling** | 1:1 Random Oversampling *(distorts probabilities)* | **Natural log-loss LightGBM** *(honest probabilities)* + threshold calibration | **7.4× better probability calibration** (`Brier 0.0224 vs. 0.1663`) |
| **OOT Ranking (`PR-AUC`)** | `0.2458` *(v1 Oversampled LogReg)* | **`0.5304`** *(v2 LightGBM; `0.9126` ROC-AUC)* | **+116% relative PR-AUC lift** (`15.2×` above 3.48% baseline) |
| **Alert Fatigue & Precision** | **24,519 alerts** (`24.7% FPR`, `10.0%` Precision) | **2,774 alerts** at Val-locked 1% FPR cap (`1.37%` OOT FPR, **`56.0%` Precision**) | **89% fewer alerts** with **5.6× higher precision** (`16.1×` lift) |
| **Bank P&L (`$15`/alert Base Case)** | `$475.0k` total cost *(+2.5% savings; **−72.9% net loss** at `$30`/alert)* | **`$211.8k`** via Bayes Expected-Loss rule (`p × Amt ≥ $15`) | **56.5% total cost reduction (`$275.6k` saved)**; captures **70.9% of fraud \$** |
| **Governance & Auditability** | No explainability, no drift tracking | **TreeSHAP global + case-level trails** + **PSI drift audit (`0.0173`)** | Catches unbounded feature drift (`PSI 0.294`) before production |

---

## 2. System Architecture

```mermaid
flowchart TD
    subgraph S1["Data & Feature Engineering (Zero Leakage)"]
        direction LR
        A["1. Raw Relational CSVs<br/>train_transaction (590k)<br/>train_identity (144k)"] --> B["2. Data & Drift Audit<br/>Schema, $ Exposure<br/>(Drop 339 V-cols)"]
        B --> C["3. SQLite Feature Store<br/>LEFT JOIN + Past-Only SQL<br/>(1h / 24h / 7d Windows)"]
    end

    subgraph S2["Modeling, Decisioning & Governance"]
        direction LR
        D["4. Chronological OOT Split<br/>M1–M4 Train (70.2%)<br/>M5 Val | M6–M7 OOT Test"] --> E["5. Model Benchmark<br/>LogReg vs. XGBoost vs. LightGBM<br/>(Calibrated Log-Loss)"]
        E --> F["6. Bank Decision Engine<br/>1%/2% FPR Caps<br/>Expected-Loss & 3-Tier Policy"]
        F --> G["7. MRM & Audit<br/>Global/Local TreeSHAP<br/>Score & Feature PSI Drift"]
    end

    C --> D
```

---

## 3. Data Provenance, Concept Drift & Causal SQL Engineering

### Why Out-of-Time (OOT) Validation Is Mandatory
Auditing all **590,540** transactions revealed strong non-stationarity: monthly fraud rates shift from **2.53% (Month 1)** to **4.00%–4.04% (Months 2–4)**, **3.41% (Month 5)**, and **4.39% (Month 7)**. I therefore enforced a strict calendar split with **zero timestamp overlap**:
- **Train (Months 1–4):** `414,542` rows (`70.2%`) | `14,600` frauds (`3.52%`) | **US\$2,133,835** fraud exposure
- **Validation (Month 5):** `83,571` rows (`14.2%`) | `2,850` frauds (`3.41%`) | **US\$462,548** fraud exposure *(tuning & threshold calibration only)*
- **Out-of-Time Test (Months 6–7):** `92,427` rows (`15.7%`) | `3,213` frauds (`3.48%`) | **US\$487,462** fraud exposure *(locked until final evaluation)*

To preserve auditability under banking Model Risk Management (MRM) standards, all **339 proprietary anonymized Vesta columns (`V1`–`V339`)** were deliberately excluded in favor of interpretable payment/device attributes and **causal past-only SQL window features** ([sql/feature_engineering.sql](sql/feature_engineering.sql)) executed in SQLite using `RANGE BETWEEN <window> PRECEDING AND 1 PRECEDING` (verified by automated zero-leakage assertions).

![Temporal Concept Drift and SQL Signal Lift](outputs/01_eda_temporal_drift_and_split.png)
*Takeaway: Monthly fraud rates drift substantially across the 6-month horizon (Panel A), while causal SQL signals such as missing billing region (`3.2×` lift), identity-table match (`2.1×`), and 1-hour burst velocity (`1.8×`) strongly concentrate risk on Train M1–M4 (Panel B).*

![Product Risk Paradox and Ticket-Size Concentration](outputs/02_eda_product_and_amount_risk.png)
*Takeaway: Count-based screening misleads banks. `Product C` has the highest fraud rate (`11.2%`), yet `Product W` causes **64.3% of all stolen dollars (`$1.37M`)**. Similarly, `<$25` swipes have the highest fraud rate (`7.0%`, card-testing) but only `1.6%` of dollar losses, whereas `$250+` tickets drive **56.2% of all stolen dollars**.*

---

## 4. Model Benchmark & Honest SQL Ablation (Out-of-Time Months 6–7)

Every model was fitted strictly on **Train (M1–M4)** (with all scalers, imputers, and categorical vocabularies fit on Train only), selected on **Validation (M5)**, and evaluated once on **OOT Test (M6–M7)**:

| Model | Val M5 PR-AUC | **OOT PR-AUC** | **OOT ROC-AUC** | **Recall @ 1% FPR** | **\$ Caught @ 1% FPR** | **Recall @ 2% FPR** | **Brier Score** *(↓ better)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *v1 Oversampled LogReg (raw, 0.50)* | — | 0.2458 | 0.8266 | — *(24.7% FPR)* | — | — | 0.16634 |
| Logistic Regression (Balanced, v2) | 0.3655 | 0.3479 | 0.8430 | 31.0% | 20.2% | 39.3% | 0.15424 |
| Logistic Regression (Natural, v2) | 0.3612 | 0.3383 | 0.8298 | 29.6% | 18.7% | 37.9% | 0.02752 |
| XGBoost (v2: Raw + SQL) | 0.5605 | 0.5169 | 0.9043 | 46.1% | 38.1% | 55.0% | 0.02261 |
| **LightGBM (v2: Raw + SQL)** | **0.5895** | **0.5304** | **0.9126** | **48.4%** | **40.0%** | **55.8%** | **0.02237** |
| LightGBM (Raw Only — Ablation) | 0.6017 | 0.5361 | 0.9122 | 48.5% | 41.0% | 56.6% | 0.02221 |

![Precision-Recall and Low-FPR Operating Curves](outputs/03_model_benchmark_pr_roc.png)
*Takeaway: In the realistic 0%–10% FPR banking zone (Panel B), LightGBM delivers nearly **2× the dollar fraud capture** of Logistic Regression at a 1% FPR cap (`40.0% vs. 20.2%`) while maintaining honest calibrated probabilities (`Brier = 0.0224`).*

### Key Scientific Diagnostics
1. **Random-Split Mirage Exposed:** Evaluating the exact same raw LightGBM on a random 80/20 split yielded **PR-AUC = `0.7598`**, overstating real future OOT performance (`0.5361`) by **`+0.2237`** due to same-card/same-day burst leakage.
2. **Honest SQL Ablation & Drift Diagnosis:** Adding all 27 SQL features boosted Logistic Regression strongly (`0.2458 → 0.3479` OOT PR-AUC) and slightly lifted LightGBM OOT ROC-AUC (`0.9122 → 0.9126`), but dipped LightGBM Validation PR-AUC by `-0.0122` (`0.6017 → 0.5895`). Diagnosing this on Validation M5 revealed two causes:
   - Unbounded expanding counts (`ent_prior_txn_cnt`) grow monotonically across months (`PSI = 0.2941 > 0.25`, confirmed in Section 6). Pruning to **stationary bounded windows (`1h / 24h / 7d`)** recovered `+0.0058` Validation PR-AUC (`0.5953`) and outperformed Raw Only on Validation ROC-AUC (`0.9284 vs. 0.9270`).
   - Vesta's raw `C`/`D` columns were already pre-computed on the true private 16-digit card PAN, whereas public SQL features must use the anonymized `(card1, addr1)` proxy; in live bank production with `hashed_card_pan`, these exact bounded SQL windows replace opaque vendor counters and provide transparent auditability.

---

## 5. Operational Policies: Capacity Caps, Dollar-Cost Minimization & 3-Tier Actions

High precision and high recall simultaneously are unrealistic in live fraud detection. Instead, two operational banking decision policies were calibrated strictly on **Validation (Month 5)** and evaluated **once on OOT Test (Months 6–7)**:

### Policy 1 — Capacity-Constrained Alert Queue
- **Strict Cap (`Val FPR ≤ 1%`, locked `t = 0.2027`):** `1.37%` OOT FPR, **2,774 alerts (3.00% of traffic)**, **56.0% Precision (`16.1×` lift)**, **48.4% Recall**, stopping **US\$194,960 (40.0% of stolen dollars)**.
- **Expanded Cap (`Val FPR ≤ 2%`, locked `t = 0.1213`):** `2.51%` OOT FPR, **4,037 alerts (4.37% of traffic)**, **44.4% Precision (`12.8×` lift)**, **55.8% Recall**, stopping **US\$238,076 (48.8% of stolen dollars)**.

### Policy 2 — Dollar-Cost Minimization (`Total Cost = Missed Fraud $ + C_review × Alerts`)

Because LightGBM (Natural) produces honest calibrated probabilities (`Brier = 0.0224`), I benchmarked a **flat Val-optimal threshold (`p ≥ t*`)** against the **Bayes Expected-Loss rule (`P(fraud) × TransactionAmt ≥ C_review`)** across **\$5, \$15 (Base Case), and \$30** review-cost assumptions:

| OOT M6–M7 Strategy *(No-Model Loss = \$487.5k)* | Base-Case Alerts (`$15`) | Cost @ `$5`/alert | **Cost @ `$15` Base Case** | Cost @ `$30`/alert | **Base-Case Net Savings** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| No-Model Baseline *(absorb all fraud)* | 0 | \$487.5k | **\$487.5k** | \$487.5k | 0.0% |
| v1 Classroom LogReg *(oversamp, 0.50)* | 24,519 | \$229.8k | **\$475.0k** | **\$842.8k *(−72.9%)*** | +2.5% |
| v2 LightGBM @ Default `0.50` | 1,448 | \$371.0k | **\$385.5k** | \$407.2k | +20.9% |
| v2 LightGBM @ Val Flat `t* = 0.055` | 7,675 | \$173.1k | **\$283.6k** | \$368.6k | +41.8% (`$203.9k`) |
| **v2 LightGBM @ Expected-Loss (`p × Amt ≥ C`)** | **4,679** | **\$125.7k** | **\$211.8k** | **\$284.3k** | **+56.5% (`$275.6k` saved)** |

![Total Bank Cost vs Threshold and Cost Sensitivity](outputs/04_cost_threshold_optimization.png)
*Takeaway: Classroom v1 barely breaks even at `$15`/alert (`+2.5%`) and loses `$355k` MORE than doing nothing at `$30`/alert due to 24,519 false alarms. Weighting calibrated probabilities by transaction size (`p × Amt ≥ $15`) cuts total OOT bank cost by **56.5% (`$275.6k` saved)** while stopping **70.9% of all stolen dollars** at `3.60%` FPR.*

### Policy 3 — 3-Tier Banking Action Policy (Balancing Bank P&L & Small-Ticket Customer Trust)
Pure manual review ignores `<$25` card-testing fraud because analyst labor (`$15`) exceeds the ticket size. Routing medium-risk / small-ticket swipes to low-cost automated authentication resolves both goals:
- **Tier 1 — Auto-Approve (`93.5%` of traffic):** `86,381` transactions pass with zero customer friction.
- **Tier 2 — Automated Step-Up Auth (`1.5%` of traffic, ~\$1 SMS/3DS OTP):** `1,367` swipes catching **514 additional small-ticket frauds (`16.0%` of fraud count, `37.6%` precision)** with zero analyst labor.
- **Tier 3 — Manual Analyst Hold (`5.1%` of traffic, `p × Amt ≥ $15`):** `4,679` swipes capturing **70.9% of all fraud dollars (`$345,827`)**.
- **Combined 3-Tier Result:** Protects **61.7% of fraud cases** and **73.7% of stolen dollars** while keeping **93.5%** of cardholders frictionless (**58.4% total cost reduction** under illustrative 80% OTP deterrence).

![Calibration Curve and 3-Tier Policy Breakdown](outputs/05_calibration_and_3tier_policy.png)
*Takeaway: Panel A visually proves why natural log-loss training (`Brier = 0.0224`, hugging the 45° diagonal) is essential for dollar-weighted decisions, whereas 1:1 oversampling (`Brier = 0.1663`) severely inflates predicted probabilities. Panel B shows 70.9% of fraud dollars concentrated into just 5.1% of transactions.*

---

## 6. Explainability (SHAP) & HKMA-Aligned Model Risk Governance (PSI)

Under **HKMA Supervisory Policy Manual & AI High-Level Principles**, bank risk models must provide **decision-level audit trails**, **ongoing drift monitoring**, and **human-in-the-loop accountability**.

![SHAP Global and Local Case Audit Explanations](outputs/06_shap_explainability.png)
*Takeaway: Global TreeSHAP on 5,000 OOT transactions identifies email-domain behavior, entity counters (`C13`, `C5`, `C1`), ticket size, card type (`card6`), and SQL historical spend/count features as leading drivers. Local panels give fraud analysts transparent case trails — e.g., **Txn #3487545 (`$350.81`, Product C, `P=81.5%`, Exp. Loss `$285.95`)** caught via high counter/email risk, alongside **Txn #3488589 (`$280.00`, FP)** showing why human confirmation remains vital before permanent blocks.*

![PSI Drift Governance Audit](outputs/07_psi_drift_governance.png)
*Takeaway: Overall model score distribution remains highly stable into future OOT months (**Score PSI = `0.0173`** vs. `< 0.10` stable threshold; all deciles near `10%`). Crucially, the feature-level PSI audit flags unbounded `ent_prior_txn_cnt` at **`PSI = 0.2941` (`> 0.25` severe drift)** while confirming every bounded rolling SQL window (`1h: 0.0002`, `24h: 0.0004`, `7d: 0.0022`) stays virtually drift-free — closing the loop on our Stage 4 ablation finding.*

---

## 7. Production Limitations & Governance Considerations

1. **Proxy vs. True Card Identifiers:** Because public payment data excludes raw card numbers under PCI-DSS/PDPO, SQL windows partition by `(card1, addr1)`. In live bank deployment, the SQL `PARTITION BY` key swaps cleanly to `hashed_card_pan` and `customer_id` with zero architectural change.
2. **Verification & Chargeback Label Delay:** Real card-not-present fraud labels often arrive 15–60 days late via customer disputes/chargebacks. Production retraining must apply a maturity buffer so unresolved recent transactions are not mislabeled as legitimate (`0`).
3. **Concept Drift & Threshold Recalibration:** Even with stable Score PSI (`0.0173`), locking the 1% FPR threshold on Month 5 yielded `1.37%` FPR on Months 6–7 (`+0.37 pp`). Banks must run rolling monthly threshold recalibration and quarterly retraining.
4. **Adversarial Adaptation & Human-in-the-Loop:** Fraudsters probe controls (e.g., `<$25` card testing). Scores serve as augmented decision support for step-up authentication and analyst queues — never unmonitored autonomous account closure.
5. **Privacy & Compliance (HK PDPO):** No PII is stored or required; all entity behavioral features operate on tokenized identifiers and aggregate windows.

---

## 8. Repository Structure & How to Reproduce

| File / Folder | What It Does |
| :--- | :--- |
| [README.md](README.md) | Executive showcase, Before-vs.-After comparison, embedded charts, and HKMA governance notes |
| [requirements.txt](requirements.txt) | Exact Python package dependencies to reproduce the full pipeline |
| [sql/feature_engineering.sql](sql/feature_engineering.sql) | SQLite `LEFT JOIN` and strictly past-only (`1 PRECEDING`) window functions for velocity & spend features |
| [src/01_data_audit.py](src/01_data_audit.py) | Stage 1: Raw schema, primary-key integrity, monthly drift, and dollar-exposure audit |
| [src/02_build_sqlite_features.py](src/02_build_sqlite_features.py) | Stage 2: Ingests CSVs into SQLite, executes the SQL pipeline, and runs zero-leakage assertions |
| [src/03_eda_and_split.py](src/03_eda_and_split.py) | Stage 3: Locks chronological OOT split (`M1–M4 / M5 / M6–M7`) and exports EDA charts |
| [src/04_train_and_benchmark.py](src/04_train_and_benchmark.py) | Stage 4: Reproduces v1 failure modes, runs SQL ablation, and benchmarks LogReg / XGBoost / LightGBM |
| [src/05_cost_and_policy_calibration.py](src/05_cost_and_policy_calibration.py) | Stage 5: Calibrates FPR caps, Expected-Loss dollar rules (`$5/$15/$30`), and the 3-tier bank policy |
| [src/06_explainability_and_drift.py](src/06_explainability_and_drift.py) | Stage 6: Computes TreeSHAP global/local case explanations and PSI score/feature drift audit |
| [outputs/](outputs/) | All 7 high-resolution charts (`01`–`07*.png`) and 6 verified JSON audit logs (`01`–`06*.json`) referenced above |

### Reproducing Locally
1. **Download Official Data:** Join and download `train_transaction.csv` and `train_identity.csv` from Kaggle's [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection/data) competition and place both files in `data/raw/`.
2. **Install Dependencies:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Run Pipeline End-to-End:**
   ```bash
   python src/01_data_audit.py
   python src/02_build_sqlite_features.py
   python src/03_eda_and_split.py
   python src/04_train_and_benchmark.py
   python src/05_cost_and_policy_calibration.py
   python src/06_explainability_and_drift.py
   ```
   *(Note on macOS Apple Silicon: if LightGBM requires `libomp`, install via `brew install libomp` or point `DYLD_LIBRARY_PATH` to `.venv/lib/python3.x/site-packages/sklearn/.dylibs`.)*
