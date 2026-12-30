-- =============================================================================
-- Stage 2: Causal (Past-Only) SQL Feature Engineering Pipeline
-- Database : SQLite (data/fraud_risk.db)
-- Source   : raw_transactions (590,540 rows) LEFT JOIN raw_identity (144,233 rows)
--
-- DESIGN PRINCIPLES (REAL BANKING STANDARDS):
--   1. LEFT JOIN preserves 100% of payment rows (never drop unmatched rows).
--   2. Zero data leakage: every window uses strictly PAST rows only
--      (`... AND 1 PRECEDING`), never the current transaction or future rows.
--   3. Dual behavioral keys:
--        - `card_entity` (`card1` + `addr1`) for tight card+billing profiles.
--        - `card1` alone to track card velocity even if `addr1` changes/is missing.
--      (In live bank production, replace PARTITION BY keys with `hashed_card_pan`
--       and `customer_id`; the exact same SQL logic applies.)
-- =============================================================================

DROP TABLE IF EXISTS model_features;

CREATE TABLE model_features AS
WITH joined_base AS (
    SELECT
        -- Primary key, target, and chronological timestamp (seconds)
        t.TransactionID,
        t.isFraud,
        t.TransactionDT,

        -- Chronological period & time-of-day features (for OOT split & night-risk)
        CAST((t.TransactionDT - 86400) / (30 * 86400) AS INTEGER) + 1 AS month_bin,
        CAST((t.TransactionDT / 3600) % 24 AS INTEGER)                AS txn_hour,
        CAST((t.TransactionDT / 86400) % 7 AS INTEGER)                AS txn_dow,
        CASE
            WHEN CAST((t.TransactionDT / 3600) % 24 AS INTEGER) <= 5
              OR CAST((t.TransactionDT / 3600) % 24 AS INTEGER) >= 22
            THEN 1 ELSE 0
        END AS is_night_hour,

        -- Dual behavioral entity keys
        CAST(t.card1 AS TEXT) || '_' || COALESCE(CAST(CAST(t.addr1 AS INTEGER) AS TEXT), 'MISSING')
            AS card_entity,

        -- Core payment & amount structure
        t.TransactionAmt,
        ROUND(t.TransactionAmt - CAST(t.TransactionAmt AS INTEGER), 4) AS amt_cents,
        CASE
            WHEN ABS(t.TransactionAmt - ROUND(t.TransactionAmt, 0)) < 0.001
            THEN 1 ELSE 0
        END AS is_round_dollar,
        t.ProductCD,

        -- Card & billing attributes
        t.card1, t.card2, t.card3, t.card4, t.card5, t.card6,
        t.addr1, t.addr2, t.dist1, t.dist2,
        CASE WHEN t.addr1 IS NULL THEN 1 ELSE 0 END AS is_addr_missing,

        -- Email risk signals
        t.P_emaildomain,
        t.R_emaildomain,
        CASE WHEN t.P_emaildomain IS NULL THEN 1 ELSE 0 END AS is_p_email_missing,
        CASE WHEN t.R_emaildomain IS NULL THEN 1 ELSE 0 END AS is_r_email_missing,
        CASE
            WHEN t.P_emaildomain IS NOT NULL
             AND t.R_emaildomain IS NOT NULL
             AND t.P_emaildomain != t.R_emaildomain
            THEN 1 ELSE 0
        END AS email_domain_mismatch,
        CASE
            WHEN t.P_emaildomain IN (
                'gmail.com', 'yahoo.com', 'hotmail.com', 'outlook.com',
                'aol.com', 'icloud.com', 'live.com', 'msn.com', 'protonmail.com'
            ) THEN 1 ELSE 0
        END AS is_free_p_email,

        -- Interpretable count (C), time-delta (D), and match (M) columns
        t.C1, t.C2, t.C3, t.C4, t.C5, t.C6, t.C7,
        t.C8, t.C9, t.C10, t.C11, t.C12, t.C13, t.C14,
        t.D1, t.D2, t.D3, t.D4, t.D5, t.D6, t.D7, t.D8,
        t.D9, t.D10, t.D11, t.D12, t.D13, t.D14, t.D15,
        t.M1, t.M2, t.M3, t.M4, t.M5, t.M6, t.M7, t.M8, t.M9,

        -- Identity / device table signals (preserved via LEFT JOIN)
        CASE WHEN i.TransactionID IS NOT NULL THEN 1 ELSE 0 END AS has_identity_record,
        COALESCE(i.DeviceType, 'MISSING') AS DeviceType,
        CASE
            WHEN i.id_30 LIKE 'Windows%' OR i.DeviceInfo LIKE 'Windows%' THEN 'Windows'
            WHEN i.id_30 LIKE 'iOS%'     OR i.DeviceInfo LIKE 'iOS%'     THEN 'iOS'
            WHEN i.id_30 LIKE 'Android%' OR i.DeviceInfo LIKE 'SM-%'
                 OR i.DeviceInfo LIKE 'SAMSUNG%'                         THEN 'Android'
            WHEN i.id_30 LIKE 'Mac%'     OR i.DeviceInfo LIKE 'MacOS%'   THEN 'MacOS'
            WHEN i.TransactionID IS NULL                                 THEN 'NoIdentity'
            ELSE 'Other'
        END AS device_os_family,
        i.id_01, i.id_02, i.id_12, i.id_15, i.id_28, i.id_29,
        i.id_35, i.id_36, i.id_37, i.id_38

    FROM raw_transactions t
    LEFT JOIN raw_identity i
        ON t.TransactionID = i.TransactionID
),

causal_windows AS (
    SELECT
        b.*,

        -- ---------------------------------------------------------------------
        -- 1. Card-Entity (`card1 + addr1`) Strictly Past-Only Velocity & Spend
        --    RANGE BETWEEN <sec> PRECEDING AND 1 PRECEDING excludes the current
        --    transaction and any same-second/future rows -> zero leakage.
        -- ---------------------------------------------------------------------
        COUNT(*) OVER (
            PARTITION BY card_entity
            ORDER BY TransactionDT
            RANGE BETWEEN 3600 PRECEDING AND 1 PRECEDING
        ) AS ent_txn_cnt_1h,

        COUNT(*) OVER (
            PARTITION BY card_entity
            ORDER BY TransactionDT
            RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING
        ) AS ent_txn_cnt_24h,

        COUNT(*) OVER (
            PARTITION BY card_entity
            ORDER BY TransactionDT
            RANGE BETWEEN 604800 PRECEDING AND 1 PRECEDING
        ) AS ent_txn_cnt_7d,

        COALESCE(SUM(TransactionAmt) OVER (
            PARTITION BY card_entity
            ORDER BY TransactionDT
            RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING
        ), 0.0) AS ent_amt_sum_24h,

        COUNT(*) OVER (
            PARTITION BY card_entity
            ORDER BY TransactionDT, TransactionID
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS ent_prior_txn_cnt,

        AVG(TransactionAmt) OVER (
            PARTITION BY card_entity
            ORDER BY TransactionDT, TransactionID
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS ent_prior_amt_avg,

        TransactionDT - LAG(TransactionDT) OVER (
            PARTITION BY card_entity
            ORDER BY TransactionDT, TransactionID
        ) AS ent_secs_since_prev,

        -- ---------------------------------------------------------------------
        -- 2. Card-Only (`card1`) Velocity & Billing-Address Change Signal
        --    Captures rapid bursts or billing-region shifts even when `addr1`
        --    changes or is missing on a stolen/foreign card attempt.
        -- ---------------------------------------------------------------------
        COUNT(*) OVER (
            PARTITION BY card1
            ORDER BY TransactionDT
            RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING
        ) AS card1_txn_cnt_24h,

        AVG(TransactionAmt) OVER (
            PARTITION BY card1
            ORDER BY TransactionDT, TransactionID
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS card1_prior_amt_avg,

        TransactionDT - LAG(TransactionDT) OVER (
            PARTITION BY card1
            ORDER BY TransactionDT, TransactionID
        ) AS card1_secs_since_prev,

        LAG(addr1) OVER (
            PARTITION BY card1
            ORDER BY TransactionDT, TransactionID
        ) AS card1_prev_addr1

    FROM joined_base b
)

SELECT
    w.*,

    -- Spend anomaly ratios (current transaction vs. entity's own prior average)
    CASE
        WHEN w.ent_prior_amt_avg IS NOT NULL AND w.ent_prior_amt_avg > 0
        THEN ROUND(w.TransactionAmt / w.ent_prior_amt_avg, 4)
        ELSE NULL
    END AS ent_amt_to_hist_ratio,

    CASE
        WHEN w.ent_prior_amt_avg IS NOT NULL
        THEN ROUND(w.TransactionAmt - w.ent_prior_amt_avg, 4)
        ELSE NULL
    END AS ent_amt_diff_hist,

    CASE
        WHEN w.card1_prior_amt_avg IS NOT NULL AND w.card1_prior_amt_avg > 0
        THEN ROUND(w.TransactionAmt / w.card1_prior_amt_avg, 4)
        ELSE NULL
    END AS card1_amt_to_hist_ratio,

    -- First-seen flag (new card+billing profile with zero prior history)
    CASE WHEN w.ent_prior_txn_cnt = 0 THEN 1 ELSE 0 END AS is_first_ent_txn,

    -- Billing-region shift flag on `card1`
    CASE
        WHEN w.card1_prev_addr1 IS NOT NULL
         AND w.addr1 IS NOT NULL
         AND w.addr1 != w.card1_prev_addr1
        THEN 1 ELSE 0
    END AS card1_addr_changed

FROM causal_windows w
ORDER BY w.TransactionDT, w.TransactionID;

CREATE INDEX IF NOT EXISTS idx_model_features_dt ON model_features (TransactionDT);
CREATE INDEX IF NOT EXISTS idx_model_features_month ON model_features (month_bin);
