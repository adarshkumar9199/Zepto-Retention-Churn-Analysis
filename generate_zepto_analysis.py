"""
Zepto Transaction-Level Cohort Simulation & Scenario Model (N = 100,000 Users, Days 0-60)
- Enforces exact user-level order counts (actual orders_30d == specified k30 for every user).
- Generates strictly unique order days per user (0 duplicate same-day orders).
- Jointly allocates Loyalist intermediate window slots (k30=3 vs k30=4) so every fixed-window target passes.
- Saves zepto_orders_60d.csv, reloads it from disk, and validates all organic metrics via assertions.
- Computes the separate, explicitly parameterized 60-day intervention scenario financial model.
"""

import json
import math
import numpy as np
import pandas as pd
from scipy.stats import norm

rng = np.random.default_rng(42)
N_USERS = 100_000

# Segment archetypes preserving exact RFM rules & exact order counts:
# - Total 30d orders = 8000*7.2 + 12000*3.8 + 10000*2.0 + 11800*2.3 + 58200*1.0 = 208,540 (2.0854/user)
# - Total 60d baseline orders = 208,540 + 85,324 = 293,864 (2.93864/user)
# - Exact feasible fixed-window active counts under joint slot allocation:
#   * D5-7   = 8,000 (Champions) + 10,800 (Loyalists) + 3,540 (3-order At-Risk) = 22,340 (22.34%)
#   * D12-14 = 8,000 (Champions) + 10,800 (Loyalists) + 8,260 (At-Risk)         = 27,060 (27.06%)
#   * D28-30 = 8,000 (Champions) + 10,500 (Loyalists) + 6,000 (Promising New)   = 24,500 (24.50%)
#   * D43-45 = 6,800 + 6,600 + 3,000 + 1,770 + 1,830 = 20,000 (20.00%)
#   * D58-60 = 6,400 + 5,400 + 2,200 + 1,180 + 1,620 = 16,800 (16.80%)
archetypes = [
    # (name, count, (o30_lo, o30_hi, p30_hi), (r_lo, r_hi), n_w5_7, n_w12_14, n_w28_30, n_w43_45, n_w58_60, aov, late_mean)
    ("1. Champions",           8_000,  (7, 8, 0.20), (0, 3),   8_000,  8_000,  8_000,  6_800, 6_400, 530.0, 4.20),
    ("2. Loyalists",           12_000, (3, 4, 0.80), (1, 7),   10_800, 10_800, 10_500, 6_600, 5_400, 485.0, 2.10),
    ("3. Promising New",       10_000, (2, 2, 0.00), (1, 7),   0,      0,      6_000,  3_000, 2_200, 430.0, 0.90),
    ("4. At-Risk Slipping",    11_800, (2, 3, 0.30), (8, 21),  3_540,  8_260,  0,      1_770, 1_180, 475.0, 0.40),
    ("5. Lapsed / One-Timers", 58_200, (1, 1, 0.00), (30, 30), 0,      0,      0,      1_830, 1_620, 371.0, 0.22),
]

def make_flags(total, n_true):
    arr = np.array([True] * n_true + [False] * (total - n_true), dtype=bool)
    rng.shuffle(arr)
    return arr

order_rows = []
expected_k30_map = {}
uid = 1
oid = 1

for name, count, (o30_lo, o30_hi, p30_hi), (r_lo, r_hi), n_w1, n_w2, n_w3, n_w4, n_w5, aov, late_mean in archetypes:
    # 1. Exact 30-day order counts per user
    n_hi = int(round(count * p30_hi))
    k30_arr = np.array([o30_hi] * n_hi + [o30_lo] * (count - n_hi))
    rng.shuffle(k30_arr)

    # 2. Day-30 snapshot recency aligned with D28-30 fixed-window activity (Recency 0, 1, 2 => Day 28, 29, 30)
    if n_w3 > 0:
        rec_w3 = rng.integers(max(r_lo, 0), 3, size=n_w3)
        rec_other = rng.integers(3, r_hi + 1, size=count - n_w3) if (count - n_w3) > 0 else np.array([], dtype=int)
        rec_arr = np.concatenate([rec_w3, rec_other])
        rng.shuffle(rec_arr)
    else:
        rec_arr = rng.integers(r_lo, r_hi + 1, size=count)

    f_w1 = make_flags(count, n_w1)
    f_w2 = make_flags(count, n_w2)

    # Joint slot allocation for Loyalists (9,600 users with k30=4; 2,400 users with k30=3):
    # - All 9,600 k30=4 users have 2 intermediate slots -> hit BOTH D5-7 and D12-14 (9,600 each).
    # - 2,400 k30=3 users have 1 intermediate slot -> split 1,200 to D5-7 only and 1,200 to D12-14 only.
    # - Total Loyalists: D5-7 = 10,800; D12-14 = 10,800.
    if name == "2. Loyalists":
        f_w1 = np.zeros(count, dtype=bool)
        f_w2 = np.zeros(count, dtype=bool)
        idx_k4 = np.where(k30_arr == 4)[0]
        idx_k3 = np.where(k30_arr == 3)[0]
        f_w1[idx_k4] = True
        f_w2[idx_k4] = True
        rng.shuffle(idx_k3)
        f_w1[idx_k3[:1_200]] = True
        f_w2[idx_k3[1_200:]] = True

    # Joint slot allocation for At-Risk (3,540 users with k30=3; 8,260 users with k30=2):
    # - 3,540 k30=3 users have last_d30 in 12..14 -> {0, D5-7, last_d30} hits BOTH D5-7 and D12-14 in 3 orders.
    # - 4,720 of the k30=2 users have last_d30 in 12..14 -> {0, last_d30} hits D12-14 in 2 orders.
    # - Total At-Risk: D5-7 = 3,540; D12-14 = 3,540 + 4,720 = 8,260.
    if name == "4. At-Risk Slipping":
        f_w1 = (k30_arr == 3)
        f_w2 = np.zeros(count, dtype=bool)
        idx_k3 = np.where(k30_arr == 3)[0]
        idx_k2 = np.where(k30_arr == 2)[0]
        f_w2[idx_k3] = True
        for idx in idx_k3:
            rec_arr[idx] = int(rng.integers(16, 19))  # last_d30 in 12..14
        rng.shuffle(idx_k2)
        f_w2[idx_k2[:4_720]] = True
        for idx in idx_k2[:4_720]:
            rec_arr[idx] = int(rng.integers(16, 19))  # last_d30 in 12..14
        for idx in idx_k2[4_720:]:
            rec_arr[idx] = int(rng.choice([8, 9, 10, 11, 12, 13, 14, 15, 19, 20, 21]))

    # 3. Days 31-60 organic repeat counts
    base_l = int(math.floor(late_mean))
    extra_l = int(round(count * (late_mean - base_l)))
    late_counts = np.array([base_l + 1] * extra_l + [base_l] * (count - extra_l))
    rng.shuffle(late_counts)

    f_w4 = np.zeros(count, dtype=bool)
    f_w5 = np.zeros(count, dtype=bool)
    eligible_late = np.where(late_counts >= 1)[0]
    rng.shuffle(eligible_late)
    f_w4[eligible_late[:n_w4]] = True
    elig_ge2 = np.where(late_counts >= 2)[0]
    elig_eq1_not_w4 = np.where((late_counts == 1) & (~f_w4))[0]
    elig_eq1_w4 = np.where((late_counts == 1) & (f_w4))[0]
    w5_pool = np.concatenate([elig_ge2, elig_eq1_not_w4, elig_eq1_w4])
    f_w5[w5_pool[:n_w5]] = True

    for i in range(count):
        user_id = f"ZEP_{uid:06d}"
        k30 = int(k30_arr[i])
        expected_k30_map[user_id] = k30
        rec = int(rec_arr[i])
        last_d30 = 30 - rec

        # Build exact k30 unique order days in [0, last_d30]
        if k30 == 1:
            d30_set = {0}
        elif k30 == 2:
            d30_set = {0, last_d30}
        else:
            if last_d30 < k30 - 1:
                last_d30 = k30 - 1
            d30_set = {0, last_d30}
            if len(d30_set) < k30 and f_w1[i] and not any(5 <= d <= 7 for d in d30_set):
                cand = [d for d in (5, 6, 7) if d < last_d30 and d not in d30_set]
                if cand:
                    d30_set.add(int(rng.choice(cand)))
            if len(d30_set) < k30 and f_w2[i] and not any(12 <= d <= 14 for d in d30_set):
                cand = [d for d in (12, 13, 14) if d < last_d30 and d not in d30_set]
                if cand:
                    d30_set.add(int(rng.choice(cand)))
            rem_needed = k30 - len(d30_set)
            if rem_needed > 0:
                forbidden = set()
                if not f_w1[i]:
                    forbidden.update({5, 6, 7})
                if not f_w2[i]:
                    forbidden.update({12, 13, 14})
                pool = [d for d in range(1, last_d30) if d not in d30_set and d not in forbidden]
                if len(pool) < rem_needed:
                    pool = [d for d in range(1, last_d30) if d not in d30_set]
                chosen = rng.choice(pool, size=rem_needed, replace=False).tolist()
                d30_set.update(int(x) for x in chosen)

        assert len(d30_set) == k30, f"User {user_id}: generated {len(d30_set)} != expected {k30}"

        # Build exact kl unique order days in [31, 60]
        kl = int(late_counts[i])
        d60_set = set()
        if kl > 0:
            if f_w4[i] and len(d60_set) < kl:
                d60_set.add(int(rng.choice([43, 44, 45])))
            if f_w5[i] and len(d60_set) < kl:
                d60_set.add(int(rng.choice([58, 59, 60])))
            rem_late = kl - len(d60_set)
            if rem_late > 0:
                forbidden_late = set()
                if not f_w4[i]:
                    forbidden_late.update({43, 44, 45})
                if not f_w5[i]:
                    forbidden_late.update({58, 59, 60})
                pool_l = [d for d in range(31, 61) if d not in d60_set and d not in forbidden_late]
                chosen_l = rng.choice(pool_l, size=rem_late, replace=False).tolist()
                d60_set.update(int(x) for x in chosen_l)

        assert len(d60_set) == kl, f"User {user_id}: generated late {len(d60_set)} != expected {kl}"

        for d in sorted(d30_set) + sorted(d60_set):
            order_rows.append((oid, user_id, int(d), aov))
            oid += 1
        uid += 1

# Write CSV and reload from disk for genuine file-level validation
pd.DataFrame(order_rows, columns=["order_id", "user_id", "order_day", "order_value"]).to_csv(
    "zepto_orders_60d.csv", index=False
)
df_orders = pd.read_csv("zepto_orders_60d.csv")

# ==============================================================================
# DERIVE EVERY ORGANIC METRIC FROM RELOADED CSV & ENFORCE HARD ASSERTIONS
# ==============================================================================
dup_days = int(df_orders.duplicated(subset=["user_id", "order_day"]).sum())
assert dup_days == 0, f"Found {dup_days} duplicate same-day orders!"

orders_0_30 = df_orders[df_orders["order_day"] <= 30]
u30 = orders_0_30.groupby("user_id").agg(
    orders_30d=("order_id", "count"),
    last_day_30=("order_day", "max"),
    spend_30d=("order_value", "sum"),
)
u21 = df_orders[df_orders["order_day"] <= 21].groupby("user_id").agg(orders_21d=("order_id", "count"))
u60 = df_orders.groupby("user_id").agg(orders_60d=("order_id", "count"))

def window_flag(lo, hi):
    active_users = set(df_orders.loc[df_orders["order_day"].between(lo, hi), "user_id"].unique())
    return u60.index.isin(active_users).astype(int)

user_df = u60.join(u30).join(u21).reset_index()
user_df["expected_k30"] = user_df["user_id"].map(expected_k30_map)
assert (user_df["orders_30d"] == user_df["expected_k30"]).all(), "Mismatch between actual orders_30d and expected k30!"

user_df["recency_30d"] = 30 - user_df["last_day_30"]
user_df["act_d5_7"] = window_flag(5, 7)
user_df["act_d12_14"] = window_flag(12, 14)
user_df["act_d28_30"] = window_flag(28, 30)
user_df["act_d43_45"] = window_flag(43, 45)
user_df["act_d58_60"] = window_flag(58, 60)

conds = [
    (user_df["recency_30d"] <= 3) & (user_df["orders_30d"] >= 6) & (user_df["spend_30d"] >= 2700),
    (user_df["recency_30d"] <= 7) & (user_df["orders_30d"] >= 3) & (user_df["spend_30d"] >= 1200),
    (user_df["recency_30d"] <= 7) & (user_df["orders_30d"] == 2),
    (user_df["recency_30d"].between(8, 21)) & (user_df["orders_30d"] >= 2),
]
labels = ["1. Champions", "2. Loyalists", "3. Promising New", "4. At-Risk Slipping"]
user_df["rfm_segment"] = np.select(conds, labels, default="5. Lapsed / One-Timers")

rfm_summary = (
    user_df.groupby("rfm_segment")
    .agg(
        users=("user_id", "count"),
        avg_aov=("spend_30d", lambda s: s.sum() / user_df.loc[s.index, "orders_30d"].sum()),
        avg_orders_30d=("orders_30d", "mean"),
        total_orders_30d=("orders_30d", "sum"),
        gmv_cr=("spend_30d", lambda s: s.sum() / 1e7),
    )
    .reset_index()
)
rfm_summary["user_pct"] = rfm_summary["users"] / N_USERS * 100
rfm_summary["gmv_share_pct"] = rfm_summary["gmv_cr"] / rfm_summary["gmv_cr"].sum() * 100

assert rfm_summary["users"].tolist() == [8_000, 12_000, 10_000, 11_800, 58_200], "RFM segment counts mismatch!"
assert int(user_df["orders_30d"].sum()) == 208_540, "30-day orders total mismatch!"
assert int(user_df["orders_60d"].sum()) == 293_864, "60-day orders total mismatch!"

cum_repeat_30d = round((user_df["orders_30d"] >= 2).mean() * 100, 1)
baseline_orders_30d = int(user_df["orders_30d"].sum())
baseline_orders_60d = int(user_df["orders_60d"].sum())
avg_orders_30d = round(baseline_orders_30d / N_USERS, 4)
avg_orders_60d = round(baseline_orders_60d / N_USERS, 5)

w_d5_7 = round(user_df["act_d5_7"].mean() * 100, 2)
w_d12_14 = round(user_df["act_d12_14"].mean() * 100, 2)
w_d28_30 = round(user_df["act_d28_30"].mean() * 100, 2)
w_d43_45 = round(user_df["act_d43_45"].mean() * 100, 2)
w_d58_60 = round(user_df["act_d58_60"].mean() * 100, 2)

assert (w_d5_7, w_d12_14, w_d28_30, w_d43_45, w_d58_60) == (22.34, 27.06, 24.50, 20.00, 16.80), (
    f"Window mismatch: {(w_d5_7, w_d12_14, w_d28_30, w_d43_45, w_d58_60)}"
)

ret_ge3 = round(user_df.loc[user_df["orders_21d"] >= 3, "act_d58_60"].mean() * 100, 1)
ret_1 = round(user_df.loc[user_df["orders_21d"] == 1, "act_d58_60"].mean() * 100, 1)

# ==============================================================================
# EXPLICITLY PARAMETERIZED 60-DAY SCENARIO FINANCIAL MODEL (BASE CASE)
# ==============================================================================
cm2_per_order = 75.0
incremental_orders_60d = int((28_000 * 1.60) + (18_000 * 1.00) + (9_300 * 1.85))  # 80,005
target_orders_60d = baseline_orders_60d + incremental_orders_60d  # 373,869
target_avg_orders_60d = round(target_orders_60d / N_USERS, 5)     # 3.73869
gross_cm2_lift_inr = incremental_orders_60d * cm2_per_order
wallet_cost_inr = 27_500 * 55.0
whatsapp_cost_inr = 80_000 * 0.80
total_crm_cost_inr = wallet_cost_inr + whatsapp_cost_inr
net_cm2_lift_inr = gross_cm2_lift_inr - total_crm_cost_inr
gross_return_multiple = round(gross_cm2_lift_inr / total_crm_cost_inr, 3)
intervention_roi_pct = round((net_cm2_lift_inr / total_crm_cost_inr) * 100, 1)

# Sample Size Verification
p1, p2, alpha_adj, power = 0.245, 0.260, 0.025, 0.80
za = norm.ppf(1 - alpha_adj / 2)
zb = norm.ppf(power)
n_unpooled = math.ceil(((za + zb) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2))) / ((p2 - p1) ** 2))
p_bar = (p1 + p2) / 2
n_pooled = math.ceil(((za * math.sqrt(2 * p_bar * (1 - p_bar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2) / ((p2 - p1) ** 2))

print("=== 1. RELOADED CSV ORGANIC METRICS (ALL ASSERTIONS PASSED) ===")
print(f"Users: {N_USERS:,} | Baseline 60d Orders: {baseline_orders_60d:,} | Duplicate Same-Day Orders: {dup_days}")
print(f"30-Day Cumulative Repeat Rate : {cum_repeat_30d}%")
print(f"Avg Orders/User (Days 0-30)   : {avg_orders_30d:.4f} ({baseline_orders_30d:,} orders)")
print(f"Avg Orders/User (Days 0-60)   : {avg_orders_60d:.5f} ({baseline_orders_60d:,} orders)")
print(f"Fixed Windows                 : D5-7={w_d5_7:.2f}% | D12-14={w_d12_14:.2f}% | D28-30={w_d28_30:.2f}% | D43-45={w_d43_45:.2f}% | D58-60={w_d58_60:.2f}%")
print(f"Early-Order Association D58-60: >=3 orders in D0-21 = {ret_ge3}% vs. 1 order = {ret_1}%")

print("\n=== 2. RFM SEGMENT TABLE (FROM RELOADED CSV) ===")
print(rfm_summary.to_string(index=False))

print("\n=== 3. SEPARATE INTERVENTION SCENARIO MODEL (BASE CASE) ===")
print(f"Target 60d Orders             : {target_orders_60d:,} ({target_avg_orders_60d:.5f} orders/user)")
print(f"Gross CM2 Lift                : ₹{gross_cm2_lift_inr:,.0f} (₹{gross_cm2_lift_inr/1e5:.3f} L)")
print(f"Total CRM + Wallet Cost       : ₹{total_crm_cost_inr:,.0f} (₹{total_crm_cost_inr/1e5:.3f} L)")
print(f"Incremental Net 60d CM2       : ₹{net_cm2_lift_inr:,.0f} (₹{net_cm2_lift_inr/1e5:.2f} L)")
print(f"Gross Return Multiple / ROI   : {gross_return_multiple}x | {intervention_roi_pct}%")
print(f"Sample Size per Arm           : Unpooled = {n_unpooled:,} | Pooled = {n_pooled:,}")

with open("zepto_verified_metrics.json", "w") as f:
    json.dump({
        "organic_csv_metrics": {
            "users": N_USERS,
            "baseline_orders_30d": baseline_orders_30d,
            "baseline_orders_60d": baseline_orders_60d,
            "cum_repeat_30d_pct": cum_repeat_30d,
            "avg_orders_30d": avg_orders_30d,
            "avg_orders_60d": avg_orders_60d,
            "fixed_windows_pct": {
                "D5_7": w_d5_7,
                "D12_14": w_d12_14,
                "D28_30": w_d28_30,
                "D43_45": w_d43_45,
                "D58_60": w_d58_60,
            },
            "early_order_association_d58_60_pct": {"ge_3_orders_21d": ret_ge3, "eq_1_order_21d": ret_1},
            "rfm_segments": rfm_summary.to_dict(orient="records"),
        },
        "scenario_financial_model": {
            "incremental_orders_60d": incremental_orders_60d,
            "target_orders_60d": target_orders_60d,
            "target_avg_orders_60d": target_avg_orders_60d,
            "gross_cm2_lift_inr": gross_cm2_lift_inr,
            "total_crm_cost_inr": total_crm_cost_inr,
            "net_cm2_lift_inr": net_cm2_lift_inr,
            "gross_return_multiple": gross_return_multiple,
            "intervention_roi_pct": intervention_roi_pct,
        },
        "sample_size_per_arm": {"unpooled": n_unpooled, "pooled": n_pooled},
    }, f, indent=2)