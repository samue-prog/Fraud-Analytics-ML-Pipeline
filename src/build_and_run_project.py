from __future__ import annotations

from pathlib import Path
import subprocess
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import nbformat as nbf
import pandas as pd

nb = nbf.v4.new_notebook()
cells = []

def md(text: str):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))

def code(text: str):
    cells.append(nbf.v4.new_code_cell(text.strip()))

md("""
# Fraud Detection & Transaction Monitoring Analytics
**Kenyan retail banking | synthetic data | Python end-to-end**  
Moturi Samwel Mauti, CFE | Financial Crime & Fraud Analytics Specialist | Nairobi, Kenya
""")

md("## 1. Setup")
code("""
from __future__ import annotations

%matplotlib inline

import io
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

ROOT_DIR = Path("..").resolve() if Path.cwd().name == "notebooks" else Path(".").resolve()
DATA_DIR = ROOT_DIR / "data"
CHART_DIR = ROOT_DIR / "charts"
SEED = 42
TRAIN_END = "2026-09-01"
ALERT_RATES = [0.01, 0.026, 0.05]
COST_PER_ALERT_KES = 500.0
MIN_GROUP_N = 200

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 10,
})
C_LEGIT, C_FRAUD, C_ACCENT = "#4C78A8", "#E45756", "#F58518"

SUMMARY_LINES: list[str] = []
CHART_COUNT = 0

def log(msg: str = "") -> None:
    print(msg)
    SUMMARY_LINES.append(msg)

def prepare_chart_dir() -> None:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Charts will be saved to: {CHART_DIR}")

def save_fig(name: str) -> None:
    global CHART_COUNT
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    target = CHART_DIR / f"{name}.png"
    target.write_bytes(buf.getvalue())
    CHART_COUNT += 1
    print(f"  saved copy: {target.name}")
    plt.show()
    plt.close()

prepare_chart_dir()
""")

md("## 2. Load data and sanity checks")
code("""
def load_data() -> pd.DataFrame:
    log("=" * 70)
    log("1. LOAD & SANITY CHECKS")
    log("=" * 70)
    df = pd.read_csv(DATA_DIR / "transactions_clean.csv", parse_dates=["transaction_datetime"])
    df = df.sort_values("transaction_datetime").reset_index(drop=True)
    log(f"Rows: {len(df):,} | Columns: {df.shape[1]} | Customers: {df['customer_id'].nunique():,}")
    log(f"Date range: {df['transaction_datetime'].min()} -> {df['transaction_datetime'].max()}")
    log(f"Null cells: {int(df.isna().sum().sum())} | Duplicate IDs: {int(df['transaction_id'].duplicated().sum())}")
    log(f"Fraud rate: {df['fraud_flag'].mean():.2%} ({int(df['fraud_flag'].sum()):,} fraud tx)")
    fraud_val = df.loc[df.fraud_flag == 1, "amount"].sum()
    tot_val = df["amount"].sum()
    log(f"Fraud value: KES {fraud_val:,.0f} of KES {tot_val:,.0f} total ({fraud_val / tot_val:.1%})")
    df["hour"] = df["transaction_datetime"].dt.hour
    df["dow"] = df["transaction_datetime"].dt.dayofweek
    df["month"] = df["transaction_datetime"].dt.to_period("M").astype(str)
    return df

def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)

df = load_data()
""")

md("## 3. Data cleaning (dirty file)")
code("""
def run_cleaning_demo() -> pd.DataFrame:
    log("\\n" + "=" * 70)
    log("2. DATA CLEANING DEMO (transactions_dirty.csv)")
    log("=" * 70)
    dirty = pd.read_csv(DATA_DIR / "transactions_dirty.csv")
    ref = pd.read_csv(DATA_DIR / "transactions_clean.csv", usecols=["channel", "location"])
    canon_channel = {c.upper(): c for c in ref["channel"].unique()}
    canon_location = set(ref["location"].unique()) | {"Unknown"}

    def customer_median(d: pd.DataFrame) -> pd.Series:
        return d.loc[d["amount"] > 0].groupby("customer_id")["amount"].median()

    def issue_counts(d: pd.DataFrame) -> pd.Series:
        ratio = d["amount"] / d["customer_id"].map(customer_median(d))
        return pd.Series({
            "Duplicate transaction_id": int(d["transaction_id"].duplicated().sum()),
            "Missing amount": int(d["amount"].isna().sum()),
            "Missing location": int(d["location"].isna().sum()),
            "Missing device_type": int(d["device_type"].isna().sum()),
            "Negative amount": int((d["amount"] < 0).sum()),
            "Amount spike (>50x customer median)": int(((ratio > 50) & (d["amount"] > 50_000)).sum()),
            "Channel text inconsistent": int((d["channel"].notna() & ~d["channel"].isin(ref["channel"].unique())).sum()),
            "Location text inconsistent": int((d["location"].notna() & ~d["location"].isin(canon_location)).sum()),
        })

    before = issue_counts(dirty)
    d = dirty.drop_duplicates(subset="transaction_id", keep="first").copy()
    d["channel"] = d["channel"].str.strip().str.upper().map(canon_channel).fillna(d["channel"])
    d["location"] = d["location"].str.strip().str.title()
    neg = d["amount"] < 0
    d.loc[neg, "amount"] = d.loc[neg, "amount"].abs()
    med = customer_median(d)
    spike = (d["amount"] / d["customer_id"].map(med) > 50) & (d["amount"] > 50_000)
    d.loc[spike, "amount"] = np.nan
    d["amount"] = d["amount"].fillna(d["customer_id"].map(med)).fillna(d["amount"].median())
    mode_loc = d.dropna(subset=["location"]).groupby("customer_id")["location"].agg(lambda s: s.mode().iloc[0])
    d["location"] = d["location"].fillna(d["customer_id"].map(mode_loc)).fillna("Unknown")
    mode_dev = d.dropna(subset=["device_type"]).groupby("channel")["device_type"].agg(lambda s: s.mode().iloc[0])
    d["device_type"] = d["device_type"].fillna(d["channel"].map(mode_dev))

    after = issue_counts(d)
    table = pd.DataFrame({"before": before, "after": after})
    table.to_csv(CHART_DIR / "data_cleaning_summary.csv")
    log(f"Rows: {len(dirty):,} before -> {len(d):,} after | total issues: {int(before.sum()):,} before -> {int(after.sum()):,} after")
    log(table.to_string())

    t = table.iloc[::-1]
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.barh(y + 0.2, t["before"], height=0.38, color=C_FRAUD, label="Before cleaning")
    ax.barh(y - 0.2, t["after"], height=0.38, color=C_LEGIT, label="After cleaning")
    ax.set_yticks(y)
    ax.set_yticklabels(t.index)
    for yy, (b, a) in zip(y, zip(t["before"], t["after"])):
        ax.text(b + t["before"].max() * 0.01, yy + 0.2, f"{int(b):,}", va="center", fontsize=8)
        ax.text(a + t["before"].max() * 0.01, yy - 0.2, f"{int(a):,}", va="center", fontsize=8)
    ax.set_xlim(0, t["before"].max() * 1.22)
    ax.set_xlabel("Rows affected")
    ax.set_title("Data-quality issues found and fixed in transactions_dirty.csv", fontweight="bold")
    ax.legend(loc="center right", frameon=True)
    save_fig("02_data_cleaning_before_after")
    return d

clean_df = run_cleaning_demo()
""")

md("## 4. Exploratory analysis")
code("""
def fraud_rate_bar(df: pd.DataFrame, col: str, title: str, fname: str, top: int | None = None) -> None:
    g = df.groupby(col)["fraud_flag"].agg(["count", "sum"]).rename(columns={"sum": "fraud"})
    g["rate"] = g["fraud"] / g["count"]
    ci = g.apply(lambda r: wilson_ci(int(r["fraud"]), int(r["count"])), axis=1)
    g["lo"] = [c[0] for c in ci]
    g["hi"] = [c[1] for c in ci]
    g = g.sort_values("rate", ascending=True)
    if top:
        g = g.tail(top)
    fig, ax = plt.subplots(figsize=(9, max(3.5, 0.45 * len(g) + 1.5)))
    ax.barh(
        g.index.astype(str),
        g["rate"] * 100,
        color=C_FRAUD,
        alpha=0.85,
        xerr=[np.maximum(0.0, (g["rate"] - g["lo"]) * 100), np.maximum(0.0, (g["hi"] - g["rate"]) * 100)],
        error_kw={"elinewidth": 1, "capsize": 2, "alpha": 0.6},
    )
    for i, (_, r) in enumerate(g.iterrows()):
        ax.text(r["hi"] * 100 + g["hi"].max() * 100 * 0.02, i, f"{r['rate']:.1%} (n={int(r['count']):,})", va="center", fontsize=8)
    ax.axvline(df["fraud_flag"].mean() * 100, color="black", ls="--", lw=1, label="Overall rate")
    ax.set_xlabel("Fraud rate (%) with 95% Wilson CI")
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="lower right")
    ax.set_xlim(0, g["hi"].max() * 100 * 1.35)
    save_fig(fname)

def eda_takeaways(df: pd.DataFrame) -> None:
    base = df["fraud_flag"].mean()
    log("\\nKey takeaways")
    for col, label in (("channel", "channel"), ("merchant_category", "merchant category")):
        g = df.groupby(col)["fraud_flag"].agg(["mean", "size"])
        g = g[g["size"] >= 500]
        log(f"- Riskiest {label}: {g['mean'].idxmax()} ({g['mean'].max():.1%} fraud vs {base:.1%} overall)")
    intl = df.groupby("is_international")["fraud_flag"].mean()
    log(f"- International transactions: {intl.get(1, 0):.1%} fraud vs {intl.get(0, 0):.1%} domestic")
    night = df.loc[df["hour"] <= 4, "fraud_flag"].mean()
    day = df.loc[df["hour"] > 4, "fraud_flag"].mean()
    log(f"- Night-time (00:00-04:59) fraud rate {night:.1%} vs {day:.1%} for the rest of the day")
    log(
        f"- New device: {df.loc[df.is_new_device == 1, 'fraud_flag'].mean():.1%} fraud | "
        f"2+ failed auth attempts: {df.loc[df.failed_auth_attempts >= 2, 'fraud_flag'].mean():.1%} fraud"
    )
    tv = df[df.fraud_flag == 1].groupby("fraud_typology")["amount"].sum().sort_values(ascending=False)
    log(f"- Costliest typology: {tv.index[0]} ({tv.iloc[0] / tv.sum():.0%} of all fraud value)")

def run_eda(df: pd.DataFrame) -> None:
    log("\\n" + "=" * 70)
    log("3. EXPLORATORY VISUALS")
    log("=" * 70)
    fraud_rate_bar(df, "channel", "Fraud rate by channel", "01_fraud_rate_by_channel")
    fraud_rate_bar(df, "transaction_type", "Fraud rate by transaction type", "02_fraud_rate_by_type")
    fraud_rate_bar(df, "merchant_category", "Fraud rate by merchant category", "03_fraud_rate_by_merchant")
    fraud_rate_bar(df, "location", "Fraud rate by location", "04_fraud_rate_by_location")

    pivot = df.pivot_table(index="dow", columns="hour", values="fraud_flag", aggfunc="mean").fillna(0) * 100
    fig, ax = plt.subplots(figsize=(11, 3.8))
    im = ax.imshow(pivot.values, aspect="auto", cmap="Reds")
    ax.set_yticks(range(7))
    ax.set_yticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_xticks(range(24))
    ax.set_xlabel("Hour of day")
    ax.set_title("Fraud rate (%) by hour and day of week", fontweight="bold")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Fraud rate (%)")
    save_fig("05_fraud_heatmap_hour_dow")

    m = df.groupby("month").agg(
        tx=("fraud_flag", "size"),
        fraud=("fraud_flag", "sum"),
        fraud_value=("amount", lambda s: s[df.loc[s.index, "fraud_flag"] == 1].sum()),
    )
    m["rate"] = m["fraud"] / m["tx"] * 100
    fig, ax1 = plt.subplots(figsize=(10, 4))
    ax1.bar(m.index, m["tx"], color=C_LEGIT, alpha=0.35, label="Transactions")
    ax1.set_ylabel("Transactions")
    step = max(1, len(m) // 18)
    ax1.set_xticks(range(0, len(m), step))
    ax1.set_xticklabels(m.index[::step], rotation=45, ha="right", fontsize=8)
    ax2 = ax1.twinx()
    ax2.plot(range(len(m)), m["rate"], color=C_FRAUD, marker="o", ms=3, lw=1.5, label="Fraud rate (%)")
    ax2.set_ylabel("Fraud rate (%)")
    ax2.grid(False)
    ax1.set_title("Monthly transaction volume and fraud rate", fontweight="bold")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left")
    save_fig("06_monthly_trend")

    fig, ax = plt.subplots(figsize=(9, 4.2))
    bins = np.logspace(np.log10(50), np.log10(df["amount"].max()), 50)
    ax.hist(df.loc[df.fraud_flag == 0, "amount"], bins=bins, density=True, alpha=0.6, color=C_LEGIT, label="Legitimate")
    ax.hist(df.loc[df.fraud_flag == 1, "amount"], bins=bins, density=True, alpha=0.6, color=C_FRAUD, label="Fraud")
    ax.set_xscale("log")
    ax.set_xlabel("Amount (KES, log scale)")
    ax.set_ylabel("Density")
    ax.set_title("Amount distribution: legitimate vs fraud", fontweight="bold")
    ax.legend()
    save_fig("07_amount_distribution")

    d = df[df["avg_customer_amount"] > 0].copy()
    d["ratio"] = (d["amount"] / d["avg_customer_amount"]).clip(upper=30)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    bins = np.linspace(0, 30, 61)
    ax.hist(d.loc[d.fraud_flag == 0, "ratio"], bins=bins, density=True, alpha=0.6, color=C_LEGIT, label="Legitimate")
    ax.hist(d.loc[d.fraud_flag == 1, "ratio"], bins=bins, density=True, alpha=0.6, color=C_FRAUD, label="Fraud")
    ax.set_xlabel("Amount / customer's prior average (capped at 30x)")
    ax.set_ylabel("Density")
    ax.set_title("Spend spike vs the customer's own baseline", fontweight="bold")
    ax.legend()
    save_fig("08_amount_ratio_distribution")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    fa = df.assign(fa=df["failed_auth_attempts"].clip(upper=4)).groupby("fa")["fraud_flag"].mean() * 100
    axes[0, 0].bar(fa.index.astype(str).str.replace("4", "4+"), fa.values, color=C_FRAUD)
    axes[0, 0].set_title("By failed auth attempts")
    nd = df.groupby("is_new_device")["fraud_flag"].mean() * 100
    axes[0, 1].bar(["Known device", "New device"], nd.values, color=C_FRAUD)
    axes[0, 1].set_title("By new device")
    tc = df.assign(
        tc=pd.cut(df["tx_count_last_24h"], [-1, 0, 1, 3, 6, 1000], labels=["0", "1", "2-3", "4-6", "7+"])
    ).groupby("tc", observed=False)["fraud_flag"].mean() * 100
    axes[1, 0].bar(tc.index.astype(str), tc.values, color=C_FRAUD)
    axes[1, 0].set_title("By transactions in prior 24h")
    ag = df.assign(
        ag=pd.cut(df["account_age_days"], [-1, 30, 90, 365, 1095, 10000], labels=["<30d", "30-90d", "90d-1y", "1-3y", "3y+"])
    ).groupby("ag", observed=False)["fraud_flag"].mean() * 100
    axes[1, 1].bar(ag.index.astype(str), ag.values, color=C_FRAUD)
    axes[1, 1].set_title("By account age")
    for ax in axes.ravel():
        ax.set_ylabel("Fraud rate (%)")
    fig.suptitle("Behavioural risk signals", fontweight="bold", fontsize=13)
    save_fig("09_behavioural_signals")

    s = df.sample(min(25_000, len(df)), random_state=SEED)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(s.loc[s.fraud_flag == 0, "distance_from_home_km"] + 1, s.loc[s.fraud_flag == 0, "amount"], s=6, alpha=0.25, color=C_LEGIT, label="Legitimate")
    ax.scatter(s.loc[s.fraud_flag == 1, "distance_from_home_km"] + 1, s.loc[s.fraud_flag == 1, "amount"], s=10, alpha=0.7, color=C_FRAUD, label="Fraud")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Distance from home (km, log)")
    ax.set_ylabel("Amount (KES, log)")
    ax.set_title("Distance vs amount (25k sample)", fontweight="bold")
    ax.legend(markerscale=2)
    save_fig("10_distance_vs_amount")

    fr = df[df.fraud_flag == 1].groupby("fraud_typology")["amount"].agg(["count", "sum"]).sort_values("sum", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].barh(fr.index, fr["count"], color=C_ACCENT)
    axes[0].set_title("Fraud count by typology")
    axes[1].barh(fr.index, fr["sum"] / 1e6, color=C_FRAUD)
    axes[1].set_title("Fraud value by typology (KES million)")
    axes[1].set_yticklabels([])
    fig.suptitle("Which schemes cost the most? (EDA only: never used as a model feature)", fontweight="bold")
    save_fig("11_typology_count_vs_value")

    cv = df[df.fraud_flag == 1].groupby("customer_id")["amount"].sum().sort_values(ascending=False)
    cum = cv.cumsum() / cv.sum()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(np.arange(1, len(cum) + 1) / len(cum) * 100, cum.values * 100, color=C_FRAUD, lw=2)
    ax.plot([0, 100], [0, 100], "k--", lw=1)
    ax.set_xlabel("% of fraud-affected customers")
    ax.set_ylabel("% of fraud value")
    ax.set_title("Concentration of fraud losses across customers", fontweight="bold")
    save_fig("12_fraud_value_concentration")
    eda_takeaways(df)

run_eda(df)
""")

md("## 5. Statistical tests")
code("""
def cramers_v(ct: pd.DataFrame) -> tuple[float, float]:
    chi2, p, _, _ = stats.chi2_contingency(ct)
    n = ct.values.sum()
    k = min(ct.shape) - 1
    return float(np.sqrt(chi2 / (n * k))) if k > 0 else 0.0, float(p)

def run_stat_tests(df: pd.DataFrame) -> None:
    log("\\n" + "=" * 70)
    log("4. STATISTICAL TESTS (association with fraud_flag)")
    log("=" * 70)
    rows = []
    for col in ["channel", "transaction_type", "location", "merchant_category", "device_type", "is_new_device", "is_international", "card_present"]:
        v, p = cramers_v(pd.crosstab(df[col], df["fraud_flag"]))
        rows.append({"feature": col, "test": "chi-square / Cramer's V", "effect_size": v, "p_value": p})
    for col in ["amount", "avg_customer_amount", "tx_count_last_24h", "failed_auth_attempts", "distance_from_home_km", "account_age_days"]:
        a, b = df.loc[df.fraud_flag == 1, col], df.loc[df.fraud_flag == 0, col]
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        auc_like = u / (len(a) * len(b))
        rows.append({"feature": col, "test": "Mann-Whitney U (effect = |P(fraud>legit) - 0.5| x 2)", "effect_size": abs(auc_like - 0.5) * 2, "p_value": p})
    res = pd.DataFrame(rows).sort_values("effect_size", ascending=False)
    res.to_csv(CHART_DIR / "stat_tests_summary.csv", index=False)
    log(res.assign(effect_size=res.effect_size.round(3), p_value=res.p_value.map(lambda x: f"{x:.2e}")).to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 5))
    r = res.sort_values("effect_size")
    ax.barh(r["feature"], r["effect_size"], color=[C_ACCENT if "chi" in t else C_LEGIT for t in r["test"]])
    ax.set_xlabel("Effect size (0 = no association, 1 = perfect)")
    ax.set_title("Feature association with fraud\\n(orange = categorical Cramer's V, blue = numeric rank effect)", fontweight="bold")
    save_fig("13_feature_effect_sizes")

run_stat_tests(df)
""")

md("## 6. Feature engineering")
code("""
HIGH_RISK_MCC = {"Electronics", "Travel", "Betting/Gaming", "Crypto/Forex"}

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    log("\\n" + "=" * 70)
    log("5. FEATURE ENGINEERING")
    log("=" * 70)
    d = df.sort_values(["customer_id", "transaction_datetime"]).reset_index(drop=True)
    ts = ((d["transaction_datetime"] - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")).to_numpy()
    cust = d["customer_id"].to_numpy()
    n = len(d)
    cnt_1h = np.zeros(n, dtype=np.int32)
    cnt_6h = np.zeros(n, dtype=np.int32)
    cnt_7d = np.zeros(n, dtype=np.int32)
    sum_1h = np.zeros(n)
    since_last = np.full(n, np.nan)
    amt = d["amount"].to_numpy()

    bounds = np.flatnonzero(np.r_[True, cust[1:] != cust[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        t = ts[a:b]
        idx = np.arange(b - a)
        for w, arr in ((3600, cnt_1h), (6 * 3600, cnt_6h), (7 * 86400, cnt_7d)):
            left = np.searchsorted(t, t - w, side="left")
            arr[a:b] = idx - left
        csum = np.r_[0.0, np.cumsum(amt[a:b])]
        left1 = np.searchsorted(t, t - 3600, side="left")
        sum_1h[a:b] = csum[idx] - csum[left1]
        if b - a > 1:
            since_last[a + 1:b] = np.diff(t)

    d["tx_count_last_1h"] = cnt_1h
    d["tx_count_last_6h"] = cnt_6h
    d["tx_count_last_7d"] = cnt_7d
    d["amount_last_1h"] = sum_1h
    d["secs_since_last_tx"] = since_last
    d["is_first_tx"] = (d["avg_customer_amount"] == 0).astype(int)
    d["amount_ratio"] = np.where(d["avg_customer_amount"] > 0, d["amount"] / d["avg_customer_amount"], np.nan)
    d["log_amount"] = np.log1p(d["amount"])
    d["is_night"] = d["hour"].between(0, 4).astype(int)
    d["is_weekend"] = (d["dow"] >= 5).astype(int)
    day = d["transaction_datetime"].dt.day
    d["is_month_end_window"] = ((day >= 25) | (day <= 3)).astype(int)
    d["is_high_risk_mcc"] = d["merchant_category"].isin(HIGH_RISK_MCC).astype(int)
    d["new_account_30d"] = (d["account_age_days"] < 30).astype(int)
    d["new_location_for_customer"] = (d.groupby(["customer_id", "location"]).cumcount() == 0).astype(int)
    d["new_location_for_customer"] = np.where(d["is_first_tx"] == 1, 0, d["new_location_for_customer"])
    d["auth_x_newdevice"] = d["failed_auth_attempts"] * d["is_new_device"]
    d["log_distance"] = np.log1p(d["distance_from_home_km"])
    log("Engineered 16 leak-free behavioural features.")
    return d.sort_values("transaction_datetime").reset_index(drop=True)

feats = engineer_features(df)
""")

md("## 7. Modelling and evaluation")
code("""
CAT_FEATURES = ["transaction_type", "channel", "merchant_category", "device_type"]
NUM_FEATURES = [
    "account_age_days", "is_new_device", "is_international", "distance_from_home_km",
    "avg_customer_amount", "tx_count_last_24h", "failed_auth_attempts", "card_present",
    "hour", "tx_count_last_1h", "tx_count_last_6h", "tx_count_last_7d", "amount_last_1h",
    "secs_since_last_tx", "is_first_tx", "amount_ratio", "log_amount", "amount", "is_night",
    "is_weekend", "is_month_end_window", "is_high_risk_mcc", "new_account_30d",
    "new_location_for_customer", "auth_x_newdevice", "log_distance",
]
FEATURES = CAT_FEATURES + NUM_FEATURES

def make_preprocessor(scale: bool) -> ColumnTransformer:
    num_steps = [("scale", StandardScaler())] if scale else []
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
        ("num", Pipeline(num_steps) if num_steps else "passthrough", NUM_FEATURES),
    ])

def recall_at_alert_rate(y: np.ndarray, score: np.ndarray, rate: float) -> tuple[float, float]:
    k = max(1, int(round(len(y) * rate)))
    top = np.argsort(-score)[:k]
    tp = y[top].sum()
    return float(tp / y.sum()), float(tp / k)

def run_modelling(d: pd.DataFrame) -> dict:
    log("\\n" + "=" * 70)
    log("6. MODELLING & EVALUATION (time-based split)")
    log("=" * 70)
    train = d[d["transaction_datetime"] < TRAIN_END].copy()
    test = d[d["transaction_datetime"] >= TRAIN_END].copy()
    log(f"Train: {len(train):,} rows, fraud {train.fraud_flag.mean():.2%} | Test: {len(test):,} rows, fraud {test.fraud_flag.mean():.2%} ({int(test.fraud_flag.sum())} fraud tx)")

    X_tr, y_tr = train[FEATURES], train["fraud_flag"].to_numpy()
    X_te, y_te = test[FEATURES], test["fraud_flag"].to_numpy()

    lr = Pipeline([("prep", make_preprocessor(scale=True)), ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED))])
    Xl_tr, Xl_te = X_tr.copy(), X_te.copy()
    for c in ["amount_ratio", "secs_since_last_tx"]:
        med = Xl_tr[c].median()
        Xl_tr[c] = Xl_tr[c].fillna(med)
        Xl_te[c] = Xl_te[c].fillna(med)
    lr.fit(Xl_tr, y_tr)
    p_lr = lr.predict_proba(Xl_te)[:, 1]

    hgb_base = Pipeline([("prep", make_preprocessor(scale=False)), ("clf", HistGradientBoostingClassifier(max_depth=6, learning_rate=0.06, l2_regularization=1.0, random_state=SEED))])
    hgb = CalibratedClassifierCV(hgb_base, method="isotonic", cv=3)
    hgb.fit(X_tr, y_tr)
    p_hgb = hgb.predict_proba(X_te)[:, 1]

    rule = (
        (test["failed_auth_attempts"] >= 2).astype(int) * 2
        + test["is_new_device"] * 2
        + test["is_international"] * 2
        + (test["amount_ratio"].fillna(1) > 3).astype(int) * 2
        + (test["tx_count_last_1h"] >= 3).astype(int) * 2
        + test["new_account_30d"]
        + (test["distance_from_home_km"] > 300).astype(int)
        + test["is_high_risk_mcc"]
        + test["is_night"]
    ).to_numpy().astype(float)
    rule = rule + np.random.default_rng(SEED).uniform(0, 0.01, len(rule))

    models = {"Rule-based score": rule, "Logistic regression": p_lr, "HistGradientBoosting (calibrated)": p_hgb}
    rows = []
    for name, s in models.items():
        row = {"model": name, "ROC-AUC": roc_auc_score(y_te, s), "PR-AUC": average_precision_score(y_te, s)}
        for r in ALERT_RATES:
            rec, prec = recall_at_alert_rate(y_te, s, r)
            row[f"recall@{r:.1%}"] = rec
            row[f"precision@{r:.1%}"] = prec
        rows.append(row)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(CHART_DIR / "model_metrics.csv", index=False)
    log(metrics.round(4).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for (name, s), col in zip(models.items(), ["gray", C_LEGIT, C_FRAUD]):
        fpr, tpr, _ = roc_curve(y_te, s)
        axes[0].plot(fpr, tpr, color=col, lw=2, label=f"{name} (AUC {roc_auc_score(y_te, s):.3f})")
        pr, rc, _ = precision_recall_curve(y_te, s)
        axes[1].plot(rc, pr, color=col, lw=2, label=f"{name} (AP {average_precision_score(y_te, s):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC curve (test set)", fontweight="bold")
    axes[0].legend(fontsize=8)
    axes[1].axhline(y_te.mean(), color="k", ls="--", lw=1)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall curve (test set)", fontweight="bold")
    axes[1].legend(fontsize=8)
    save_fig("14_roc_pr_curves")

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, s, col in (("Logistic regression", p_lr, C_LEGIT), ("HistGB (calibrated)", p_hgb, C_FRAUD)):
        frac, mean_pred = calibration_curve(y_te, s, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac, marker="o", color=col, label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed fraud frequency")
    ax.set_title("Calibration (reliability) curve", fontweight="bold")
    ax.legend()
    save_fig("15_calibration_curve")

    order = np.argsort(-p_hgb)
    cum_fraud = np.cumsum(y_te[order]) / y_te.sum()
    cum_val = np.cumsum((test["amount"].to_numpy() * y_te)[order]) / (test["amount"].to_numpy() * y_te).sum()
    pct = np.arange(1, len(y_te) + 1) / len(y_te) * 100
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(pct, cum_fraud * 100, color=C_FRAUD, lw=2, label="Fraud count captured")
    axes[0].plot(pct, cum_val * 100, color=C_ACCENT, lw=2, label="Fraud value captured")
    axes[0].plot([0, 100], [0, 100], "k--", lw=1, label="Random")
    axes[0].set_xlim(0, 20)
    axes[0].set_ylim(0, 102)
    axes[0].set_xlabel("% of transactions alerted (highest score first)")
    axes[0].set_ylabel("% of fraud captured")
    axes[0].set_title("Cumulative gains (HistGB)", fontweight="bold")
    axes[0].legend()
    axes[1].plot(pct, cum_fraud / (pct / 100), color=C_LEGIT, lw=2)
    axes[1].set_xlim(0, 20)
    axes[1].set_xlabel("% of transactions alerted")
    axes[1].set_ylabel("Lift vs random")
    axes[1].set_title("Lift curve (HistGB)", fontweight="bold")
    save_fig("16_gains_and_lift")

    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(0, 1, 41)
    ax.hist(p_hgb[y_te == 0], bins=bins, density=True, alpha=0.6, color=C_LEGIT, label="Legitimate")
    ax.hist(p_hgb[y_te == 1], bins=bins, density=True, alpha=0.6, color=C_FRAUD, label="Fraud")
    ax.set_yscale("log")
    ax.set_xlabel("Calibrated fraud probability")
    ax.set_ylabel("Density (log)")
    ax.set_title("Score distribution by class", fontweight="bold")
    ax.legend()
    save_fig("17_score_distribution")

    amounts = test["amount"].to_numpy()
    thresholds = np.unique(np.quantile(p_hgb, np.linspace(0.80, 0.9995, 250)))
    costs, alerts_n, caught = [], [], []
    for t in thresholds:
        flag = p_hgb >= t
        missed_value = amounts[(~flag) & (y_te == 1)].sum()
        costs.append(missed_value + flag.sum() * COST_PER_ALERT_KES)
        alerts_n.append(flag.mean())
        caught.append(amounts[flag & (y_te == 1)].sum() / amounts[y_te == 1].sum())
    costs = np.array(costs)
    best = int(np.argmin(costs))
    best_t = float(thresholds[best])

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(np.array(alerts_n) * 100, costs / 1e6, color=C_FRAUD, lw=2)
    ax.axvline(alerts_n[best] * 100, color="black", ls="--", lw=1)
    ax.set_xlabel("Alert rate (%)")
    ax.set_ylabel("Total cost (KES million)")
    ax.set_title(
        f"Cost curve: missed fraud value + KES {COST_PER_ALERT_KES:,.0f} per alert\\n"
        f"Best threshold = {best_t:.3f} -> alert rate {alerts_n[best]:.2%}, fraud value captured {caught[best]:.1%}",
        fontweight="bold",
    )
    save_fig("18_cost_curve_threshold")
    log(f"\\nCost-optimal threshold: {best_t:.4f} | alert rate {alerts_n[best]:.2%} | fraud value captured {caught[best]:.1%}")

    pred = (p_hgb >= best_t).astype(int)
    cm = confusion_matrix(y_te, pred)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=12, color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Pred legit", "Pred fraud"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Actual legit", "Actual fraud"])
    ax.set_title("Confusion matrix at cost-optimal threshold", fontweight="bold")
    ax.grid(False)
    save_fig("19_confusion_matrix")
    tn, fp, fn, tp = cm.ravel()
    log(f"Confusion matrix: TN={tn:,} FP={fp:,} FN={fn:,} TP={tp:,} | precision {tp/(tp+fp):.2%} | recall {tp/(tp+fn):.2%}")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for (name, s), col in zip(models.items(), ["gray", C_LEGIT, C_FRAUD]):
        o = np.argsort(-s)
        v = np.cumsum((amounts * y_te)[o]) / (amounts * y_te).sum() * 100
        ax.plot(np.arange(1, len(s) + 1) / len(s) * 100, v, color=col, lw=2, label=name)
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 102)
    ax.set_xlabel("Alert rate (%)")
    ax.set_ylabel("Fraud value captured (%)")
    ax.set_title("Fraud value captured vs alert rate: rules vs models", fontweight="bold")
    ax.legend()
    save_fig("20_value_captured_vs_alert_rate")

    return {"model": hgb, "test": test.assign(score=p_hgb), "threshold": best_t, "X_te": X_te, "y_te": y_te}

res = run_modelling(feats)
""")

md("## 8. Explainability")
code("""
def reason_codes(row: pd.Series) -> str:
    codes = []
    if row["failed_auth_attempts"] >= 2:
        codes.append(f"{int(row['failed_auth_attempts'])} failed auth attempts")
    if row["is_new_device"] == 1:
        codes.append("new device")
    if row["is_international"] == 1:
        codes.append("international location")
    if pd.notna(row["amount_ratio"]) and row["amount_ratio"] >= 3:
        codes.append(f"amount {row['amount_ratio']:.1f}x customer average")
    if row["tx_count_last_1h"] >= 3:
        codes.append(f"{int(row['tx_count_last_1h'])} tx in last hour")
    if row["new_account_30d"] == 1:
        codes.append("account under 30 days old")
    if row["distance_from_home_km"] > 300:
        codes.append(f"{row['distance_from_home_km']:.0f} km from home")
    if row["is_high_risk_mcc"] == 1:
        codes.append(f"high-risk merchant ({row['merchant_category']})")
    if row["is_night"] == 1:
        codes.append("night-time")
    return "; ".join(codes[:5]) if codes else "model pattern (no single dominant rule)"

def run_explainability(res: dict) -> None:
    log("\\n" + "=" * 70)
    log("7. EXPLAINABILITY")
    log("=" * 70)
    test, model = res["test"], res["model"]
    X_te, y_te = res["X_te"], res["y_te"]

    rng = np.random.default_rng(SEED)
    pos = np.flatnonzero(y_te == 1)
    neg = rng.choice(np.flatnonzero(y_te == 0), size=min(12_000, int((y_te == 0).sum())), replace=False)
    idx = np.r_[pos, neg]
    pi = permutation_importance(model, X_te.iloc[idx], y_te[idx], scoring="average_precision", n_repeats=4, random_state=SEED, n_jobs=1)
    imp = pd.DataFrame({"feature": FEATURES, "importance": pi.importances_mean, "std": pi.importances_std}).sort_values("importance", ascending=False)
    imp.to_csv(CHART_DIR / "permutation_importance.csv", index=False)

    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["feature"], top["importance"], xerr=np.maximum(0.0, top["std"]), color=C_LEGIT)
    ax.set_xlabel("Drop in PR-AUC when feature is shuffled")
    ax.set_title("Permutation importance (top 15, test set)", fontweight="bold")
    save_fig("21_permutation_importance")
    log("Top features: " + ", ".join(imp.head(8)["feature"]))

    t = res["threshold"]
    fr = test[test.fraud_flag == 1].copy()
    typ = fr.groupby("fraud_typology").apply(
        lambda g: pd.Series({
            "fraud_tx": len(g),
            "caught": int((g["score"] >= t).sum()),
            "recall": (g["score"] >= t).mean(),
            "value_caught_pct": g.loc[g["score"] >= t, "amount"].sum() / g["amount"].sum(),
        })
    ).sort_values("recall")
    typ.to_csv(CHART_DIR / "recall_by_typology.csv")
    log("\\nRecall by fraud typology at the chosen threshold:")
    log(typ.round(3).to_string())

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(typ.index, typ["recall"] * 100, color=C_FRAUD)
    for i, (_, r) in enumerate(typ.iterrows()):
        ax.text(r["recall"] * 100 + 0.8, i, f"{r['recall']:.0%} (n={int(r['fraud_tx'])})", va="center", fontsize=8)
    ax.set_xlim(0, 118)
    ax.set_xlabel("Recall at chosen threshold (%)")
    ax.set_title("Which fraud schemes does the model catch?", fontweight="bold")
    save_fig("23_recall_by_typology")

    alerts = test[test["score"] >= t].sort_values("score", ascending=False).head(300).copy()
    alerts["reason_codes"] = alerts.apply(reason_codes, axis=1)
    cols = ["transaction_id", "customer_id", "transaction_datetime", "channel", "location", "amount", "score", "fraud_flag", "reason_codes"]
    alerts[cols].to_csv(CHART_DIR / "top_alerts_with_reason_codes.csv", index=False)
    log("\\nSample alert reason codes:")
    for _, r in alerts.head(3).iterrows():
        log(f"  {r['transaction_id']} | KES {r['amount']:,.0f} | score {r['score']:.3f} | {r['reason_codes']}")

run_explainability(res)
""")

md("## 9. Geographic fairness check")
code("""
def run_fairness(res: dict) -> None:
    log("\\n" + "=" * 70)
    log("8. GEOGRAPHIC DISPARATE-IMPACT CHECK")
    log("=" * 70)
    test, t = res["test"].copy(), res["threshold"]
    test["alert"] = (test["score"] >= t).astype(int)

    locs_path = DATA_DIR / "locations_dim.csv"
    if locs_path.exists():
        loc = pd.read_csv(locs_path)[["location_name", "region"]].rename(columns={"location_name": "location"})
        test = test.merge(loc, on="location", how="left")
    else:
        test["region"] = test["location"]

    def table(group_col: str) -> pd.DataFrame:
        g = test.groupby(group_col)
        out = pd.DataFrame({
            "n": g.size(),
            "alert_rate": g["alert"].mean(),
            "fraud_rate": g["fraud_flag"].mean(),
            "false_positive_rate": g.apply(lambda x: ((x.alert == 1) & (x.fraud_flag == 0)).sum() / max(1, (x.fraud_flag == 0).sum())),
            "recall": g.apply(lambda x: ((x.alert == 1) & (x.fraud_flag == 1)).sum() / (x.fraud_flag == 1).sum() if (x.fraud_flag == 1).sum() > 0 else np.nan),
        })
        return out[out["n"] >= MIN_GROUP_N]

    by_loc = table("location")
    overall_fpr = ((test.alert == 1) & (test.fraud_flag == 0)).sum() / (test.fraud_flag == 0).sum()
    by_loc["fpr_ratio_vs_overall"] = by_loc["false_positive_rate"] / overall_fpr
    by_loc.sort_values("false_positive_rate", ascending=False).to_csv(CHART_DIR / "fairness_by_location.csv")
    table("region").to_csv(CHART_DIR / "fairness_by_region.csv")
    log(by_loc.sort_values("false_positive_rate", ascending=False).round(4).to_string())

    b = by_loc.sort_values("false_positive_rate")
    fig, axes = plt.subplots(1, 2, figsize=(12, max(4, 0.4 * len(b) + 1.5)))
    colors = [C_FRAUD if r > 1.25 else C_LEGIT for r in b["fpr_ratio_vs_overall"]]
    axes[0].barh(b.index, b["false_positive_rate"] * 100, color=colors)
    axes[0].set_xlabel("False positive rate (%)")
    axes[0].set_title("False positive rate by location\\n(red = >1.25x overall)", fontweight="bold")
    axes[1].barh(b.index, b["alert_rate"] * 100, color=C_ACCENT)
    axes[1].set_xlabel("Alert rate (%)")
    axes[1].set_title("Alert rate by location", fontweight="bold")
    axes[1].set_yticklabels([])
    save_fig("24_fairness_by_location")

run_fairness(res)
""")

md("## 10. Conclusions, limitations and next steps")
code("""
log("=" * 70)
log(f"DONE. {CHART_COUNT} charts and summary files saved to: {CHART_DIR}")
log("=" * 70)
(CHART_DIR / "analysis_summary.txt").write_text("\\n".join(SUMMARY_LINES), encoding="utf-8")
""")

nb["cells"] = cells
Path("notebooks").mkdir(parents=True, exist_ok=True)
nbf.write(nb, "notebooks/fraud_analysis_notebook.ipynb")
print("Wrote notebooks/fraud_analysis_notebook.ipynb; executing...")

subprocess.run(
    ["jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", "--ExecutePreprocessor.timeout=300", "notebooks/fraud_analysis_notebook.ipynb"],
    check=True,
)

# Export HTML report into docs/
Path("docs").mkdir(parents=True, exist_ok=True)
subprocess.run(
    ["jupyter", "nbconvert", "--to", "html", "--output-dir", "docs", "notebooks/fraud_analysis_notebook.ipynb"],
    check=True,
)

# Export Excel risk-scoring workbook into excel/
Path("excel").mkdir(parents=True, exist_ok=True)
with pd.ExcelWriter("excel/fraud_risk_scoring_workbook.xlsx", engine="openpyxl") as writer:
    pd.read_csv("charts/model_metrics.csv").to_excel(writer, sheet_name="Model_Metrics", index=False)
    pd.read_csv("charts/top_alerts_with_reason_codes.csv").to_excel(writer, sheet_name="Top_Alerts_STR", index=False)
    pd.read_csv("charts/recall_by_typology.csv").to_excel(writer, sheet_name="Typology_Recall", index=False)
    pd.read_csv("charts/fairness_by_location.csv").to_excel(writer, sheet_name="Fairness_Audit", index=False)
    pd.read_csv("charts/stat_tests_summary.csv").to_excel(writer, sheet_name="Stat_Tests", index=False)

# Export Case Study summary PDF into docs/ using key generated charts
key_charts = [
    ("Step 1 · Data Hygiene: Cleaning Messy Banking Extracts", "charts/02_data_cleaning_before_after.png"),
    ("Step 2 · Exploratory Insights: Channel Risk & Costliest Typologies", "charts/01_fraud_rate_by_channel.png"),
    ("Step 2 · Fraud Count vs. Value by Typology", "charts/11_typology_count_vs_value.png"),
    ("Step 3 · Out-of-Time ML: ROC & Precision-Recall Curves", "charts/14_roc_pr_curves.png"),
    ("Step 4 · Decision Economics: KES Cost-Optimal Threshold", "charts/18_cost_curve_threshold.png"),
    ("Step 4 · Confusion Matrix at Cost-Optimal Threshold", "charts/19_confusion_matrix.png"),
    ("Step 5 · Explainability: Permutation Importance", "charts/21_permutation_importance.png"),
    ("Step 6 · Audit & Fairness: Typology Recall & Location FPR", "charts/24_fairness_by_location.png"),
]
with PdfPages("docs/Fraud_Analytics_Case_Study.pdf") as pdf:
    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.axis("off")
    ax.text(0.05, 0.78, "Fraud Detection & Transaction Monitoring Analytics", fontsize=22, fontweight="bold", color="#1B2A4A")
    ax.text(0.05, 0.67, "Kenyan Retail Banking | Synthetic Data | End-to-End Python Pipeline", fontsize=13, color="#4C78A8")
    ax.text(0.05, 0.48, "Built under CBK Prudential Guidelines, POCAMLA, FRC STR & KDPA (2019) Section 35\n100,000 synthetic KES transactions | 24 charts | Calibrated HistGB | Cost-optimal thresholding", fontsize=11, color="#333333")
    ax.text(0.05, 0.18, "Author: Moturi Samwel Mauti, CFE | Nairobi, Kenya", fontsize=11, fontweight="bold", color="#1B2A4A")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    for title, path in key_charts:
        fig, ax = plt.subplots(figsize=(11, 6.5))
        ax.imshow(mpimg.imread(path))
        ax.axis("off")
        ax.set_title(title, fontsize=14, fontweight="bold", pad=12, color="#1B2A4A")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

print("All artifacts generated in charts/, docs/, excel/, notebooks/, powerbi/, data/.")
