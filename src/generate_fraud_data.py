from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
OUT_DIR = Path("data")
OUT_DIR.mkdir(parents=True, exist_ok=True)
PBI_DIR = Path("powerbi")
PBI_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    rng = np.random.default_rng(SEED)

    # Locations dimension (12 Kenyan towns + 7 international hubs)
    kenyan_locs = [
        ("Nairobi", "Nairobi Metro", 0.38),
        ("Mombasa", "Coast", 0.14),
        ("Kisumu", "Nyanza", 0.11),
        ("Nakuru", "Rift Valley", 0.095),
        ("Eldoret", "Rift Valley", 0.07),
        ("Thika", "Central", 0.06),
        ("Nyeri", "Central", 0.047),
        ("Machakos", "Eastern", 0.039),
        ("Naivasha", "Rift Valley", 0.031),
        ("Malindi", "Coast", 0.026),
        ("Garissa", "North Eastern", 0.025),
        ("Kitale", "Rift Valley", 0.017),
    ]
    k_names = [x[0] for x in kenyan_locs]
    k_probs = np.array([x[2] for x in kenyan_locs])
    k_probs = k_probs / k_probs.sum()

    intl_locs = [
        ("London", "Europe", 0.25),
        ("Dubai", "Middle East", 0.21),
        ("Johannesburg", "Southern Africa", 0.16),
        ("Lagos", "West Africa", 0.15),
        ("New York", "North America", 0.10),
        ("Mumbai", "South Asia", 0.07),
        ("Kampala", "East Africa", 0.06),
    ]
    i_names = [x[0] for x in intl_locs]
    i_probs = np.array([x[2] for x in intl_locs])
    i_probs = i_probs / i_probs.sum()

    locs_dim = pd.DataFrame(
        [(n, r, "Kenya", 0) for n, r, _ in kenyan_locs]
        + [(n, r, "International", 1) for n, r, _ in intl_locs],
        columns=["location_name", "region", "country", "is_international_hub"],
    )
    locs_dim.to_csv(OUT_DIR / "locations_dim.csv", index=False)

    # Customers (7,980 customers)
    n_customers = 7_980
    cust_ids = np.array([f"CUST_{i:05d}" for i in range(1, n_customers + 1)])
    cust_home = rng.choice(k_names, size=n_customers, p=k_probs)
    cust_base_amt = rng.lognormal(mean=6.9, sigma=0.75, size=n_customers).clip(150, 25_000)
    cust_age_end = rng.integers(5, 2200, size=n_customers)

    # 100,000 rows: 90,766 before 2026-09-01, 9,234 from 2026-09-01 to 2026-11-30
    n_train, n_test = 90_766, 9_234
    n_total = n_train + n_test

    # Exponentially weighted timestamps over 2015-12-19 .. 2026-08-31 for train
    t0 = pd.Timestamp("2015-12-19 00:00:00").value // 10**9
    t_split = pd.Timestamp("2026-09-01 00:00:00").value // 10**9
    t_end = pd.Timestamp("2026-11-30 23:59:59").value // 10**9

    u_tr = rng.beta(4.5, 1.0, size=n_train)
    ts_tr = np.sort((t0 + u_tr * (t_split - t0 - 1)).astype(np.int64))
    ts_tr[0] = pd.Timestamp("2015-12-19 11:48:20").value // 10**9

    ts_te = np.sort(rng.integers(t_split, t_end, size=n_test, dtype=np.int64))
    ts_all = np.concatenate([ts_tr, ts_te])
    dt_all = pd.to_datetime(ts_all, unit="s")

    # Assign customers and baseline legitimate attributes
    c_idx = rng.integers(0, n_customers, size=n_total)
    channels = ["Mobile App", "USSD", "POS", "Internet Banking", "ATM", "Card Not Present"]
    ch_probs = [0.365, 0.195, 0.146, 0.110, 0.098, 0.086]
    channel = rng.choice(channels, size=n_total, p=ch_probs)

    ch_to_type = {
        "Mobile App": ("Mobile money transfer", 0.70, "Bill payment"),
        "USSD": ("Mobile money transfer", 0.75, "Bill payment"),
        "POS": ("POS purchase", 1.0, "POS purchase"),
        "Internet Banking": ("Bank transfer", 0.85, "Bill payment"),
        "ATM": ("ATM withdrawal", 1.0, "ATM withdrawal"),
        "Card Not Present": ("E-commerce", 1.0, "E-commerce"),
    }
    tx_type = np.empty(n_total, dtype=object)
    for ch, (t1, p1, t2) in ch_to_type.items():
        m = channel == ch
        pick = rng.random(m.sum()) < p1
        tx_type[m] = np.where(pick, t1, t2)

    mccs = [
        "P2P/Transfer", "Utilities", "Betting/Gaming", "Groceries", "Retail/Apparel",
        "ATM Cash", "Electronics", "Crypto/Forex", "Fuel", "Dining/Hospitality",
        "Travel", "Healthcare",
    ]
    mcc_probs = np.array([0.34, 0.24, 0.074, 0.059, 0.047, 0.098, 0.032, 0.032, 0.027, 0.023, 0.014, 0.014])
    mcc_probs /= mcc_probs.sum()
    merchant_category = rng.choice(mccs, size=n_total, p=mcc_probs)
    merchant_category[channel == "ATM"] = "ATM Cash"

    dev_map = {
        "Mobile App": "Android",
        "USSD": "Feature Phone",
        "POS": "POS Terminal",
        "Internet Banking": "Web Browser",
        "ATM": "ATM Terminal",
        "Card Not Present": "Web Browser",
    }
    device_type = np.array([dev_map[c] for c in channel], dtype=object)
    ios_mask = (channel == "Mobile App") & (rng.random(n_total) < 0.28)
    device_type[ios_mask] = "iOS"

    location = cust_home[c_idx].copy()
    is_international = (rng.random(n_total) < 0.004).astype(int)
    location[is_international == 1] = rng.choice(i_names, size=is_international.sum(), p=i_probs)

    avg_customer_amount = np.round(cust_base_amt[c_idx] * rng.uniform(0.85, 1.15, size=n_total), 2)
    first_seen_mask = np.zeros(n_total, dtype=bool)
    seen = set()
    for i, cid in enumerate(c_idx):
        if cid not in seen:
            seen.add(cid)
            first_seen_mask[i] = True
    avg_customer_amount[first_seen_mask] = 0.0

    amount = np.round(
        np.where(avg_customer_amount > 0, avg_customer_amount, cust_base_amt[c_idx])
        * rng.lognormal(mean=-0.15, sigma=0.65, size=n_total),
        2,
    ).clip(50, 120_000)

    distance_from_home_km = np.round(
        np.where(is_international == 1, rng.uniform(1200, 9500, size=n_total), rng.exponential(5.5, size=n_total)),
        1,
    )
    account_age_days = np.maximum(1, cust_age_end[c_idx] - ((t_end - ts_all) // 86400)).astype(int)
    is_new_device = (rng.random(n_total) < 0.03).astype(int)
    tx_count_last_24h = rng.poisson(0.35, size=n_total).clip(0, 6)
    failed_auth_attempts = rng.choice([0, 1, 2, 3], size=n_total, p=[0.91, 0.075, 0.012, 0.003])
    card_present = np.isin(channel, ["ATM", "POS"]).astype(int)

    fraud_flag = np.zeros(n_total, dtype=int)
    fraud_typology = np.full(n_total, "None", dtype=object)

    # Plant 2,000 fraud cases: 1,628 in train + 372 in test
    fraud_tr_idx = rng.choice(np.arange(n_train), size=1_628, replace=False)
    fraud_te_idx = rng.choice(np.arange(n_train, n_total), size=372, replace=False)
    fraud_idx = np.concatenate([fraud_tr_idx, fraud_te_idx])
    fraud_flag[fraud_idx] = 1

    typologies = [
        "Mule / Syndicate",
        "Account Takeover",
        "CNP E-commerce Fraud",
        "Card Skimming (ATM/POS)",
        "Impossible Travel",
        "Card Testing / Velocity",
    ]
    typo_probs = [0.15, 0.20, 0.225, 0.13, 0.12, 0.175]
    assigned_typos = rng.choice(typologies, size=len(fraud_idx), p=typo_probs)
    fraud_typology[fraud_idx] = assigned_typos

    # Apply realistic typology signatures
    for idx, typo in zip(fraud_idx, assigned_typos):
        base = cust_base_amt[c_idx[idx]]
        if typo == "Mule / Syndicate":
            channel[idx] = rng.choice(["Internet Banking", "Mobile App"])
            tx_type[idx] = "Bank transfer" if channel[idx] == "Internet Banking" else "Mobile money transfer"
            merchant_category[idx] = rng.choice(["Crypto/Forex", "P2P/Transfer"])
            account_age_days[idx] = int(rng.integers(2, 28))
            amount[idx] = round(float(rng.uniform(45_000, 260_000)), 2)
            tx_count_last_24h[idx] = int(rng.integers(3, 8))
            distance_from_home_km[idx] = round(float(rng.uniform(25, 350)), 1)
        elif typo == "Account Takeover":
            channel[idx] = rng.choice(["Mobile App", "Internet Banking"])
            tx_type[idx] = "Mobile money transfer" if channel[idx] == "Mobile App" else "Bank transfer"
            merchant_category[idx] = rng.choice(["Crypto/Forex", "Electronics", "P2P/Transfer"])
            is_new_device[idx] = 1
            failed_auth_attempts[idx] = int(rng.choice([2, 3, 4], p=[0.45, 0.35, 0.20]))
            amount[idx] = round(float(base * rng.uniform(3.5, 14.0)), 2)
            distance_from_home_km[idx] = round(float(rng.uniform(40, 600)), 1)
        elif typo == "CNP E-commerce Fraud":
            channel[idx] = "Card Not Present"
            tx_type[idx] = "E-commerce"
            merchant_category[idx] = rng.choice(["Crypto/Forex", "Travel", "Electronics", "Betting/Gaming"])
            card_present[idx] = 0
            is_international[idx] = int(rng.random() < 0.60)
            if is_international[idx]:
                location[idx] = rng.choice(i_names, p=i_probs)
                distance_from_home_km[idx] = round(float(rng.uniform(1800, 9500)), 1)
            else:
                distance_from_home_km[idx] = round(float(rng.uniform(35, 450)), 1)
            amount[idx] = round(float(base * rng.uniform(3.0, 12.0)), 2)
        elif typo == "Card Skimming (ATM/POS)":
            channel[idx] = rng.choice(["ATM", "POS"])
            tx_type[idx] = "ATM withdrawal" if channel[idx] == "ATM" else "POS purchase"
            merchant_category[idx] = "ATM Cash" if channel[idx] == "ATM" else rng.choice(["Retail/Apparel", "Electronics"])
            card_present[idx] = 1
            distance_from_home_km[idx] = round(float(rng.uniform(60, 750)), 1)
            amount[idx] = round(float(base * rng.uniform(2.5, 9.0)), 2)
        elif typo == "Impossible Travel":
            is_international[idx] = 1
            location[idx] = rng.choice(i_names, p=i_probs)
            channel[idx] = rng.choice(["Card Not Present", "POS", "ATM"])
            tx_type[idx] = ch_to_type[channel[idx]][0]
            merchant_category[idx] = rng.choice(["Travel", "Crypto/Forex", "Retail/Apparel"])
            distance_from_home_km[idx] = round(float(rng.uniform(2200, 11000)), 1)
            amount[idx] = round(float(base * rng.uniform(3.0, 11.0)), 2)
        elif typo == "Card Testing / Velocity":
            channel[idx] = rng.choice(["Card Not Present", "Mobile App"])
            tx_type[idx] = "E-commerce" if channel[idx] == "Card Not Present" else "Mobile money transfer"
            merchant_category[idx] = rng.choice(["Betting/Gaming", "Electronics", "Crypto/Forex"])
            tx_count_last_24h[idx] = int(rng.integers(4, 10))
            failed_auth_attempts[idx] = int(rng.choice([1, 2, 3]))
            amount[idx] = round(float(rng.uniform(120, 4_500)), 2)
            distance_from_home_km[idx] = round(float(rng.uniform(15, 250)), 1)

    df = pd.DataFrame(
        {
            "transaction_id": [f"TXN_{i:07d}" for i in range(1, n_total + 1)],
            "customer_id": cust_ids[c_idx],
            "transaction_datetime": dt_all,
            "amount": amount,
            "transaction_type": tx_type,
            "channel": channel,
            "merchant_category": merchant_category,
            "location": location,
            "device_type": device_type,
            "account_age_days": account_age_days,
            "is_new_device": is_new_device,
            "is_international": is_international,
            "distance_from_home_km": distance_from_home_km,
            "avg_customer_amount": avg_customer_amount,
            "tx_count_last_24h": tx_count_last_24h,
            "failed_auth_attempts": failed_auth_attempts,
            "card_present": card_present,
            "fraud_flag": fraud_flag,
            "fraud_typology": fraud_typology,
        }
    )

    df.to_csv(OUT_DIR / "transactions_clean.csv", index=False)

    # Create transactions_dirty.csv with exact 1,839 injected issues
    dirty = df.copy()
    used = np.zeros(len(dirty), dtype=bool)

    def pick_clean(k: int) -> np.ndarray:
        avail = np.flatnonzero(~used)
        chosen = rng.choice(avail, size=k, replace=False)
        used[chosen] = True
        return chosen

    dirty.loc[pick_clean(125), "amount"] = np.nan
    dirty.loc[pick_clean(125), "location"] = np.nan
    dirty.loc[pick_clean(125), "device_type"] = np.nan

    neg_idx = pick_clean(187)
    dirty.loc[neg_idx, "amount"] = -dirty.loc[neg_idx, "amount"].abs()

    spike_idx = pick_clean(311)
    med = dirty.loc[dirty["amount"] > 0].groupby("customer_id")["amount"].median()
    dirty.loc[spike_idx, "amount"] = np.maximum(
        dirty.loc[spike_idx, "customer_id"].map(med).fillna(2000) * 65.0,
        75_000.0,
    )

    ch_idx = pick_clean(216)
    dirty.loc[ch_idx, "channel"] = dirty.loc[ch_idx, "channel"].str.lower() + " "

    loc_idx = pick_clean(375)
    dirty.loc[loc_idx, "location"] = " " + dirty.loc[loc_idx, "location"].str.upper() + " "

    dup_rows = dirty.iloc[pick_clean(375)].copy()
    dirty = pd.concat([dirty, dup_rows], ignore_index=True)
    dirty.to_csv(OUT_DIR / "transactions_dirty.csv", index=False)

    # Export 4-table Power BI star schema CSVs
    df.to_csv(PBI_DIR / "fact_transactions.csv", index=False)
    dim_cust = pd.DataFrame(
        {"customer_id": cust_ids, "home_location": cust_home, "baseline_avg_amount": np.round(cust_base_amt, 2)}
    )
    dim_cust.to_csv(PBI_DIR / "dim_customers.csv", index=False)
    locs_dim.to_csv(PBI_DIR / "dim_locations.csv", index=False)
    dates = pd.DataFrame({"date": pd.to_datetime(df["transaction_datetime"].dt.date.unique())}).sort_values("date")
    dates["year"] = dates["date"].dt.year
    dates["month"] = dates["date"].dt.to_period("M").astype(str)
    dates["day_of_week"] = dates["date"].dt.day_name()
    dates.to_csv(PBI_DIR / "dim_date.csv", index=False)

    print(
        f"Generated clean ({len(df):,} rows), dirty ({len(dirty):,} rows), "
        f"locations_dim.csv, and 4-table Power BI star schema in {PBI_DIR}/"
    )


if __name__ == "__main__":
    main()
