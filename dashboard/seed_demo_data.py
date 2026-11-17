"""Fills MongoDB with FAKE demo data for all dashboard collections.

Use it to build and test dashboard pages before the Spark jobs are ready.
Field names follow the data contract in docs/TASKS.md.

Run (with Docker running):
    docker compose exec dashboard python seed_demo_data.py

The real Spark jobs overwrite these collections, so no cleanup is needed.
Never show demo numbers in the report or the video.

How it works: every function below builds one or two pandas DataFrames
with the same columns as the real Spark output. main() writes them to MongoDB.
The numbers are random, but shaped to look realistic (growth over time,
more shopping in December, more fraud online), so the charts look sensible.
"""
import os

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- settings
YEARS = range(2010, 2020)   # 2010–2019, ten years of monthly data

# Share of transactions per payment channel (before online growth is added)
CHANNELS = {"Chip": 0.55, "Swipe": 0.33, "Online": 0.12}
# Fraud rate per channel: online fraud is about 10x more common than chip fraud
CHANNEL_FRAUD = {"Chip": 0.0006, "Swipe": 0.0004, "Online": 0.006}

STATES = ["CA", "TX", "NY", "FL", "WA", "IL", "OH", "GA", "PA", "NC", "ONLINE"]
# Merchant category codes, e.g. 5411 = grocery stores, 5812 = restaurants
MCCS = ["5411", "5812", "5541", "4829", "5912", "5311", "4121", "5732", "4511", "7011"]
# Customer features used for K-means segmentation (same names as in 03_segmentation.py)
FEATURES = ["n_tx", "avg_amount", "total_amount", "online_share",
            "n_categories", "n_merchants", "active_days"]

# Random number generator with a fixed seed (42):
# the "random" data is the same every time the script runs.
rng = np.random.default_rng(42)


# ---------------------------------------------------------------- builders
def kpi_monthly() -> pd.DataFrame:
    """One row per year and month -> collection kpi_monthly (Overview page)."""
    rows = []
    # i counts the months from 0 to 119, used for growth over time
    for i, (year, month) in enumerate((y, m) for y in YEARS for m in range(1, 13)):
        # Seasonal pattern: a sine wave over the year, plus extra shopping in December
        season = 1 + 0.12 * np.sin((month - 3) / 12 * 2 * np.pi) + (0.15 if month == 12 else 0)
        # About 150,000 transactions a month, growing about 3.5 % a year,
        # with seasonal changes and a little random noise (rng.normal(1, 0.03) = ±3 %)
        n = int(150_000 * (1 + 0.035 * i / 12) * season * rng.normal(1, 0.03))
        avg = round(float(rng.normal(43, 1.5)), 2)      # average amount around $43
        n_fraud = int(n * rng.normal(0.0012, 0.0002))   # about 0.12 % fraud
        rows.append({
            "year": year, "month": month, "n_transactions": n,
            "total_amount": round(n * avg, 2), "avg_amount": avg,
            # Number of active users grows from 1100 and stops at about 2000
            "active_users": int(min(2000, 1100 + 9 * i) * rng.normal(1, 0.02)),
            "n_fraud": n_fraud, "fraud_rate": n_fraud / n,
        })
    return pd.DataFrame(rows)


def kpi_channel(monthly: pd.DataFrame) -> pd.DataFrame:
    """One row per year and channel -> collection kpi_channel (Overview page).

    Built from the monthly totals, so the channels add up to the same yearly
    numbers as kpi_monthly.
    """
    rows = []
    for year, g in monthly.groupby("year"):
        n_year, amount_year = g.n_transactions.sum(), g.total_amount.sum()
        # Online grows 8 % per year relative to the other channels
        online_growth = 1 + 0.08 * (year - min(YEARS))
        shares = {c: s * (online_growth if c == "Online" else 1) for c, s in CHANNELS.items()}
        total = sum(shares.values())   # used to scale the shares back to 100 %
        for channel, share in shares.items():
            n = int(n_year * share / total)
            rows.append({
                "year": int(year), "channel": channel, "n_transactions": n,
                "total_amount": round(amount_year * share / total, 2),
                "n_fraud": int(n * CHANNEL_FRAUD[channel] * rng.normal(1, 0.1)),
            })
    return pd.DataFrame(rows)


def geo(monthly: pd.DataFrame, key: str, values: list) -> pd.DataFrame:
    """One row per year and state (or merchant category) -> geo_state / geo_mcc.

    key    = "state" or "mcc" (the name of the column)
    values = the list of states or merchant category codes
    """
    # Random weights that add up to 1: how big a share each state/category gets.
    # Picked once, so the same state is big or small in every year.
    weights = rng.dirichlet(np.ones(len(values)) * 2)
    rows = []
    for year, g in monthly.groupby("year"):
        for value, w in zip(values, weights):
            n = int(g.n_transactions.sum() * w)
            avg = round(float(rng.normal(43, 12)), 2)
            row = {"year": int(year), key: value, "n_transactions": n,
                   "total_amount": round(n * avg, 2),
                   "n_fraud": int(n * rng.normal(0.0012, 0.0004))}
            # The data contract has avg_amount in geo_mcc only, not in geo_state
            if key == "mcc":
                row["avg_amount"] = avg
            rows.append(row)
    return pd.DataFrame(rows)


def segments(n_users: int = 2000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fake K-means result -> user_segments (one row per user)
    and segment_profiles (one row per segment). Used by the Segments page."""
    # A typical customer ("centre") for each of the four segments.
    # Columns follow FEATURES: n_tx, avg_amount, total_amount, online_share,
    # n_categories, n_merchants, active_days.
    # total_amount is 0 here because it is calculated below.
    centers = np.array([
        [9000, 35, 0, 0.05, 25, 400, 3500],    # frequent in-store shoppers
        [2500, 90, 0, 0.10, 18, 150, 3000],    # occasional big spenders
        [6000, 40, 0, 0.45, 30, 600, 2800],    # online-heavy users
        [1200, 30, 0, 0.08, 10, 60, 1200],     # low-activity customers
    ])
    labels = rng.integers(0, len(centers), n_users)   # random segment for each user
    # Each user = their segment's centre, with ±15 % random variation per feature
    x = centers[labels] * rng.normal(1, 0.15, (n_users, len(FEATURES)))
    users = pd.DataFrame(x, columns=FEATURES)
    users["online_share"] = users.online_share.clip(0, 1)   # a share must be between 0 and 1
    users["total_amount"] = users.n_tx * users.avg_amount
    for col in ("n_tx", "n_categories", "n_merchants", "active_days"):
        users[col] = users[col].round().astype(int)          # counts are whole numbers
    users.insert(0, "segment", labels)
    users.insert(0, "user_id", [str(i) for i in range(n_users)])
    order = users.groupby("segment").total_amount.mean().sort_values(ascending=False).index
    users["segment"] = users.segment.map({old: new for new, old in enumerate(order)})
    # Average of every feature per segment, plus the number of users in it
    profiles = users.groupby("segment", as_index=False).agg(
        n_users=("user_id", "count"), **{f: (f, "mean") for f in FEATURES}).round(2)
    return users, profiles


def fraud() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fake fraud model result -> fraud_metrics (one row) and
    fraud_alerts (high-risk transactions). Used by the Fraud page."""
    # Made-up but realistic model scores for a rare-event problem
    metrics = pd.DataFrame([{"auc": 0.94, "pr_auc": 0.41, "precision": 0.38, "recall": 0.72,
                             "threshold": 0.5, "tp": 1210, "fp": 1974, "fn": 471}])
    n = 5000
    is_fraud = (rng.random(n) < 0.3).astype(int)   # 30 % of the alerts are real fraud
    alerts = pd.DataFrame({
        # Random time in 2018–2019 (the test period of the real model)
        "ts": pd.to_datetime("2018-01-01") + pd.to_timedelta(rng.integers(0, 730 * 24 * 60, n), unit="m"),
        "user_id": rng.integers(0, 2000, n).astype(str),
        "card_id": rng.integers(0, 5, n).astype(str),
        # Log-normal: most amounts are small, a few are very large (like real payments)
        "amount": np.round(rng.lognormal(4.5, 1.0, n), 2),
        "channel": rng.choice(list(CHANNELS), n, p=[0.2, 0.15, 0.65]),   # alerts are mostly online
        "mcc": rng.choice(MCCS, n),
        "state": rng.choice(STATES, n),
        "is_fraud": is_fraud,
        # Risk score from 0 to 1: real fraud gets +0.45, so it usually scores higher.
        # The model is good but not perfect, like a real one.
        "score": np.round(np.clip(rng.beta(2, 5, n) + 0.45 * is_fraud, 0, 1), 4),
    })
    return metrics, alerts


def build_all() -> dict[str, pd.DataFrame]:
    """All demo collections as {collection name: DataFrame}."""
    monthly = kpi_monthly()   # built first: kpi_channel and geo use its totals
    users, profiles = segments()
    metrics, alerts = fraud()
    return {
        "kpi_monthly": monthly,
        "kpi_channel": kpi_channel(monthly),
        "geo_state": geo(monthly, "state", STATES),
        "geo_mcc": geo(monthly, "mcc", MCCS),
        "user_segments": users,
        "segment_profiles": profiles,
        "segment_k_scores": pd.DataFrame({
            "k": [3, 4, 5, 6], "silhouette": [0.41, 0.52, 0.47, 0.44],
            "chosen": [False, True, False, False],
        }),
        "fraud_metrics": metrics,
        "fraud_alerts": alerts,
    }


# ---------------------------------------------------------------- write to MongoDB
def main():
    from pymongo import MongoClient

    # Inside Docker, MONGO_URI is set in docker-compose.yml (mongodb://mongo:27017).
    # Outside Docker it falls back to localhost.
    db = MongoClient(os.getenv("MONGO_URI", "mongodb://localhost:27017"))[
        os.getenv("MONGO_DB", "bank_bi")]
    for name, df in build_all().items():
        db[name].drop()                                # remove old data first
        db[name].insert_many(df.to_dict("records"))    # one document per row
        print(f"{name:18s} {len(df):6,d} rows")
    print("Demo data written. Do not use these numbers in the report.")


# Only run main() when the file is started directly, not when it is imported
if __name__ == "__main__":
    main()
