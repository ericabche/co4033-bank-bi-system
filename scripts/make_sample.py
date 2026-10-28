"""Generates a small fake CSV with the same columns as IBM TabFormer,
so the whole pipeline can be tested before downloading the real 2+ GB file.

Usage: python3 scripts/make_sample.py 50000   -> data/sample_transactions.csv
(Uses its own file name so the real data/transactions.csv is never overwritten.)
"""
import csv
import random
import sys
from pathlib import Path

N = int(sys.argv[1]) if len(sys.argv) > 1 else 50_000
OUT = Path(__file__).resolve().parent.parent / "data" / "sample_transactions.csv"
random.seed(42)

STATES = ["CA", "TX", "NY", "FL", "WA", "IL", "OH", "GA"]
CITIES = {"CA": "Los Angeles", "TX": "Houston", "NY": "New York", "FL": "Miami",
          "WA": "Seattle", "IL": "Chicago", "OH": "Columbus", "GA": "Atlanta"}
MCCS = ["5411", "5812", "5541", "4829", "5912", "5311", "4121", "5732", "4511", "7011"]
CHANNELS = ["Chip Transaction", "Swipe Transaction", "Online Transaction"]
HEADER = ["User", "Card", "Year", "Month", "Day", "Time", "Amount", "Use Chip",
          "Merchant Name", "Merchant City", "Merchant State", "Zip", "MCC",
          "Errors?", "Is Fraud?"]

with OUT.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(HEADER)
    for _ in range(N):
        user = random.randint(0, 499)
        channel = random.choices(CHANNELS, weights=[50, 35, 15])[0]
        fraud = random.random() < (0.01 if channel == "Online" else 0.001)
        amount = round(random.lognormvariate(3.5, 1.0) * (4 if fraud else 1), 2)
        if random.random() < 0.02:
            amount = -amount  # refunds
        state = random.choice(STATES)
        online = channel.startswith("Online")
        w.writerow([
            user, random.randint(0, 3), random.randint(2014, 2019),
            random.randint(1, 12), random.randint(1, 28),
            f"{random.randint(0, 23):02d}:{random.randint(0, 59):02d}",
            f"${amount:.2f}", channel, random.randint(10**8, 10**9),
            "ONLINE" if online else CITIES[state], "" if online else state,
            "" if online else f"{random.randint(10000, 99999)}.0",
            random.choice(MCCS),
            "Insufficient Balance," if random.random() < 0.01 else "",
            "Yes" if fraud else "No",
        ])

print(f"Wrote {N:,} rows to {OUT}")
