from pyspark.sql import SparkSession, functions as F

# ============================================================
# Edge-case validator for jobs/01_preprocess.py (run with test paths)
# Expected clean output: 4 valid rows
# Input rows: 11 (jobs/tests/data/edge_cases.csv)
#
# How to run:
#   1. Upload the edge cases to HDFS (the namenode container only sees data/):
#      cp jobs/tests/data/edge_cases.csv data/
#      docker exec namenode hdfs dfs -mkdir -p /bank/test/raw
#      docker exec namenode hdfs dfs -put -f /data/edge_cases.csv /bank/test/raw/
#   2. Run the REAL job with test paths (no separate copy of the job):
#      01_preprocess.py hdfs://namenode:9000/bank/test/raw hdfs://namenode:9000/bank/test/clean
#   3. Run this file.
# ============================================================

OUTPUT_PATH = "hdfs://namenode:9000/bank/test/clean"

spark = (
    SparkSession.builder
    .appName("ValidatePreprocessEdgeTest")
    .getOrCreate()
)

df = spark.read.parquet(OUTPUT_PATH)

total = df.count()
failed = []

def check(name, condition, detail=""):
    if condition:
        print(f"[PASS] {name}")
    else:
        print(f"[FAIL] {name}" + (f" - {detail}" if detail else ""))
        failed.append(name)

# ------------------------------------------------------------
# 1. Exactly 4 valid rows must remain
# ------------------------------------------------------------
check(
    "01. Exactly 4 clean rows remain",
    total == 4,
    f"Expected 4, got {total}"
)

# ------------------------------------------------------------
# 2. Only expected valid user IDs remain
# ------------------------------------------------------------
actual_user_ids = {
    r["user_id"]
    for r in df.select("user_id").distinct().collect()
}

expected_user_ids = {"1001", "1002", "1003", "1004"}

check(
    "02. Only valid user IDs remain",
    actual_user_ids == expected_user_ids,
    f"Expected {sorted(expected_user_ids)}, got {sorted(actual_user_ids)}"
)

# ------------------------------------------------------------
# 3. user_id must never be NULL
# ------------------------------------------------------------
check(
    "03. No NULL user_id",
    df.filter(F.col("user_id").isNull()).count() == 0
)

# ------------------------------------------------------------
# 4. amount must never be NULL
# ------------------------------------------------------------
check(
    "04. No NULL amount",
    df.filter(F.col("amount").isNull()).count() == 0
)

# ------------------------------------------------------------
# 5. Timestamp must be valid
# ------------------------------------------------------------
check(
    "05. No NULL timestamp",
    df.filter(F.col("ts").isNull()).count() == 0
)

# ------------------------------------------------------------
# 6. Channel must be valid
# ------------------------------------------------------------
invalid_channels = df.filter(
    F.col("channel").isNull()
    | (~F.col("channel").isin("Chip", "Swipe", "Online"))
).count()

check(
    "06. Channel is one of Chip / Swipe / Online",
    invalid_channels == 0,
    f"Found {invalid_channels} invalid channel row(s)"
)

# ------------------------------------------------------------
# 7. Fraud label must be valid
# ------------------------------------------------------------
invalid_fraud = df.filter(
    F.col("is_fraud").isNull()
    | (~F.col("is_fraud").isin(0, 1))
).count()

check(
    "07. is_fraud is only 0 or 1",
    invalid_fraud == 0,
    f"Found {invalid_fraud} invalid fraud label row(s)"
)

# ------------------------------------------------------------
# 8. No duplicate clean transactions
# ------------------------------------------------------------
duplicate_count = (
    df.groupBy(*df.columns)
    .count()
    .filter(F.col("count") > 1)
    .count()
)

check(
    "08. No duplicate rows remain",
    duplicate_count == 0,
    f"Found {duplicate_count} duplicated row group(s)"
)

# ------------------------------------------------------------
# 9. Refund detection: negative Swipe amount becomes refund
# ------------------------------------------------------------
refund_ok = (
    df.filter(
        (F.col("channel") == "Swipe")
        & (F.col("is_refund") == 1)
        & (F.col("amount") < 0)
    ).count() >= 1
)

check(
    "09. Negative Swipe transaction is marked as refund",
    refund_ok
)

# ------------------------------------------------------------
# 10. Online transaction state is normalized to ONLINE
# ------------------------------------------------------------
online_state_ok = (
    df.filter(
        (F.col("channel") == "Online")
        & (F.upper(F.col("state")) == "ONLINE")
    ).count() >= 1
)

check(
    "10. Online transaction state is normalized to ONLINE",
    online_state_ok
)

# ------------------------------------------------------------
# 11. Currency-formatted amount is parsed correctly
# ------------------------------------------------------------
currency_amount_ok = (
    df.filter(
        F.abs(F.col("amount").cast("double") - F.lit(1234.56)) < F.lit(0.001)
    ).count() >= 1
)

check(
    "11. Currency-formatted amount is parsed as 1234.56",
    currency_amount_ok
)

# ------------------------------------------------------------
# 12. Flexible valid time (7:08) is converted to a timestamp
# ------------------------------------------------------------
time_ok = (
    df.filter(
        F.date_format(F.col("ts"), "H:mm") == "7:08"
    ).count() >= 1
)

check(
    "12. Flexible time 7:08 is converted correctly",
    time_ok
)

print("\n" + "=" * 60)

if not failed:
    print("FINAL RESULT: 12/12 PASS")
    print("Edge-case preprocessing validation PASSED.")
    exit_code = 0
else:
    passed = 12 - len(failed)
    print(f"FINAL RESULT: {passed}/12 PASS")
    print("FAILED CHECKS:")
    for item in failed:
        print(f" - {item}")
    exit_code = 1

print("=" * 60)

spark.stop()

if exit_code != 0:
    raise SystemExit(exit_code)
