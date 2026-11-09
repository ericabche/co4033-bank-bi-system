import sys

from pyspark.sql import functions as F

from common import CLEAN_PATH, get_spark


EXPECTED_COLUMNS = {
    "user_id", "card_id", "ts", "year", "month", "amount",
    "channel", "merchant_id", "city", "state", "zip", "mcc",
    "errors", "has_error", "is_refund", "is_fraud"
}

EXPECTED_TYPES = {
    "user_id": "string",
    "card_id": "string",
    "ts": "timestamp",
    "year": "int",
    "month": "int",
    "amount": "double",
    "channel": "string",
    "merchant_id": "string",
    "city": "string",
    "state": "string",
    "zip": "string",
    "mcc": "string",
    "errors": "string",
    "has_error": "int",
    "is_refund": "int",
    "is_fraud": "int"
}

EXPECTED_ROWS = 10000


def main():
    spark = get_spark("validate-production-preprocessing")
    exit_code = 0

    try:
        print("=" * 65)
        print("PRODUCTION PREPROCESSING VALIDATION")
        print("=" * 65)
        print(f"Input: {CLEAN_PATH}")

        df = spark.read.parquet(CLEAN_PATH)

        actual_columns = set(df.columns)
        missing_columns = EXPECTED_COLUMNS - actual_columns
        extra_columns = actual_columns - EXPECTED_COLUMNS

        if missing_columns or extra_columns:
            print(f"[FAIL] Column mismatch. Missing: {missing_columns}")
            print(f"[FAIL] Unexpected columns: {extra_columns}")
            raise RuntimeError("Production schema does not match the expected data contract.")

        actual_types = {
            field.name: field.dataType.simpleString()
            for field in df.schema.fields
        }

        checks = []

        def add_check(name, passed, detail=""):
            checks.append((name, bool(passed), detail))

        def count_bad(condition):
            return df.filter(condition).count()

        # 01. Total row count
        total_rows = df.count()
        add_check(
            "Exactly 10,000 production rows",
            total_rows == EXPECTED_ROWS,
            f"Actual rows: {total_rows:,}"
        )

        # 02. Required columns
        add_check(
            "All 16 expected columns exist",
            actual_columns == EXPECTED_COLUMNS,
            f"Actual columns: {len(df.columns)}"
        )

        # 03. Data types
        type_mismatches = {
            name: (EXPECTED_TYPES[name], actual_types.get(name))
            for name in EXPECTED_TYPES
            if actual_types.get(name) != EXPECTED_TYPES[name]
        }
        add_check(
            "All column data types are correct",
            len(type_mismatches) == 0,
            f"Type mismatches: {type_mismatches if type_mismatches else 'None'}"
        )

        # 04. user_id is populated
        bad_user_id = count_bad(
            F.col("user_id").isNull()
            | (F.trim(F.col("user_id")) == "")
        )
        add_check(
            "No NULL or empty user_id",
            bad_user_id == 0,
            f"Invalid rows: {bad_user_id}"
        )

        # 05. amount is valid
        bad_amount = count_bad(
            F.col("amount").isNull()
            | F.isnan(F.col("amount"))
            | (F.abs(F.col("amount")) == F.lit(float("inf")))
        )
        add_check(
            "No NULL or non-finite amount",
            bad_amount == 0,
            f"Invalid rows: {bad_amount}"
        )

        # 06. timestamp is populated
        bad_ts = count_bad(F.col("ts").isNull())
        add_check(
            "No NULL timestamp",
            bad_ts == 0,
            f"Invalid rows: {bad_ts}"
        )

        # 07. channel domain
        bad_channel = count_bad(
            F.col("channel").isNull()
            | (~F.col("channel").isin("Chip", "Swipe", "Online"))
        )
        add_check(
            "Channel contains only Chip / Swipe / Online",
            bad_channel == 0,
            f"Invalid rows: {bad_channel}"
        )

        # 08. fraud labels
        bad_fraud = count_bad(
            F.col("is_fraud").isNull()
            | (~F.col("is_fraud").isin(0, 1))
        )
        add_check(
            "is_fraud is non-NULL and binary",
            bad_fraud == 0,
            f"Invalid rows: {bad_fraud}"
        )

        # 09. has_error domain
        bad_has_error = count_bad(
            F.col("has_error").isNull()
            | (~F.col("has_error").isin(0, 1))
        )
        add_check(
            "has_error is binary",
            bad_has_error == 0,
            f"Invalid rows: {bad_has_error}"
        )

        # 10. is_refund domain
        bad_is_refund = count_bad(
            F.col("is_refund").isNull()
            | (~F.col("is_refund").isin(0, 1))
        )
        add_check(
            "is_refund is binary",
            bad_is_refund == 0,
            f"Invalid rows: {bad_is_refund}"
        )

        # 11. year/month are valid and consistent with timestamp
        bad_date_parts = count_bad(
            F.col("year").isNull()
            | F.col("month").isNull()
            | (F.col("month") < 1)
            | (F.col("month") > 12)
            | (F.col("year") != F.year(F.col("ts")))
            | (F.col("month") != F.month(F.col("ts")))
        )
        add_check(
            "year/month are valid and match timestamp",
            bad_date_parts == 0,
            f"Invalid rows: {bad_date_parts}"
        )

        # 12. No duplicate records
        distinct_rows = df.dropDuplicates().count()
        duplicate_rows = total_rows - distinct_rows
        add_check(
            "No duplicate records",
            duplicate_rows == 0,
            f"Duplicate rows: {duplicate_rows}"
        )

        # 13. Verify physical year/month partition directories
        file_year = F.regexp_extract(
            F.input_file_name(), r"year=([0-9]+)", 1
        ).cast("int")

        file_month = F.regexp_extract(
            F.input_file_name(), r"month=([0-9]+)", 1
        ).cast("int")

        bad_partition_path = count_bad(
            file_year.isNull()
            | file_month.isNull()
            | (file_year != F.col("year"))
            | (file_month != F.col("month"))
        )
        add_check(
            "Parquet files are partitioned by matching year/month",
            bad_partition_path == 0,
            f"Invalid partition paths: {bad_partition_path}"
        )

        # Print validation results
        print("\nVALIDATION RESULTS")
        print("-" * 65)

        for index, (name, passed, detail) in enumerate(checks, start=1):
            status = "PASS" if passed else "FAIL"
            suffix = f" | {detail}" if detail else ""
            print(f"[{status}] {index:02d}. {name}{suffix}")

        passed_count = sum(1 for _, passed, _ in checks if passed)
        total_checks = len(checks)

        print("\n" + "=" * 65)
        print(f"FINAL RESULT: {passed_count}/{total_checks} PASS")
        print("=" * 65)

        if passed_count == total_checks:
            print("Production preprocessing validation PASSED.")
        else:
            print("Production preprocessing validation FAILED.")
            exit_code = 1

        # Useful data distributions for later reporting
        print("\nCHANNEL DISTRIBUTION")
        df.groupBy("channel").count().orderBy("channel").show()

        print("FRAUD LABEL DISTRIBUTION")
        df.groupBy("is_fraud").count().orderBy("is_fraud").show()

    finally:
        spark.stop()

    if exit_code != 0:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
