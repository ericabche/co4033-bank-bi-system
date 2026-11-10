"""Step 1 - Preprocessing: raw transaction CSV on HDFS -> clean Parquet.

Input : hdfs://namenode:9000/bank/raw/transactions   (or the 1st argument)
Output: hdfs://namenode:9000/bank/clean/transactions (or the 2nd argument)

The output column names and order follow docs/TASKS.md exactly.

Run with the real data (what scripts/run_pipeline.sh does):
    01_preprocess.py
Run the edge-case test on the same code, with test paths:
    01_preprocess.py hdfs://namenode:9000/bank/test/raw hdfs://namenode:9000/bank/test/clean
"""
import sys  # read the input/output paths from the command line

from pyspark.sql import functions as F

from common import CLEAN_PATH, RAW_PATH, get_spark


EXPECTED_RAW_COLUMNS = [
    "User",
    "Card",
    "Year",
    "Month",
    "Day",
    "Time",
    "Amount",
    "Use Chip",
    "Merchant Name",
    "Merchant City",
    "Merchant State",
    "Zip",
    "MCC",
    "Errors?",
    "Is Fraud?",
]

OUTPUT_COLUMNS = [
    "user_id",
    "card_id",
    "ts",
    "year",
    "month",
    "amount",
    "channel",
    "merchant_id",
    "city",
    "state",
    "zip",
    "mcc",
    "errors",
    "has_error",
    "is_refund",
    "is_fraud",
]


def source_col(name: str):
    """Reference a raw CSV column safely, including spaces and punctuation."""
    escaped = name.replace("`", "``")
    return F.col(f"`{escaped}`")


def cleaned_string(name: str):
    """Trim a source value and convert empty strings to null."""
    value = F.trim(source_col(name).cast("string"))
    return F.when(value.isNull() | (value == ""), F.lit(None).cast("string")).otherwise(value)


def main(raw_path: str = RAW_PATH, clean_path: str = CLEAN_PATH) -> None:
    """Run the preprocessing job.

    raw_path and clean_path default to the real HDFS paths from common.py.
    They are parameters so the edge-case test can run THIS file with test paths,
    instead of keeping a separate copy of the job. A copy would not get later
    fixes, so the test could pass while the real job is broken.
    """
    spark = get_spark("01-preprocess")

    try:
        # Read as strings first to avoid corrupting IDs, ZIP codes and MCC values.
        raw = (
            spark.read.option("header", True)
            .option("inferSchema", False)
            .option("mode", "PERMISSIVE")
            .option("encoding", "UTF-8")
            .csv(raw_path)
        )

        # Remove a possible UTF-8 BOM from the first header name.
        raw = raw.toDF(*[name.lstrip("\ufeff") for name in raw.columns])

        missing_columns = [name for name in EXPECTED_RAW_COLUMNS if name not in raw.columns]
        if missing_columns:
            raise ValueError(
                "Raw CSV is missing expected columns: " + ", ".join(missing_columns)
            )

        rows_before = raw.count()
        print(f"[01_preprocess] Rows before cleaning: {rows_before:,}")

        # Rename date columns before creating the final `year` and `month` fields.
        # Spark SQL identifiers are case-insensitive (Year conflicts with year).
        source = raw.select(
            cleaned_string("User").alias("raw_user_id"),
            cleaned_string("Card").alias("raw_card_id"),
            cleaned_string("Year").alias("raw_year"),
            cleaned_string("Month").alias("raw_month"),
            cleaned_string("Day").alias("raw_day"),
            cleaned_string("Time").alias("raw_time"),
            cleaned_string("Amount").alias("raw_amount"),
            cleaned_string("Use Chip").alias("raw_channel"),
            cleaned_string("Merchant Name").alias("raw_merchant_id"),
            cleaned_string("Merchant City").alias("raw_city"),
            cleaned_string("Merchant State").alias("raw_state"),
            cleaned_string("Zip").alias("raw_zip"),
            cleaned_string("MCC").alias("raw_mcc"),
            cleaned_string("Errors?").alias("raw_errors"),
            cleaned_string("Is Fraud?").alias("raw_is_fraud"),
        )

        # Convert values such as "$1,234.56" to 1234.56.
        amount_text = F.regexp_replace(F.col("raw_amount"), r"[$,]", "")
        amount = amount_text.cast("double")

        # Accept both HH:mm and HH:mm:ss. Invalid clock values produce a null ts
        # and are removed by the required validity filter below.
        time_text = F.trim(F.col("raw_time"))
        time_pattern = r"^([01]?\d|2[0-3]):([0-5]\d)(?::([0-5]\d))?$"
        valid_time = time_text.rlike(time_pattern)
        hour = F.regexp_extract(time_text, time_pattern, 1)
        minute = F.regexp_extract(time_text, time_pattern, 2)
        second = F.regexp_extract(time_text, time_pattern, 3)
        normalized_time = F.when(
            valid_time,
            F.concat(
                F.lpad(hour, 2, "0"),
                F.lit(":"),
                minute,
                F.lit(":"),
                F.when(second == "", F.lit("00")).otherwise(second),
            ),
        )

        raw_year = F.col("raw_year").cast("int")
        raw_month = F.col("raw_month").cast("int")
        raw_day = F.col("raw_day").cast("int")
        date_text = F.concat(
            F.lpad(raw_year.cast("string"), 4, "0"),
            F.lit("-"),
            F.lpad(raw_month.cast("string"), 2, "0"),
            F.lit("-"),
            F.lpad(raw_day.cast("string"), 2, "0"),
        )
        timestamp = F.to_timestamp(
            F.concat(date_text, F.lit(" "), normalized_time),
            "yyyy-MM-dd HH:mm:ss",
        )

        channel_text = F.lower(F.trim(F.col("raw_channel")))
        channel = (
            F.when(channel_text.startswith("chip"), F.lit("Chip"))
            .when(channel_text.startswith("swipe"), F.lit("Swipe"))
            .when(channel_text.startswith("online"), F.lit("Online"))
            .otherwise(F.lit(None).cast("string"))
        )

        errors = F.col("raw_errors")
        state = F.when(channel == "Online", F.lit("ONLINE")).otherwise(
            F.col("raw_state")
        )

        fraud_text = F.upper(F.trim(F.col("raw_is_fraud")))
        is_fraud = (
            F.when(fraud_text.isin("YES", "1", "TRUE"), F.lit(1))
            .when(fraud_text.isin("NO", "0", "FALSE"), F.lit(0))
            .otherwise(F.lit(None).cast("int"))
        )

        cleaned = (
            source.withColumn("user_id", F.col("raw_user_id"))
            .withColumn("card_id", F.col("raw_card_id"))
            .withColumn("ts", timestamp)
            .withColumn("year", F.year("ts").cast("int"))
            .withColumn("month", F.month("ts").cast("int"))
            .withColumn("amount", amount)
            .withColumn("channel", channel)
            .withColumn("merchant_id", F.col("raw_merchant_id"))
            .withColumn("city", F.col("raw_city"))
            .withColumn("state", state)
            .withColumn("zip", F.col("raw_zip"))
            .withColumn("mcc", F.col("raw_mcc"))
            .withColumn("errors", errors)
            .withColumn(
                "has_error",
                F.when(errors.isNotNull(), F.lit(1)).otherwise(F.lit(0)).cast("int"),
            )
            .withColumn(
                "is_refund",
                F.when(F.col("amount") < 0, F.lit(1)).otherwise(F.lit(0)).cast("int"),
            )
            .withColumn("is_fraud", is_fraud)
            .filter(
                F.col("user_id").isNotNull()
                & (F.trim(F.col("user_id")) != "")
                & F.col("amount").isNotNull()
                & F.col("ts").isNotNull()
                # Enforce the shared data contract: only known channels and
                # binary fraud labels may enter the clean transaction table.
                & F.col("channel").isin("Chip", "Swipe", "Online")
                & F.col("is_fraud").isin(0, 1)
            )
            .select(*OUTPUT_COLUMNS)
            .dropDuplicates()
        )

        print("[01_preprocess] Output schema:")
        cleaned.printSchema()

        # Overwrite makes reruns deterministic and removes obsolete partitions.
        # repartition("year", "month") puts all rows of one month in the same
        # task before writing. Without it, every Spark task writes its own small
        # file into every year/month folder. With about 30 years (~360 folders)
        # in the full dataset, that can mean thousands of tiny files, which
        # makes every later job slower. Now there is about one file per month.
        (
            cleaned.repartition("year", "month")
            .write.mode("overwrite")
            .partitionBy("year", "month")
            .parquet(clean_path)
        )

        # Use clean_path (not CLEAN_PATH) so the edge-case test counts its own
        # output and not the real data.
        rows_after = spark.read.parquet(clean_path).count()
        print(f"[01_preprocess] Rows after cleaning:  {rows_after:,}")
        print(f"[01_preprocess] Rows removed:         {rows_before - rows_after:,}")
        print(f"[01_preprocess] Parquet saved to:      {clean_path}")

    finally:
        spark.stop()


if __name__ == "__main__":
    # No arguments -> real paths. Two arguments -> raw_path and clean_path.
    main(*sys.argv[1:])
