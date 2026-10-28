"""Step 1 – Preprocessing: raw CSV on HDFS -> clean Parquet.   Owner: Task 1

Reads:  RAW_PATH   (CSV, header row)
Writes: CLEAN_PATH (Parquet, partitioned by year and month)

Raw columns:
  User, Card, Year, Month, Day, Time, Amount, Use Chip, Merchant Name,
  Merchant City, Merchant State, Zip, MCC, Errors?, Is Fraud?

The output MUST have exactly the columns listed under "Clean Parquet schema"
in docs/TASKS.md, because jobs 02, 03 and 04 depend on them.

What to do:
  1. Rename columns to snake_case (user_id, card_id, ...).
     Tip: Spark column names are case-insensitive, so "Year" and "year"
     clash. Rename the raw date columns first (e.g. raw_year).
  2. Convert types: "$123.45" -> 123.45, "Yes"/"No" -> 1/0.
  3. Build one timestamp `ts` from Year, Month, Day and Time.
  4. Simplify channel: "Chip Transaction" -> "Chip" (also Swipe, Online).
  5. Online purchases have no state: set state to "ONLINE".
  6. Add has_error (1 if Errors? is not empty) and is_refund (1 if amount < 0).
  7. Drop rows without user_id, amount or ts, and drop exact duplicates.
  8. Print row counts before and after (useful for the report).
  9. Write Parquet partitioned by year and month.

Test with sample data first:
  python3 scripts/make_sample.py 10000
  ./scripts/upload_to_hdfs.sh sample_transactions.csv
  ./scripts/run_pipeline.sh 01_preprocess.py
"""
from pyspark.sql import functions as F  # noqa: F401
from common import get_spark, RAW_PATH, CLEAN_PATH  # noqa: F401

spark = get_spark("01-preprocess")

# TODO: implement the steps above
