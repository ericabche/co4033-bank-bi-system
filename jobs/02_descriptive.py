"""Step 2 – Analytics approach 1 (descriptive): KPIs and aggregates.   Owner: Task 2

Reads:  CLEAN_PATH (Parquet from 01_preprocess.py)
Writes: MongoDB collections kpi_monthly, kpi_channel, geo_state, geo_mcc
        (exact fields are listed in docs/TASKS.md – the Overview and
        Geography pages depend on them)

What to do:
  1. Leave out refunds (is_refund = 1) so amounts are not negative.
  2. kpi_monthly: per year and month – number of transactions, total and
     average amount, number of active users, number of frauds, fraud rate.
  3. kpi_channel: per year and channel (Chip / Swipe / Online).
  4. geo_state:   per year and state.
  5. geo_mcc:     per year and merchant category (mcc).
  6. Write each result with write_mongo(df, "<collection name>").

Run: ./scripts/run_pipeline.sh 02_descriptive.py
"""
from pyspark.sql import functions as F  # noqa: F401
from common import get_spark, CLEAN_PATH, write_mongo  # noqa: F401

spark = get_spark("02-descriptive")

# TODO: implement the steps above
