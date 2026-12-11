"""Step 2 – Analytics approach 1 (descriptive): KPIs and aggregates.   Owner: Long (Task 2)

Reads:  CLEAN_PATH (Parquet from 01_preprocess.py)
Writes: MongoDB collections (fields are listed in docs/TASKS.md)
          kpi_monthly   one row per year and month        -> Overview page
          kpi_channel   one row per year and channel      -> Overview page
          geo_state     one row per year and state        -> Geography page
          geo_mcc       one row per year and merchant category (mcc) -> Geography page

How it works:
  1. Read the clean data and leave out refunds (is_refund = 1), so the
     amounts are purchases only and never negative.
  2. Group the rows four different ways and count / sum in each group.
  3. Write each small result table to MongoDB.

This is "descriptive analytics": it answers "what happened?" with counts,
sums and averages. Spark does the heavy work once here, so the dashboard
only reads small tables and stays fast.

Run: ./scripts/run_pipeline.sh 02_descriptive.py
"""
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from common import CLEAN_PATH, get_spark, write_mongo

# ---------------------------------------------------------------- shared measures
def measures() -> dict:
    """The numbers that are needed in every table, defined once.

    A function (not constants at the top of the file), because Spark columns
    can only be made after the Spark session has started.
    """
    return {
        "n": F.count(F.lit(1)).alias("n_transactions"),
        "total": F.round(F.sum("amount"), 2).alias("total_amount"),
        "avg": F.round(F.avg("amount"), 2).alias("avg_amount"),
        "fraud": F.sum("is_fraud").alias("n_fraud"),
    }


# ---------------------------------------------------------------- the four tables
def kpi_monthly(df: DataFrame) -> DataFrame:
    """Per year and month: volume, amounts, active users and fraud."""
    m = measures()
    return (
        df.groupBy("year", "month")
        .agg(m["n"], m["total"], m["avg"],
             # A user is "active" in a month if they have at least one transaction
             F.countDistinct("user_id").alias("active_users"),
             m["fraud"])
        # Share of the transactions that are fraud, e.g. 0.0012 = 0.12 %
        .withColumn("fraud_rate", F.col("n_fraud") / F.col("n_transactions"))
        .orderBy("year", "month")
    )


def kpi_channel(df: DataFrame) -> DataFrame:
    """Per year and channel (Chip / Swipe / Online)."""
    m = measures()
    return (df.groupBy("year", "channel")
            .agg(m["n"], m["total"], m["fraud"])
            .orderBy("year", "channel"))


def geo_state(df: DataFrame) -> DataFrame:
    """Per year and state. `state` is a US state code, ONLINE, or a country name."""
    m = measures()
    return (df.groupBy("year", "state")
            .agg(m["n"], m["total"], m["fraud"])
            .orderBy("year", "state"))


def geo_mcc(df: DataFrame) -> DataFrame:
    """Per year and merchant category code (mcc), e.g. 5411 = grocery stores."""
    m = measures()
    return (df.groupBy("year", "mcc")
            .agg(m["n"], m["total"], m["avg"], m["fraud"])
            .orderBy("year", "mcc"))


# ---------------------------------------------------------------- main
def main() -> None:
    spark = get_spark("02-descriptive")
    try:
        run(spark)
    finally:
        # Always stop Spark, also when something fails, so the cluster is freed
        spark.stop()


def run(spark) -> None:
    """All the steps of the job (called by main)."""
    purchases = (
        spark.read.parquet(CLEAN_PATH)
        .filter(F.col("is_refund") == 0)
        # Missing values become their own group instead of a null key in MongoDB
        .fillna({"channel": "Unknown", "state": "Unknown", "mcc": "Unknown"})
        # Only the columns the four tables need: less data to move around
        .select("year", "month", "user_id", "amount", "channel", "state", "mcc", "is_fraud")
        # The data is read four times (once per table). Cache keeps it in memory
        # after the first read, so HDFS is only read once.
        .cache()
    )
    print(f"[02_descriptive] Purchases (refunds left out): {purchases.count():,} rows")

    tables = {
        "kpi_monthly": kpi_monthly(purchases),
        "kpi_channel": kpi_channel(purchases),
        "geo_state": geo_state(purchases),
        "geo_mcc": geo_mcc(purchases),
    }
    for name, table in tables.items():
        write_mongo(table, name)
        print(f"[02_descriptive] Wrote {name}: {table.count():,} rows")

    purchases.unpersist()


if __name__ == "__main__":
    main()