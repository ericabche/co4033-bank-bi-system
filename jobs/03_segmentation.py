"""Step 3 – Analytics approach 1: customer segmentation with K-means.   Owner: Long (Task 2)

Reads:  CLEAN_PATH (Parquet from 01_preprocess.py)
Writes: MongoDB collections (fields are listed in docs/TASKS.md)
          user_segments      one row per customer: segment + features
          segment_profiles   one row per segment: number of customers + average features
          segment_k_scores   one row per tested K: silhouette score, and which K was chosen

How it works:
  1. Build one row per customer with seven features that describe behaviour.
  2. Prepare the features: log for the very skewed ones, then scale all of
     them, because K-means is based on distances.
  3. Train K-means for K = 3, 4, 5, 6 and compare the silhouette score.
  4. Keep the K with the best score and give every customer a segment.
  5. Number the segments by spending (segment 0 = highest average total
     amount), so the numbers mean the same every time the job runs.
  6. Save the results.

K-means is "unsupervised": there is no correct answer in the data. The
silhouette score (-1 to 1) says how well separated the groups are; higher
is better.

Run: ./scripts/run_pipeline.sh 03_segmentation.py
"""
from __future__ import annotations

from pyspark.ml import Pipeline
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from common import CLEAN_PATH, get_spark, write_mongo

# ---------------------------------------------------------------- settings
K_VALUES = [3, 4, 5, 6]    # numbers of segments to try
SEED = 42                  # same result every run

# The customer features (same names as in docs/TASKS.md)
FEATURES = ["n_tx", "avg_amount", "total_amount", "online_share",
            "n_categories", "n_merchants", "active_days"]
# These features are very skewed: a few customers have extremely high values.
# Without log, those few customers would decide the whole clustering.
LOG_FEATURES = ["n_tx", "avg_amount", "total_amount", "n_merchants"]


# ---------------------------------------------------------------- features
def customer_features(clean: DataFrame) -> DataFrame:
    """One row per customer (user_id) with the seven features.

    Refunds are left out, as in 02_descriptive.py, so amounts are purchases only.
    """
    purchases = clean.filter(F.col("is_refund") == 0)
    return (
        purchases.groupBy("user_id").agg(
            F.count(F.lit(1)).alias("n_tx"),                      # number of transactions
            F.round(F.avg("amount"), 2).alias("avg_amount"),      # average purchase
            F.round(F.sum("amount"), 2).alias("total_amount"),    # total spending
            # Share of the customer's transactions made online (0–1)
            F.round(F.avg((F.col("channel") == "Online").cast("double")), 4).alias("online_share"),
            # size(collect_set(...)) counts the different values in one pass.
            # Three countDistinct in one query would make Spark copy every row
            # three times, which is slow and uses a lot of disk on 24M rows.
            F.size(F.collect_set("mcc")).alias("n_categories"),           # different merchant categories
            F.size(F.collect_set("merchant_id")).alias("n_merchants"),    # different merchants
            F.size(F.collect_set(F.to_date("ts"))).alias("active_days"),  # days with a transaction
        )
    )


def prepare(users: DataFrame) -> DataFrame:
    """Add the column `features`: the scaled vector K-means works on.

    StandardScaler gives every feature mean 0 and standard deviation 1.
    Without it, total_amount (hundreds of thousands) would count far more
    than online_share (0–1), only because its numbers are bigger.
    """
    model_cols = []
    for name in FEATURES:
        if name in LOG_FEATURES:
            users = users.withColumn(f"{name}_log", F.log1p(F.greatest(F.col(name), F.lit(0))))
            model_cols.append(f"{name}_log")
        else:
            model_cols.append(name)

    pipeline = Pipeline(stages=[
        VectorAssembler(inputCols=model_cols, outputCol="raw_features"),
        StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True),
    ])
    return pipeline.fit(users).transform(users)


# ---------------------------------------------------------------- K-means
def pick_k(prepared: DataFrame) -> tuple[list[dict], DataFrame]:
    """Train K-means for every K and return (scores, clustered data of the best K)."""
    evaluator = ClusteringEvaluator(featuresCol="features", predictionCol="cluster",
                                    metricName="silhouette")
    scores, best_score, best_clustered = [], None, None
    for k in K_VALUES:
        kmeans = KMeans(k=k, seed=SEED, featuresCol="features", predictionCol="cluster",
                        maxIter=50, initSteps=5)
        clustered = kmeans.fit(prepared).transform(prepared)
        score = float(evaluator.evaluate(clustered))
        scores.append({"k": k, "silhouette": round(score, 4)})
        print(f"[03_segmentation] K = {k}: silhouette {score:.4f}")
        if best_score is None or score > best_score:
            best_score, best_clustered = score, clustered

    best_k = max(scores, key=lambda s: s["silhouette"])["k"]
    for s in scores:
        s["chosen"] = s["k"] == best_k    # the dashboard marks this K
    return scores, best_clustered


def number_by_spending(clustered: DataFrame) -> DataFrame:
    """Replace the random K-means cluster number with `segment`.

    K-means numbers its clusters in no special order. Here segment 0 is the
    cluster with the highest average total_amount, segment 1 the next, and
    so on. This keeps the numbers stable between runs.
    """
    order = (clustered.groupBy("cluster").agg(F.avg("total_amount").alias("avg_total"))
             .withColumn("segment", F.row_number().over(
                 Window.orderBy(F.col("avg_total").desc())) - 1)
             .select("cluster", "segment"))
    # `order` has at most 6 rows, so broadcast makes the join cheap
    return clustered.join(F.broadcast(order), "cluster")


# ---------------------------------------------------------------- main
def main() -> None:
    spark = get_spark("03-segmentation")
    try:
        run(spark)
    finally:
        # Always stop Spark, also when something fails, so the cluster is freed
        spark.stop()


def run(spark) -> None:
    """All the steps of the job (called by main)."""
    # 1. Customer features. Cache: K-means reads this small table many times,
    #    and without cache Spark would go through all transactions each time.
    users = customer_features(spark.read.parquet(CLEAN_PATH)).cache()
    n_users = users.count()
    print(f"[03_segmentation] Customers: {n_users:,}")
    if n_users < max(K_VALUES):
        raise ValueError(f"Too few customers ({n_users}) for K = {max(K_VALUES)}")

    # 2–4. Scale, try every K, keep the best
    prepared = prepare(users).cache()
    scores, clustered = pick_k(prepared)
    best = next(s for s in scores if s["chosen"])
    print(f"[03_segmentation] Chosen K = {best['k']} (silhouette {best['silhouette']:.4f})")

    # 5. Stable segment numbers; keep only the contract columns
    user_segments = (number_by_spending(clustered)
                     .select("user_id", "segment", *FEATURES)
                     .cache())

    # One row per segment: number of customers and the average of every feature
    segment_profiles = (
        user_segments.groupBy("segment")
        .agg(F.count(F.lit(1)).alias("n_users"),
             *[F.round(F.avg(f), 4 if f == "online_share" else 2).alias(f) for f in FEATURES])
        .orderBy("segment")
    )
    for row in segment_profiles.collect():
        print(f"[03_segmentation] Segment {row['segment']}: {row['n_users']:,} customers, "
              f"avg total ${row['total_amount']:,.0f}, avg {row['n_tx']:,.0f} transactions, "
              f"online share {row['online_share']:.1%}")

    # 6. Save
    write_mongo(user_segments, "user_segments")
    write_mongo(segment_profiles, "segment_profiles")
    write_mongo(spark.createDataFrame(scores), "segment_k_scores")
    print("[03_segmentation] Wrote user_segments, segment_profiles and segment_k_scores")


if __name__ == "__main__":
    main()