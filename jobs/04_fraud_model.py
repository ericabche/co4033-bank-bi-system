"""Step 4 – Analytics approach 2 (predictive): fraud detection.   Owner: Jimmy B (Task 3)

Reads:  CLEAN_PATH (Parquet from 01_preprocess.py)
Writes: MongoDB collections (fields are listed in docs/TASKS.md)
          fraud_metrics     one row: evaluation of the main model (GBT)
          fraud_alerts      the 5000 test transactions with the highest score
          fraud_models      one row per model (GBT, Logistic Regression) – model comparison
          fraud_thresholds  one row per threshold 0.00–0.99 – for the threshold slider
        Trained model -> hdfs://namenode:9000/bank/models/fraud_gbt

How it works:
  1. Build features that are known at the time of the transaction.
  2. Split by time: train on years before 2018, test on 2018 and later.
  3. Handle class imbalance: keep all frauds, sample the non-frauds in the
     training set, and give the frauds a higher weight (weightCol).
  4. Train a GBTClassifier and a Logistic Regression (for comparison).
  5. Evaluate both on the full, untouched test set: ROC-AUC, PR-AUC,
     precision and recall at the threshold with the best F1 score.
  6. Save metrics, alerts and the GBT model.

Run: ./scripts/run_pipeline.sh 04_fraud_model.py
"""
from __future__ import annotations
from pyspark import StorageLevel
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from common import CLEAN_PATH, HDFS, get_spark, write_mongo

# ---------------------------------------------------------------- settings
MODEL_PATH = f"{HDFS}/bank/models/fraud_gbt"
TEST_FROM_YEAR = 2018      # train: year < 2018, test: year >= 2018
NEG_PER_FRAUD = 50         # max. number of non-fraud rows kept per fraud row in training
# No fixed threshold: each model is evaluated at the threshold with the best
# F1 score (see best_f1). A fixed 0.5 does not fit here, because training gives
# fraud a high weight, which pushes all scores up and gives many false alarms at 0.5.
N_ALERTS = 5000            # rows written to fraud_alerts
SEED = 42

# Text features (turned into numbers by StringIndexer)
CATEGORICAL = ["channel", "mcc"]
# Numeric features, all known at the moment the transaction happens
NUMERIC = [
    "amount",            # signed amount (negative = refund)
    "log_amount",        # log(1 + |amount|): makes very large amounts less extreme
    "hour",              # hour of day, 0–23
    "day_of_week",       # 1 = Sunday ... 7 = Saturday
    "has_error",
    "is_refund",
    "is_foreign",        # 1 if the merchant is outside the US (state is a country name)
    "state_changed",     # 1 if the state differs from the user's previous transaction
    "amount_ratio",      # |amount| / the user's average |amount| so far
    "user_tx_count",     # number of earlier transactions by this user
    "log_secs_since_prev",  # log(1 + seconds since the user's previous transaction)
]


# ---------------------------------------------------------------- features
def add_features(df: DataFrame) -> DataFrame:
    """Add the model features to the clean transactions.

    The user-history features only look at EARLIER transactions of the same
    user (the window ends one row before the current row), so the model never
    sees information from the future.
    """
    by_user = Window.partitionBy("user_id").orderBy("ts")
    earlier = by_user.rowsBetween(Window.unboundedPreceding, -1)

    abs_amount = F.abs(F.col("amount"))
    prev_ts = F.lag("ts").over(by_user)
    prev_state = F.lag("state").over(by_user)
    user_avg = F.avg(abs_amount).over(earlier)   # null for the user's first transaction
    secs = F.col("ts").cast("long") - prev_ts.cast("long")

    return (
        df
        # Missing categories become their own value instead of dropping the row
        .fillna({"channel": "Unknown", "mcc": "Unknown", "state": "Unknown"})
        .withColumn("label", F.col("is_fraud").cast("double"))
        .withColumn("log_amount", F.log1p(abs_amount))
        .withColumn("hour", F.hour("ts").cast("double"))
        .withColumn("day_of_week", F.dayofweek("ts").cast("double"))
        .withColumn("has_error", F.coalesce(F.col("has_error"), F.lit(0)).cast("double"))
        .withColumn("is_refund", F.coalesce(F.col("is_refund"), F.lit(0)).cast("double"))
        # US states have 2 letters; foreign merchants have the country name in `state`
        .withColumn("is_foreign", (~F.col("state").isin("ONLINE", "Unknown")
                                   & (F.length("state") != 2)).cast("double"))
        .withColumn("state_changed", F.coalesce(
            (F.col("state") != prev_state).cast("double"), F.lit(0.0)))
        # First transaction of a user (or average 0): ratio 1 = "a normal amount"
        .withColumn("amount_ratio", F.when(user_avg > 0, abs_amount / user_avg).otherwise(1.0))
        .withColumn("user_tx_count", F.count(F.lit(1)).over(earlier).cast("double"))
        # First transaction of a user has no previous one: use 0
        .withColumn("log_secs_since_prev", F.coalesce(F.log1p(F.greatest(secs, F.lit(0))),
                                                      F.lit(0.0)))
    )


# ---------------------------------------------------------------- models
def gbt_pipeline(max_bins: int) -> Pipeline:
    """Gradient-boosted trees. Trees can use the category index directly."""
    indexers = [StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
                for c in CATEGORICAL]
    assembler = VectorAssembler(inputCols=[f"{c}_idx" for c in CATEGORICAL] + NUMERIC,
                                outputCol="features")
    gbt = GBTClassifier(labelCol="label", featuresCol="features", weightCol="weight",
                        maxIter=40, maxDepth=5, stepSize=0.1, subsamplingRate=0.8,
                        maxBins=max_bins, seed=SEED)
    return Pipeline(stages=indexers + [assembler, gbt])


def lr_pipeline() -> Pipeline:
    """Logistic Regression (baseline). Needs one-hot categories and scaled numbers."""
    indexers = [StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
                for c in CATEGORICAL]
    encoder = OneHotEncoder(inputCols=[f"{c}_idx" for c in CATEGORICAL],
                            outputCols=[f"{c}_vec" for c in CATEGORICAL])
    assembler = VectorAssembler(inputCols=[f"{c}_vec" for c in CATEGORICAL] + NUMERIC,
                                outputCol="raw_features")
    scaler = StandardScaler(inputCol="raw_features", outputCol="features")
    lr = LogisticRegression(labelCol="label", featuresCol="features", weightCol="weight",
                            maxIter=50, regParam=0.01)
    return Pipeline(stages=indexers + [encoder, assembler, scaler, lr])


# ---------------------------------------------------------------- evaluation
def score_test(model, test: DataFrame) -> DataFrame:
    """Predict on the test set and add `score` = probability of fraud (0–1)."""
    return (model.transform(test)
            .withColumn("score", vector_to_array("probability")[1])
            .persist(StorageLevel.MEMORY_AND_DISK))


def threshold_table(scored: DataFrame) -> list[dict]:
    """tp / fp / fn / precision / recall for every threshold 0.00, 0.01, ..., 0.99.

    Spark only counts rows per score bin (at most 200 small rows come back to
    the driver); the cumulative sums are done in plain Python.
    """
    bins = (scored
            .withColumn("bin", F.least(F.floor(F.col("score") * 100), F.lit(99)).cast("int"))
            .groupBy("bin", "label").count().collect())
    fraud, legit = [0] * 100, [0] * 100
    for row in bins:
        (fraud if row["label"] == 1.0 else legit)[row["bin"]] += row["count"]

    total_fraud, rows = sum(fraud), []
    tp = fp = 0
    for b in range(99, -1, -1):         # from the highest score down
        tp += fraud[b]
        fp += legit[b]
        rows.append({
            "threshold": b / 100, "tp": tp, "fp": fp, "fn": total_fraud - tp,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / total_fraud if total_fraud else 0.0,
        })
    return rows[::-1]


def best_f1(thresholds: list[dict]) -> dict:
    """The row of the threshold table with the best F1 score.

    F1 is the balance between precision (few false alarms) and recall (little
    fraud missed). The dashboard slider starts at this threshold.
    """
    def f1(row: dict) -> float:
        p, rc = row["precision"], row["recall"]
        return 2 * p * rc / (p + rc) if p + rc else 0.0
    return max(thresholds, key=f1)


def evaluate(name: str, scored: DataFrame, thresholds: list[dict]) -> dict:
    """ROC-AUC and PR-AUC, plus precision/recall at the best-F1 threshold."""
    evaluator = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction")
    at = best_f1(thresholds)
    return {
        "model": name,
        "auc": float(evaluator.evaluate(scored, {evaluator.metricName: "areaUnderROC"})),
        "pr_auc": float(evaluator.evaluate(scored, {evaluator.metricName: "areaUnderPR"})),
        "precision": at["precision"], "recall": at["recall"], "threshold": at["threshold"],
        "tp": at["tp"], "fp": at["fp"], "fn": at["fn"],
    }


# ---------------------------------------------------------------- main
def main() -> None:
    spark = get_spark("04-fraud-model")
    try:
        run(spark)
    finally:
        # Always stop Spark, also when something fails, so the cluster is freed
        spark.stop()


def run(spark) -> None:
    """All the steps of the job (called by main)."""
    clean = spark.read.parquet(CLEAN_PATH).filter(
        F.col("is_fraud").isNotNull() & F.col("ts").isNotNull() & F.col("amount").isNotNull())
    data = add_features(clean)

    # 2. Time-based split
    train_all = data.filter(F.col("year") < TEST_FROM_YEAR)
    # Persist the test set: the user-history features need a sort of all rows per
    # user, which is expensive. Without persist, Spark would compute the test
    # features again for every model (GBT and Logistic Regression).
    test = data.filter(F.col("year") >= TEST_FROM_YEAR).persist(StorageLevel.MEMORY_AND_DISK)

    # 3. Class imbalance. Count the classes in the training period first.
    counts = {r["label"]: r["count"] for r in train_all.groupBy("label").count().collect()}
    n_fraud, n_legit = counts.get(1.0, 0), counts.get(0.0, 0)
    if n_fraud == 0 or n_legit == 0:
        raise ValueError(f"Training data needs both classes (fraud={n_fraud}, legit={n_legit})")

    # Keep every fraud, but at most NEG_PER_FRAUD non-frauds per fraud. This
    # makes training much faster and loses little: the extra non-frauds are
    # mostly "more of the same". The test set is NOT sampled.
    keep = min(1.0, NEG_PER_FRAUD * n_fraud / n_legit)
    train = train_all.filter((F.col("label") == 1.0) | (F.rand(SEED) < keep))
    # Weight so that both classes count equally in the loss function
    fraud_weight = (n_legit * keep) / n_fraud
    train = (train.withColumn("weight", F.when(F.col("label") == 1.0, fraud_weight).otherwise(1.0))
             .persist(StorageLevel.MEMORY_AND_DISK))

    print(f"[04_fraud_model] Train period: {n_fraud + n_legit:,} rows, {n_fraud:,} fraud "
          f"({n_fraud / (n_fraud + n_legit):.4%})")
    print(f"[04_fraud_model] Train after sampling: {train.count():,} rows "
          f"(kept {keep:.2%} of non-fraud, fraud weight {fraud_weight:.1f})")

    # Trees need maxBins >= number of categories (+1 for unseen values)
    n_categories = max(train.select(F.countDistinct(c)).first()[0] for c in CATEGORICAL)
    max_bins = max(32, n_categories + 2)

    # 4 + 5. Train both models and evaluate on the test set
    results, scored_gbt, thresholds_gbt, gbt_model = [], None, None, None
    for name, pipeline in [("GBT", gbt_pipeline(max_bins)), ("Logistic Regression", lr_pipeline())]:
        model = pipeline.fit(train)
        scored = score_test(model, test)
        thresholds = threshold_table(scored)
        metrics = evaluate(name, scored, thresholds)
        results.append(metrics)
        print(f"[04_fraud_model] {name}: ROC-AUC {metrics['auc']:.4f}, PR-AUC {metrics['pr_auc']:.4f}, "
              f"threshold {metrics['threshold']:.2f}, "
              f"precision {metrics['precision']:.4f}, recall {metrics['recall']:.4f} "
              f"(tp {metrics['tp']:,}, fp {metrics['fp']:,}, fn {metrics['fn']:,})")
        if name == "GBT":
            scored_gbt, thresholds_gbt, gbt_model = scored, thresholds, model
        else:
            scored.unpersist()

    # 6. Save. GBT is the main model: its numbers go to fraud_metrics.
    gbt_metrics = {k: v for k, v in results[0].items() if k != "model"}
    write_mongo(spark.createDataFrame([gbt_metrics]), "fraud_metrics")
    write_mongo(spark.createDataFrame(results), "fraud_models")
    write_mongo(spark.createDataFrame(thresholds_gbt), "fraud_thresholds")

    alerts = (scored_gbt.orderBy(F.col("score").desc()).limit(N_ALERTS)
              .select("ts", "user_id", "card_id", "amount", "channel", "mcc", "state",
                      "is_fraud", F.round("score", 4).alias("score")))
    write_mongo(alerts, "fraud_alerts")

    gbt_model.write().overwrite().save(MODEL_PATH)
    print(f"[04_fraud_model] Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()