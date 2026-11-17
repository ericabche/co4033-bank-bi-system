"""Step 3 - Customer segmentation with Spark MLlib K-means."""

from pyspark import StorageLevel
from pyspark.sql import functions as F
from pyspark.sql import Window
import math
from pyspark.sql.types import (
    StructType,
    StructField,
    IntegerType,
    DoubleType,
    LongType,
)
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator

from common import get_spark, CLEAN_PATH, write_mongo


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

K_VALUES = (3, 4, 5, 6)
RANDOM_SEED = 36

SILHOUETTE_PATH = (
    "hdfs://namenode:9000/bank/analytics/segmentation/silhouette_scores"
)

FEATURE_COLUMNS = [
    "n_tx",
    "avg_amount",
    "total_amount",
    "online_share",
    "n_categories",
    "n_merchants",
    "active_days",
]


def customer_features(clean):
    """One row per customer; refunds and missing distinct values are excluded."""
    return clean.filter(F.col("is_refund") == 0).groupBy("user_id").agg(
        F.count("*").alias("n_tx"),
        F.avg("amount").alias("avg_amount"),
        F.sum("amount").alias("total_amount"),
        F.avg((F.col("channel") == "Online").cast("double")).alias("online_share"),
        F.size(F.collect_set("mcc")).cast("long").alias("n_categories"),
        F.size(F.collect_set("merchant_id")).cast("long").alias("n_merchants"),
        F.size(F.collect_set(F.to_date("ts"))).cast("long").alias("active_days"),
    ).select("user_id", *FEATURE_COLUMNS)


def select_best_score(rows):
    """Compare full precision scores, with smaller K winning an exact tie."""
    return max(rows, key=lambda row: (row[1], -row[0]))


def number_by_spending(predictions):
    """Order segment IDs by mean customer spending, highest first."""
    mapping = (predictions.groupBy("prediction")
               .agg(F.avg("total_amount").alias("spending"))
               .withColumn("segment", F.row_number().over(
                   Window.orderBy(F.desc("spending"), "prediction")) - 1)
               .select("prediction", "segment"))
    return predictions.join(F.broadcast(mapping), "prediction")


def main():
    spark = get_spark("03-segmentation")
    scaled_features = None
    users = None

    try:
        # ----------------------------------------------------
        # 1. Read clean data and build customer-level features
        # ----------------------------------------------------

        print(f"Reading clean data from: {CLEAN_PATH}")

        transactions = spark.read.parquet(CLEAN_PATH)

        users = customer_features(transactions).persist(StorageLevel.MEMORY_AND_DISK)

        n_users = users.count()

        print(f"Number of customers: {n_users:,}")

        if n_users < max(K_VALUES):
            raise ValueError(
                f"Not enough customers ({n_users}) to test K={K_VALUES}."
            )

        if users.select(*FEATURE_COLUMNS).distinct().count() < max(K_VALUES):
            raise ValueError("Need at least 6 distinct customer feature vectors.")
        for column in FEATURE_COLUMNS:
            if users.filter(F.col(column).isNull() | F.isnan(column)
                            | (F.abs(F.col(column)) == float("inf"))).limit(1).count():
                raise ValueError(f"Non-finite customer feature: {column}")

        print("\nCustomer feature schema:")
        users.printSchema()

        # ----------------------------------------------------
        # 2. Assemble and standardize numerical features
        # ----------------------------------------------------

        assembler = VectorAssembler(
            inputCols=FEATURE_COLUMNS,
            outputCol="raw_features",
            handleInvalid="error",
        )

        assembled = assembler.transform(users)

        scaler = StandardScaler(
            inputCol="raw_features",
            outputCol="scaled_features",
            withStd=True,
            withMean=True,
        )

        scaler_model = scaler.fit(assembled)

        scaled_features = (
            scaler_model
            .transform(assembled)
            .select("user_id", *FEATURE_COLUMNS, "scaled_features")
            .persist(StorageLevel.MEMORY_AND_DISK)
        )

        # Materialize the cached data before running K-means repeatedly.
        scaled_features.count()

        # ----------------------------------------------------
        # 3. Evaluate K = 3, 4, 5, 6 using silhouette score
        # ----------------------------------------------------

        evaluator = ClusteringEvaluator(
            featuresCol="scaled_features",
            predictionCol="prediction",
            metricName="silhouette",
            distanceMeasure="squaredEuclidean",
        )

        score_rows = []
        best_model, best_score = None, None

        print("\n=== K-MEANS MODEL COMPARISON ===")

        for k in K_VALUES:
            print(f"\nTraining K-means with K={k}...")

            kmeans = KMeans(
                k=k,
                seed=RANDOM_SEED,
                featuresCol="scaled_features",
                predictionCol="prediction",
                maxIter=100,
                tol=1e-4,
            )

            model = kmeans.fit(scaled_features)
            predictions = model.transform(scaled_features)

            actual_clusters = predictions.select(
                "prediction"
            ).distinct().count()

            if actual_clusters != k:
                raise RuntimeError(
                    f"K={k} produced {actual_clusters} clusters; expected {k}."
                )

            silhouette = float(evaluator.evaluate(predictions))
            if not math.isfinite(silhouette):
                raise ValueError(f"Non-finite silhouette for K={k}")
            if best_score is None or silhouette > best_score:
                best_model, best_score = model, silhouette

            score_rows.append(
                (
                    int(k),
                    silhouette,
                    int(n_users),
                    int(actual_clusters),
                    int(RANDOM_SEED),
                )
            )

            print(
                f"K={k} | "
                f"Actual clusters={actual_clusters} | "
                f"Silhouette={silhouette:.6f}"
            )

        # ----------------------------------------------------
        # 4. Save silhouette scores to HDFS for the report
        # ----------------------------------------------------

        score_schema = StructType([
            StructField("k", IntegerType(), False),
            StructField("silhouette_score", DoubleType(), False),
            StructField("n_users", LongType(), False),
            StructField("actual_clusters", IntegerType(), False),
            StructField("seed", IntegerType(), False),
        ])

        score_df = spark.createDataFrame(
            score_rows,
            schema=score_schema,
        )

        (
            score_df
            .orderBy("k")
            .coalesce(1)
            .write
            .mode("overwrite")
            .option("header", True)
            .csv(SILHOUETTE_PATH)
        )

        print("\n=== SILHOUETTE SCORES ===")
        score_df.orderBy("k").show(truncate=False)

        print(f"Silhouette scores saved to: {SILHOUETTE_PATH}")

        # Select the highest silhouette score.
        # In case of a tie, choose the smaller K.
        best_row = select_best_score(score_rows)

        best_k = best_row[0]

        print(
            f"\nSelected K={best_k} "
            f"with silhouette score={best_row[1]:.6f}"
        )

        # ----------------------------------------------------
        # 5. Reuse the evaluated model with the selected K
        # ----------------------------------------------------

        final_model = best_model
        final_predictions = final_model.transform(scaled_features)

        # One row per customer.
        user_segments = number_by_spending(final_predictions).select(
            F.col("user_id"),
            F.col("segment").cast("int"),
            *[F.col(column) for column in FEATURE_COLUMNS],
        )

        # ----------------------------------------------------
        # 6. Create segment profiles
        # ----------------------------------------------------

        profile_aggregations = [
            F.count("*").cast("long").alias("n_users")
        ]

        for column in FEATURE_COLUMNS:
            profile_aggregations.append(
                F.avg(F.col(column)).alias(column)
            )

        segment_profiles = (
            user_segments
            .groupBy("segment")
            .agg(*profile_aggregations)
            .orderBy("segment")
        )

        # ----------------------------------------------------
        # 7. Write results to MongoDB
        # ----------------------------------------------------

        print("\nWriting user_segments to MongoDB...")
        write_mongo(user_segments, "user_segments")

        print("Writing segment_profiles to MongoDB...")
        write_mongo(segment_profiles, "segment_profiles")
        mongo_scores = score_df.withColumnRenamed("silhouette_score", "silhouette").withColumn(
            "chosen", F.col("k") == best_k)
        write_mongo(mongo_scores, "segment_k_scores")

        # ----------------------------------------------------
        # 8. Print final results
        # ----------------------------------------------------

        print("\n=== SEGMENTATION COMPLETED ===")

        print("Selected K:", best_k)
        print("Total customers:", user_segments.count())
        print("Total segments:", segment_profiles.count())

        print("\n=== CUSTOMER DISTRIBUTION ===")
        (
            user_segments
            .groupBy("segment")
            .count()
            .orderBy("segment")
            .show(truncate=False)
        )

        print("\n=== SEGMENT PROFILES ===")
        segment_profiles.show(truncate=False)

        print("\nData written to MongoDB database: bank_bi")
        print("Collections: user_segments, segment_profiles, segment_k_scores")

    finally:
        if scaled_features is not None:
            scaled_features.unpersist()
        if users is not None:
            users.unpersist()

        spark.stop()


if __name__ == "__main__":
    main()
