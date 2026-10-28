"""Step 3 – Analytics approach 1: customer segmentation with K-means.   Owner: Task 2

Reads:  CLEAN_PATH (Parquet from 01_preprocess.py)
Writes: MongoDB collections user_segments, segment_profiles
        (exact fields are listed in docs/TASKS.md – the Segments page
        depends on them)

What to do:
  1. Build one row per customer (user_id) with features such as:
     n_tx, avg_amount, total_amount, online_share, n_categories,
     n_merchants, active_days.
  2. Scale the features (StandardScaler) – K-means is sensitive to scale.
  3. Train K-means (Spark MLlib). Try K = 3, 4, 5, 6 and compare the
     silhouette score (ClusteringEvaluator). Save the scores for the report.
  4. user_segments:    one row per user with its segment and features.
  5. segment_profiles: one row per segment with n_users and average features.
  6. Give each segment a short human name in the report
     (e.g. "Frequent online shoppers").

Run: ./scripts/run_pipeline.sh 03_segmentation.py
"""
from pyspark.sql import functions as F  # noqa: F401
from common import get_spark, CLEAN_PATH, write_mongo  # noqa: F401

spark = get_spark("03-segmentation")

# TODO: implement the steps above
