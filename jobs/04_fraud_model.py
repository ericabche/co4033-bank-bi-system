"""Step 4 – Analytics approach 2 (predictive): fraud detection.   Owner: Task 3

Reads:  CLEAN_PATH (Parquet from 01_preprocess.py)
Writes: MongoDB collections fraud_metrics, fraud_alerts
        (exact fields are listed in docs/TASKS.md – the Fraud page
        depends on them)
        Trained model -> hdfs://namenode:9000/bank/models/fraud_gbt

What to do:
  1. Features that are known at the time of the transaction, e.g.:
     amount, hour of day, channel, mcc, has_error,
     amount compared with the user's earlier average,
     seconds since the user's previous transaction (use a Window).
  2. Split by time, not randomly: train on years before 2018,
     test on 2018 and later. This avoids data leakage.
  3. Only ~0.1 % is fraud. Use class weights (weightCol), otherwise the
     model just predicts "not fraud" for everything.
  4. Train a GBTClassifier (Spark MLlib) in a Pipeline with StringIndexer
     and VectorAssembler.
  5. Evaluate on the test set: ROC-AUC, PR-AUC, precision and recall.
     Accuracy is misleading here – do not use it as the main metric.
  6. Compare with at least one other model (Random Forest or Logistic
     Regression) and put the table in the report.
  7. fraud_metrics: one row with the evaluation numbers.
  8. fraud_alerts:  the ~5000 test transactions with the highest score.

Run: ./scripts/run_pipeline.sh 04_fraud_model.py
"""
from pyspark.sql import functions as F, Window  # noqa: F401
from common import get_spark, CLEAN_PATH, write_mongo  # noqa: F401

spark = get_spark("04-fraud-model")

# TODO: implement the steps above
