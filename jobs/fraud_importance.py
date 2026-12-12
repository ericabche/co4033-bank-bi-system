"""Prints the feature importances of the saved GBT fraud model.

Reads the model that 04_fraud_model.py saved in HDFS (no training, runs in seconds)
and writes the result to MongoDB collection fraud_feature_importance.

Run:  ./scripts/run_pipeline.sh fraud_importance.py
"""
from __future__ import annotations
from pyspark.ml import PipelineModel
from pyspark.ml.classification import GBTClassificationModel

from common import HDFS, get_spark, write_mongo

MODEL_PATH = f"{HDFS}/bank/models/fraud_gbt"


def main() -> None:
    spark = get_spark("fraud-importance")
    model = PipelineModel.load(MODEL_PATH)

    gbt = [s for s in model.stages if isinstance(s, GBTClassificationModel)][0]
    # The assembler lists the features in the same order as the importance vector.
    assembler = [s for s in model.stages if s.__class__.__name__ == "VectorAssembler"][0]
    names = [c.replace("_idx", "") for c in assembler.getInputCols()]
    values = [float(v) for v in gbt.featureImportances.toArray()]

    rows = sorted(zip(names, values), key=lambda r: r[1], reverse=True)
    print("[fraud_importance] feature, importance (sums to 1)")
    for name, value in rows:
        print(f"[fraud_importance] {name:22s} {value:.3f}")

    write_mongo(spark.createDataFrame([{"feature": n, "importance": v} for n, v in rows]),
                "fraud_feature_importance")
    print("[fraud_importance] Saved to fraud_feature_importance.")


if __name__ == "__main__":
    main()
