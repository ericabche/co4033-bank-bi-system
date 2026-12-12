#!/usr/bin/env bash
# Runs all Spark jobs in order on the cluster.
# Usage: ./scripts/run_pipeline.sh            (all steps)
#        ./scripts/run_pipeline.sh 03_segmentation.py   (one step)
# Executor memory 3g: the worker has 4g in total (docker-compose.yml).
# The default (1g) is too little for the fraud job on the full dataset.
# Fraud experiment: NEG_PER_FRAUD=10 EXPERIMENT=1 ./scripts/run_pipeline.sh 04_fraud_model.py
set -euo pipefail

PACKAGES="org.mongodb.spark:mongo-spark-connector_2.12:10.3.0"
JOBS=${1:-"01_preprocess.py 02_descriptive.py 03_segmentation.py 04_fraud_model.py"}

for job in $JOBS; do
  echo "=== Running $job ==="
  docker exec -e NEG_PER_FRAUD="${NEG_PER_FRAUD:-50}" -e EXPERIMENT="${EXPERIMENT:-0}" \
    -w /opt/jobs spark-master /opt/spark/bin/spark-submit \
    --master spark://spark-master:7077 \
    --packages "$PACKAGES" \
    --conf spark.jars.ivy=/tmp/.ivy \
    --py-files /opt/jobs/common.py \
    --driver-memory 2g \
    --executor-memory 3g \
    "/opt/jobs/$job"
done