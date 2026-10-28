#!/usr/bin/env bash
# Copies one CSV from data/ into the HDFS raw layer, replacing what was there.
# Usage: ./scripts/upload_to_hdfs.sh                          (real data)
#        ./scripts/upload_to_hdfs.sh sample_transactions.csv  (test data)
set -euo pipefail
FILE=${1:-transactions.csv}

docker exec namenode hdfs dfs -mkdir -p /bank/raw/transactions
# Remove old files so Spark never reads real and sample data together
docker exec namenode hdfs dfs -rm -r -f -skipTrash "/bank/raw/transactions/*"
docker exec namenode hdfs dfs -put -f "/data/${FILE}" /bank/raw/transactions/
docker exec namenode hdfs dfs -ls -h /bank/raw/transactions
