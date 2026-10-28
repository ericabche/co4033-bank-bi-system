#!/usr/bin/env bash
# Copies data/transactions.csv into the HDFS raw layer.
set -euo pipefail
FILE=${1:-transactions.csv}

docker exec namenode hdfs dfs -mkdir -p /bank/raw/transactions
docker exec namenode hdfs dfs -put -f "/data/${FILE}" /bank/raw/transactions/
docker exec namenode hdfs dfs -ls -h /bank/raw/transactions
