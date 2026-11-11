"""Shared settings for all Spark jobs."""
from pyspark.sql import SparkSession

HDFS = "hdfs://namenode:9000"
RAW_PATH = f"{HDFS}/bank/raw/transactions"       # CSV as uploaded
CLEAN_PATH = f"{HDFS}/bank/clean/transactions"   # Parquet after preprocessing
MONGO_URI = "mongodb://mongo:27017"
MONGO_DB = "bank_bi"

MONGO_PACKAGE = "org.mongodb.spark:mongo-spark-connector_2.12:10.3.0"


def get_spark(app_name: str) -> SparkSession:
    return (
        SparkSession.builder.appName(app_name)
        .config("spark.hadoop.dfs.replication", "1")
        .config("spark.mongodb.write.connection.uri", MONGO_URI)
        .config("spark.sql.shuffle.partitions", "64")
        .getOrCreate()
    )


def write_mongo(df, collection: str, mode: str = "overwrite"):
    """Write a (small, aggregated) DataFrame to MongoDB for the dashboard."""
    (
        df.write.format("mongodb")
        .mode(mode)
        .option("database", MONGO_DB)
        .option("collection", collection)
        .save()
    )
