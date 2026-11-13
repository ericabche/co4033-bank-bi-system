# Spark image with numpy and pandas, which Spark MLlib (K-means, GBT) needs in Python.
FROM apache/spark:3.5.1-python3
USER root
# numpy 1.x: Spark 3.5 does not fully support numpy 2.
# pandas: pyspark.ml.functions (vector_to_array) imports it.
# pandas 2.0.3 is the last version that works with numpy 1.24.
RUN pip3 install --no-cache-dir "numpy==1.24.4" "pandas==2.0.3"
USER spark