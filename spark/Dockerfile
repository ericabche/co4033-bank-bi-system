# Spark image with numpy, which Spark MLlib (K-means, GBT) needs in Python.
FROM apache/spark:3.5.1-python3
USER root
# numpy 1.x: Spark 3.5 does not fully support numpy 2
RUN pip3 install --no-cache-dir "numpy==1.24.4"
USER spark