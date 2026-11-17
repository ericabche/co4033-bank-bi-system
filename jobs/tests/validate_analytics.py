"""Small local Spark tests. Never reads HDFS or writes MongoDB.

Run: spark-submit --master local[2] jobs/tests/validate_analytics.py
"""
import importlib.util
from pathlib import Path
import sys
import unittest

from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_job(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class AnalyticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = (SparkSession.builder.master("local[2]").appName("analytics-tests")
                     .config("spark.sql.shuffle.partitions", "2").getOrCreate())
        cls.spark.sparkContext.setLogLevel("ERROR")
        cls.descriptive = load_job("02_descriptive")
        cls.segmentation = load_job("03_segmentation")

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def fixture(self):
        return self.spark.createDataFrame([
            (2020, 1, "u1", "c1", 10.0, "Online", "ONLINE", "5411", 0, 0, "m1", "2020-01-01"),
            (2020, 1, "u1", "c2", 30.0, "Chip", "CA", "5411", 1, 0, "m2", "2020-01-01"),
            (2020, 1, "u2", "c1", 20.0, "Swipe", None, None, 0, 0, None, "2020-01-02"),
            (2020, 1, "u3", "c1", -5.0, "Chip", "CA", "5411", 1, 1, "m1", "2020-01-03"),
        ], "year int, month int, user_id string, card_id string, amount double, channel string, "
           "state string, mcc string, is_fraud int, is_refund int, merchant_id string, ts string")

    def test_descriptive_population_and_totals(self):
        purchases = self.descriptive.purchases_only(self.fixture())
        row = self.descriptive.kpi_monthly(purchases).first()
        self.assertEqual((row.n_transactions, row.active_users, row.n_fraud), (3, 2, 1))
        self.assertAlmostEqual(row.total_amount, 60)
        self.assertAlmostEqual(row.avg_amount, 20)
        self.assertAlmostEqual(row.fraud_rate, 1 / 3)
        for build in [self.descriptive.kpi_channel, self.descriptive.geo_state, self.descriptive.geo_mcc]:
            rows = build(purchases).collect()
            self.assertEqual(sum(r.n_transactions for r in rows), 3)
            self.assertEqual(sum(r.n_fraud for r in rows), 1)
            self.assertAlmostEqual(sum(r.total_amount for r in rows), 60)
        self.assertIn("Unknown", [r.state for r in self.descriptive.geo_state(purchases).collect()])

    def test_customer_features_multiple_cards_refunds_and_nulls(self):
        rows = {r.user_id: r for r in self.segmentation.customer_features(self.fixture()).collect()}
        self.assertEqual(set(rows), {"u1", "u2"})
        user = rows["u1"]
        self.assertEqual((user.n_tx, user.total_amount, user.avg_amount), (2, 40, 20))
        self.assertEqual((user.online_share, user.n_categories, user.n_merchants, user.active_days),
                         (0.5, 1, 2, 1))
        self.assertEqual((rows["u2"].n_categories, rows["u2"].n_merchants), (0, 0))

    def test_near_tie_and_exact_tie(self):
        choose = self.segmentation.select_best_score
        self.assertEqual(choose([(3, .512341), (4, .512349)])[0], 4)
        self.assertEqual(choose([(4, .5), (3, .5)])[0], 3)

    def test_segment_numbers_follow_average_spending(self):
        rows = self.spark.createDataFrame([(8, 100.0), (8, 300.0), (1, 20.0)],
                                          "prediction int, total_amount double")
        mapped = self.segmentation.number_by_spending(rows).collect()
        self.assertEqual({r.prediction: r.segment for r in mapped}, {8: 0, 1: 1})

    def test_small_kmeans_smoke(self):
        # 18 distinct vectors in three well separated groups.
        users = self.spark.createDataFrame([(float(g * 100 + i), float(g * 80 + i))
                                           for g in range(3) for i in range(6)], "x double, y double")
        assembled = VectorAssembler(inputCols=["x", "y"], outputCol="raw").transform(users)
        scaled = StandardScaler(inputCol="raw", outputCol="features", withMean=True).fit(assembled).transform(assembled)
        prediction = KMeans(k=3, seed=36, maxIter=20).fit(scaled).transform(scaled)
        self.assertEqual(prediction.select("prediction").distinct().count(), 3)
        self.assertGreater(ClusteringEvaluator().evaluate(prediction), .9)


if __name__ == "__main__":
    unittest.main()
