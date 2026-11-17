# Long: descriptive analytics and customer segmentation

## Scope and definitions

Job 02 supplies Overview and Geography. Job 03 supplies Segments. Both read
`hdfs://namenode:9000/bank/clean/transactions` independently and exclude refunds.
Zero-value purchases, error-marked transactions and labelled fraud remain included.
Monthly active users count distinct purchasers in that month, not distinct users
across a year. State describes the merchant, not customer residence.

K-means uses seven features across the entire observation period: transaction
count, average and total purchase amount, online share, distinct MCCs, merchants
and active dates. All cards of one user are combined. Missing MCC/merchant values
do not count as distinct values. Customers with only refunds are absent.

The current implementation standardizes raw features (mean centering and unit
standard deviation), without log transformation. It compares K=3..6 using squared
Euclidean silhouette, seed 36, and reuses the winning model. Exact score ties
prefer smaller K. Features overlap in information and can reflect observation
length; do not interpret clusters as income or demographic groups. Check outliers
and stability before assigning business names. Segment IDs rank mean total
customer spending; segment 0 is highest. No real results are claimed here.

## Small tests without production data

Use a healthy Docker installation first. The test constructs four transactions
and a small synthetic ML table in memory; it never reads HDFS or writes MongoDB.

```bash
docker exec -w /opt/jobs spark-master /opt/spark/bin/spark-submit --master 'local[2]' /opt/jobs/tests/validate_analytics.py
```

Streamlit tests use in-memory profiles and never contact MongoDB:

```bash
docker compose exec dashboard python -m unittest discover -s tests -p test_segments.py
```

Build the shared Spark image with pinned numpy/pandas dependencies first:

```bash
docker compose up -d --build spark-master spark-worker
```

Check dependencies on master and worker before running ML jobs:

```bash
docker exec spark-master python3 -c "import numpy; print(numpy.__version__)"
docker exec spark-worker python3 -c "import numpy; print(numpy.__version__)"
```

Both services use `spark/Dockerfile`, so the driver and executors have the same
dependencies. Rebuild after changing this file.

## Real integration (writes results)

Only after the small tests pass and the full clean dataset is confirmed:

```bash
./scripts/run_pipeline.sh "02_descriptive.py 03_segmentation.py"
```

This overwrites the four descriptive and three segmentation collections in
`bank_bi`, and the silhouette CSV directory. It does not run preprocessing or fraud.
For each year, descriptive collections must agree on counts, fraud counts and
purchase amounts (allowing rounding). Segment profile sizes must sum to the
customer count; every user must have one segment and exactly one K must be chosen.

Open http://localhost:8501 and select Segments. Check segment/minimum-transaction
filters, X/Y selectors, log scales, empty results and CSV. KPI/profile charts use
all customers; filters apply to scatter and customer table. Mongo reads cache for
300 seconds: clear Streamlit cache or wait after a job finishes.

Demo seeding replaces collections, so use a separate demo database:

```bash
docker compose exec -e MONGO_DB=bank_bi_demo dashboard python seed_demo_data.py
```

The normal dashboard still reads `bank_bi`. To preview the separate demo, run a
second Streamlit instance with `MONGO_DB=bank_bi_demo` on another port, or configure
an isolated dashboard environment. Demo scores are fabricated, never report results.

## Report and slides evidence to collect

- Purchase count and coverage dates; preprocessing counts are a different population.
- K=3..6 scores, chosen K, seed and feature preparation.
- Real cluster sizes/profiles and descriptive business names justified by them.
- Screenshots showing filters and CSV; limitations from outliers, correlated
  features and different customer observation lengths.

Suggested four slides: pipeline and definitions; feature/scaling method; actual
K comparison and segment profiles; dashboard and limitations. Fill results only
after a successful full-data run.
