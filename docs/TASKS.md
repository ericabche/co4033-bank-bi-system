# Tasks and data contract

This file explains who does what, and exactly what data each part must deliver.
**Read the data contract before you start coding.** If every part uses the same
column and collection names, the pipeline and the dashboard fit together.

## Tasks

| Task | Owner | Code | Dashboard page | Report and slides |
|---|---|---|---|---|
| 0 | Erica Bich Che | Docker, HDFS, MongoDB, report assembly | `overview.py` | Big data concepts, storage architecture, technologies |
| 1 | Nguyễn Trần Hoàng Minh | `jobs/01_preprocess.py` | `pages/3_geography.py` | Dataset, preprocessing issues |
| 2 | Dương Bảo Long | `jobs/02_descriptive.py`, `jobs/03_segmentation.py` | `pages/1_segments.py` | Analytics approach 1 |
| 3 | Jimmy Bui | `jobs/04_fraud_model.py` | `pages/2_fraud.py` | Analytics approach 2, evaluation, model comparison |

Each Python file starts with a description of what it should do.

## How the parts connect

```
01_preprocess  ──>  clean Parquet  ──>  02_descriptive  ──>  kpi_*, geo_*        ──>  Overview, Geography
                                   ──>  03_segmentation ──>  user_segments, ...  ──>  Segments
                                   ──>  04_fraud_model  ──>  fraud_*             ──>  Fraud
```

The clean Parquet data is ready on the full dataset, and job 04 has run on it.
The code for jobs 02 and 03 is done and tested on sample data; the next step is
to run them on the full dataset. To build a dashboard page before your job is ready, fill MongoDB
with fake data: `docker compose exec dashboard python seed_demo_data.py`.

## Data contract

### Clean Parquet schema (output of `01_preprocess.py`)

Path: `hdfs://namenode:9000/bank/clean/transactions`, partitioned by `year` and `month`.

| Column | Type | Example | Notes |
|---|---|---|---|
| `user_id` | string | `"42"` | |
| `card_id` | string | `"1"` | |
| `ts` | timestamp | `2015-03-01 06:21:00` | Year + Month + Day + Time |
| `year` | int | `2015` | partition column |
| `month` | int | `3` | partition column |
| `amount` | double | `134.09` | `$` removed; negative = refund |
| `channel` | string | `Chip`, `Swipe`, `Online` | |
| `merchant_id` | string | `"3527213246127876953"` | |
| `city` | string | `La Verne` | |
| `state` | string | `CA`, `ONLINE`, `Italy` | `ONLINE` for online purchases; country name for merchants outside the US |
| `zip` | string | `91750.0` | may be empty |
| `mcc` | string | `5411` | merchant category code |
| `errors` | string | `Insufficient Balance,` | may be empty |
| `has_error` | int | `0` / `1` | |
| `is_refund` | int | `0` / `1` | `amount < 0` |
| `is_fraud` | int | `0` / `1` | label |

**Full dataset:** 24,386,834 rows after cleaning (66 removed), 385 MB as Parquet
(2.2 GB as CSV), one file per month. Swipe 63.1 %, Chip 25.8 %, Online 11.1 %.
Fraud: 29,757 rows = **0.12 %**.

### MongoDB collections (database `bank_bi`)

| Collection | Made by | Used by | Fields |
|---|---|---|---|
| `kpi_monthly` | 02 | Overview | `year, month, n_transactions, total_amount, avg_amount, active_users, n_fraud, fraud_rate` |
| `kpi_channel` | 02 | Overview | `year, channel, n_transactions, total_amount, n_fraud` |
| `geo_state` | 02 | Geography | `year, state, n_transactions, total_amount, n_fraud` |
| `geo_mcc` | 02 | Geography | `year, mcc, n_transactions, total_amount, avg_amount, n_fraud` |
| `user_segments` | 03 | Segments | `user_id, segment, n_tx, avg_amount, total_amount, online_share, n_categories, n_merchants, active_days` (segment 0 = highest average total amount) |
| `segment_profiles` | 03 | Segments | `segment, n_users` + the average of each feature above |
| `segment_k_scores` | 03 | Segments | `k, silhouette, chosen` (one row per tested K = 3–6; `chosen` is true for the K that is used) |
| `fraud_metrics` | 04 | Fraud | `auc, pr_auc, precision, recall, threshold, tp, fp, fn` (one row, GBT at its best-F1 threshold) |
| `fraud_models` | 04 | Fraud | `model, auc, pr_auc, threshold, precision, recall, tp, fp, fn` (one row per model) |
| `fraud_thresholds` | 04 | Fraud | `threshold, precision, recall, tp, fp, fn` (one row per threshold 0.00–0.99, GBT) |
| `fraud_alerts` | 04 | Fraud | `ts, user_id, card_id, amount, channel, mcc, state, is_fraud, score` (5,000 highest scores) |

Need a new field or collection? Add it and update this table in the same pull request.
Need to change or remove one? Ask the group first.

### Long branch integration notes

Jobs 02 and 03 exclude refunds; their counts and fraud rates describe purchases.
`segment_profiles` uses the original feature names without a `mean_` prefix.
This branch's job 03 uses StandardScaler on raw features with seed 36; it does
not use the log transformation of main's published run. The published segment
names/results must therefore be revalidated before applying them to this model.
`segment_k_scores` also includes `n_users, actual_clusters, seed`. Scores are
exported as CSV under `/bank/analytics/segmentation/silhouette_scores` on HDFS.
See [LONG_ANALYTICS.md](LONG_ANALYTICS.md) for isolated tests and integration.

## Checklists ("done" means all boxes are ticked)

### Task 1 – Preprocessing + Geography (Minh)
- [x] Output matches the clean Parquet schema exactly
- [x] Row counts before and after cleaning are printed
- [x] Works on the full 24M-row dataset (13/13 validation checks pass)
- [x] Edge-case test (12/12 pass) and production validator in `jobs/tests/`
- [x] Geography page: map by state, top merchant categories, at least 2 filters (tested with sample data)
- [ ] Geography page checked with real data from job 02
- [ ] Report: dataset description and preprocessing problems (with examples)

### Task 2 – Descriptive analytics + K-means + Segments (Long)
- [x] All four `kpi_*` / `geo_*` collections match the contract
- [x] K-means tested for K = 3–6, silhouette scores saved (`segment_k_scores`)
- [x] `user_segments` and `segment_profiles` match the contract
- [x] Segments page: segment profiles, scatter plot, at least 2 interactive features (tested with sample data)
- [ ] Jobs 02 and 03 run on the full dataset
- [ ] Each segment has a short name (e.g. "frequent online shoppers")
- [ ] Report: approach 1, choice of K, description of each segment

### Task 3 – Fraud model + Fraud page (Jimmy B)
- [x] Time-based train/test split (before 2018 / 2018 and later)
- [x] Class imbalance handled (sampling + class weights)
- [x] ROC-AUC, PR-AUC, precision and recall computed (at best-F1 threshold)
- [x] Compared with at least one other model (Logistic Regression)
- [x] Fraud page: metrics, score distribution, high-risk table, threshold slider, CSV export
- [x] Runs on the full dataset
- [ ] Report: approach 2, evaluation, model comparison

### Task 0 – Infrastructure + Overview + report (Erica)
- [x] Docker, HDFS, Spark and MongoDB running
- [x] Full dataset uploaded to HDFS
- [x] Overview page: KPI cards, monthly trend, channel mix, year filter
- [x] Report template in Overleaf
- [ ] Overview page tested with real data from job 02
- [ ] Report assembly and proofreading
- [ ] Demo video (20–30 min) edited

## Useful helpers

- `jobs/common.py`: `get_spark(name)`, `write_mongo(df, collection)`, `HDFS`, `RAW_PATH`, `CLEAN_PATH`
- `dashboard/db.py`: `load(collection)` returns a pandas DataFrame, `year_filter(df, key)` adds a year filter
- `dashboard/seed_demo_data.py`: fills MongoDB with fake data for all collections
- Run one job: `./scripts/run_pipeline.sh 03_segmentation.py`
- Run two jobs: `./scripts/run_pipeline.sh "02_descriptive.py 03_segmentation.py"`
- Test preprocessing: see the top of `jobs/tests/validate_preprocess_edge_test.py`
- See Spark jobs while they run: http://localhost:8080 (the running job: http://localhost:4040)
- Spark jobs on the full dataset need about 15 GB free disk space (Spark writes big temporary files)
- After `git pull`: run `docker compose up -d --build` if `spark/Dockerfile` or `dashboard/requirements.txt` changed
- Need a new Python package in a Spark job? Add it to `spark/Dockerfile` (numpy and pandas are already there)
- Errors like "No space left", "Input/output error" or "ModuleNotFoundError": see Troubleshooting in `README.md`

## Deadlines

| Date | What |
|---|---|
| ~~Fri 13 Nov~~ | ~~Preprocessing done~~ ✅ |
| Fri 20 Nov | Everyone sends Erica 3–4 slides about their part (what you did + first results) |
| Mon 23 Nov, morning | Erica uploads the presentation PDF to LMS |
| **Tue 24 Nov, 9:00** | **In-progress presentation** (C5-502, 20 min, ~5 min each) |
| Fri 20 Nov | Jobs 02 and 03 run on the full dataset, all four pages checked with real data |
| 6 Dec | Dashboard pages with real data, 6+ features in total |
| 13 Dec | Report sections in Overleaf and final slides done |
| 20 Dec, 23:00 | Final submission: report, slides and demo video (check with the lecturer if it is 13 or 20 Dec) |
