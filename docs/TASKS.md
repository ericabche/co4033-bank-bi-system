# Tasks and data contract

This file explains who does what, and exactly what data each part must deliver.
**Read the data contract before you start coding.** If every part uses the same
column and collection names, the pipeline and the dashboard fit together.

## Tasks

| Task | Owner | Code | Dashboard page | Report and slides |
|---|---|---|---|---|
| 0 | Erica | Docker, HDFS, MongoDB (done), report assembly | `overview.py` | Big data concepts, storage architecture, technologies |
| 1 | _open_ | `jobs/01_preprocess.py` | `pages/3_geography.py` | Dataset, preprocessing issues |
| 2 | _open_ | `jobs/02_descriptive.py`, `jobs/03_segmentation.py` | `pages/1_segments.py` | Analytics approach 1 |
| 3 | _open_ | `jobs/04_fraud_model.py` | `pages/2_fraud.py` | Analytics approach 2, evaluation, model comparison |

Each Python file starts with a description of what it should do. Write your name
in the table when you take a task.

## How the parts connect

```
01_preprocess  ──>  clean Parquet  ──>  02_descriptive  ──>  kpi_*, geo_*        ──>  Overview, Geography
                                   ──>  03_segmentation ──>  user_segments, ...  ──>  Segments
                                   ──>  04_fraud_model  ──>  fraud_*             ──>  Fraud
```

You do **not** have to wait for the others. Use the sample data
(`python3 scripts/make_sample.py`) and follow the contract below.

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
| `state` | string | `CA`, `ONLINE` | `ONLINE` for online purchases |
| `zip` | string | `91750.0` | may be empty |
| `mcc` | string | `5411` | merchant category code |
| `errors` | string | `Insufficient Balance,` | may be empty |
| `has_error` | int | `0` / `1` | |
| `is_refund` | int | `0` / `1` | `amount < 0` |
| `is_fraud` | int | `0` / `1` | label |

### MongoDB collections (database `bank_bi`)

| Collection | Made by | Used by | Fields |
|---|---|---|---|
| `kpi_monthly` | 02 | Overview | `year, month, n_transactions, total_amount, avg_amount, active_users, n_fraud, fraud_rate` |
| `kpi_channel` | 02 | Overview | `year, channel, n_transactions, total_amount, n_fraud` |
| `geo_state` | 02 | Geography | `year, state, n_transactions, total_amount, n_fraud` |
| `geo_mcc` | 02 | Geography | `year, mcc, n_transactions, total_amount, avg_amount, n_fraud` |
| `user_segments` | 03 | Segments | `user_id, segment, n_tx, avg_amount, total_amount, online_share, n_categories, n_merchants, active_days` |
| `segment_profiles` | 03 | Segments | `segment, n_users` + the average of each feature above |
| `fraud_metrics` | 04 | Fraud | `auc, pr_auc, precision, recall, threshold, tp, fp, fn` (one row) |
| `fraud_alerts` | 04 | Fraud | `ts, user_id, card_id, amount, channel, mcc, state, is_fraud, score` |

Need a new field or collection? Add it and update this table in the same pull request.
Need to change or remove one? Ask the group first.

## Checklists ("done" means all boxes are ticked)

### Task 1 – Preprocessing + Geography
- [ ] Output matches the clean Parquet schema exactly
- [ ] Row counts before and after cleaning are printed
- [ ] Works on the full 24M-row dataset
- [ ] Geography page: map by state, top merchant categories, at least 2 filters
- [ ] Report: dataset description and preprocessing problems (with examples)

### Task 2 – Descriptive analytics + K-means + Segments
- [ ] All four `kpi_*` / `geo_*` collections match the contract
- [ ] K-means tested for K = 3–6, silhouette scores saved
- [ ] `user_segments` and `segment_profiles` match the contract
- [ ] Segments page: segment profiles, scatter plot, at least 2 interactive features
- [ ] Report: approach 1, choice of K, description of each segment

### Task 3 – Fraud model + Fraud page
- [ ] Time-based train/test split (before 2018 / 2018 and later)
- [ ] Class imbalance handled (class weights)
- [ ] ROC-AUC, PR-AUC, precision and recall reported
- [ ] Compared with at least one other model
- [ ] Fraud page: metrics, score distribution, high-risk table, threshold slider, CSV export
- [ ] Report: approach 2, evaluation, model comparison

### Task 0 – Infrastructure + Overview + report
- [x] Docker, HDFS, Spark and MongoDB running
- [ ] Full dataset uploaded to HDFS
- [ ] Overview page: KPI cards, monthly trend, channel mix, year filter
- [ ] Report template, assembly and proofreading
- [ ] Demo video (20–30 min) edited

## Useful helpers

- `jobs/common.py`: `get_spark(name)`, `write_mongo(df, collection)`, `RAW_PATH`, `CLEAN_PATH`
- `dashboard/db.py`: `load(collection)` returns a pandas DataFrame, `year_filter(df, key)` adds a year filter
- Run one job: `./scripts/run_pipeline.sh 03_segmentation.py`
- See Spark jobs while they run: http://localhost:8080
