# Bank BI – Big Data Analytics for Card Transactions

A BI system for card transactions with two analytics approaches and four dashboard pages.

Course project for **CO4033 Big Data Analytics and Business Intelligence**,
Ho Chi Minh City University of Technology (HCMUT), semester 261 (2026–2027).

**Group 2 – Topic: Banking**

| Student ID | Name |
|---|---|
| 2352687 | Dương Bảo Long |
| 2352756 | Nguyễn Trần Hoàng Minh |
| 2660019 | Jimmy Bui |
| 2660020 | Erica Bich Che |

**Status:** In progress – final submission due 20 December 2026.

> **Note:** The images below are early sketches of the planned design,
> not screenshots of the finished system. All numbers are sample values.

## Architecture

![System architecture](docs/images/architecture.png)

Data flows from top to bottom through layers that each have one job.
The raw CSV file (24 million card transactions from IBM TabFormer) is loaded unchanged
into **HDFS**, so the pipeline can always be re-run from the original data.
**Apache Spark** cleans and transforms the data and writes it as **Parquet**,
partitioned by year and month. Two analytics approaches run on the curated data:
a **descriptive** approach (monthly KPIs, aggregates by channel, state and merchant
category, and K-means customer segmentation) and a **predictive** approach
(fraud detection with gradient-boosted trees in Spark MLlib). The results are
stored in **MongoDB**, which the **Streamlit dashboard** reads from. This keeps the
dashboard fast, because the heavy processing runs once in batch rather than on
every click. The dashboard has four pages, one per group member.

| Colour | Meaning |
|---|---|
| Green | Storage (HDFS, Parquet, MongoDB) |
| Purple | Processing and analytics (Spark) |
| Orange | Dashboard pages |

### Technical architecture

![Technical architecture](docs/images/technical-architecture.png)

This diagram shows how the services run and talk to each other. All services run
as containers in **Docker Compose**, so the whole system starts with
`docker compose up` and every group member gets the same setup.

The numbers follow the data:

1. The raw CSV file is uploaded unchanged to `/bank/raw` in **HDFS**.
2. **Spark** reads the raw data in job `01_preprocess`.
3. The cleaned data is saved as **Parquet** in `/bank/clean`, partitioned by year and month.
4. The analytics jobs read the Parquet data. Jobs `02` and `03` are approach 1
   (descriptive KPIs and K-means segments), and job `04` is approach 2
   (fraud detection). The trained fraud model is saved in `/bank/models`.
5. All results are written to **MongoDB**, the serving layer.
6. The **Streamlit** dashboard reads from MongoDB and shows the four pages.

Each service has a web address for checking that it works:
HDFS on port 9870, Spark on port 8080 and the dashboard on port 8501.

## Dashboard preview

![Fraud page mockup](docs/images/dashboard-mockup.png)

A mockup of the **Fraud** page, showing the layout planned for all four pages.
The sidebar switches between Overview, Segments, Fraud and Geography.
Filters at the top narrow the data by time period, card type and industry, and the
Export button downloads the current view as CSV. The KPI cards summarise the fraud
rate, transactions flagged today, estimated losses and the model's ROC-AUC.
The charts show fraud cases per month and which payment channel fraud happens in.
The table lists the transactions with the highest risk score from the fraud model,
so an analyst can review them first.

## Folder structure

```
co4033-bank-bi-system/
├── docker-compose.yml       HDFS, Spark, MongoDB and dashboard
├── data/                    dataset goes here (not in Git)
├── docs/images/             architecture diagrams and dashboard mockup
├── jobs/                    Spark jobs, run in order
│   ├── common.py            shared paths and Spark/Mongo helpers
│   ├── 01_preprocess.py     CSV -> clean Parquet
│   ├── 02_descriptive.py    monthly KPIs, channel, state, MCC aggregates
│   ├── 03_segmentation.py   customer profiles + K-means
│   └── 04_fraud_model.py    features, GBT model, metrics, alerts
├── dashboard/               Streamlit app
│   ├── overview.py          page 1: Overview (start page)
│   ├── db.py                shared MongoDB connection
│   └── pages/
│       ├── 1_segments.py    page 2: Segments
│       ├── 2_fraud.py       page 3: Fraud
│       └── 3_geography.py   page 4: Geography
└── scripts/
    ├── make_sample.py       small fake dataset with the same columns, for testing
    ├── upload_to_hdfs.sh    data/ -> HDFS
    └── run_pipeline.sh      runs the Spark jobs on the cluster
```

## Getting the data

The dataset is not stored in this repo (it is about 2.3 GB).

1. Download "Credit Card Transactions" by Erik Altman from Kaggle:
   https://www.kaggle.com/datasets/ealtman2019/credit-card-transactions
2. Unzip it and rename the large transactions CSV to `transactions.csv`.
3. Put it (and the smaller users and cards files) in the `data/` folder.

To test without the real data, run `python3 scripts/make_sample.py 100000`.
This writes a small fake file, `data/sample_transactions.csv`, and never touches the real one.

## Quick start

Requires Docker Desktop with at least 8 GB memory assigned.

```bash
# 1. Start everything
docker compose up -d --build

# 2. Load data into HDFS: either a small test file ...
python3 scripts/make_sample.py 100000
./scripts/upload_to_hdfs.sh sample_transactions.csv
#    ... or the real dataset (see "Getting the data")
./scripts/upload_to_hdfs.sh

# 3. Run the pipeline
./scripts/run_pipeline.sh

# 4. Open the dashboard
open http://localhost:8501
```

Web UIs: HDFS http://localhost:9870 · Spark http://localhost:8080 · Dashboard http://localhost:8501

Run a single step again: `./scripts/run_pipeline.sh 03_segmentation.py`

## Working on the full dataset

- Develop against `make_sample.py` data first; switch to the 24M-row file when the code works.
- If the laptop struggles, raise `SPARK_WORKER_MEMORY` in `docker-compose.yml` or filter to a few years in `01_preprocess.py`.
- `04_fraud_model.py` trains on years before 2018 and tests on 2018+ so no future data leaks into training.

## Suggested ownership

| Member | Pipeline part | Dashboard page |
|---|---|---|
| 1 | Docker, HDFS, ingestion, MongoDB setup | Overview |
| 2 | Preprocessing, features | Geography |
| 3 | Descriptive aggregates, K-means segmentation | Segments |
| 4 | Fraud model | Fraud |

## How we work

- Never push directly to `main`. All changes go through a pull request.
- Create one branch per task: `feature/<name>`, `fix/<name>` or `docs/<name>`.
- Start from the newest main: `git checkout main && git pull`.
- Delete the branch after it is merged.
- Do not change the column names from `01_preprocess.py` without telling the group,
  because the other jobs depend on them.

## Next steps (ideas for a higher score)

- Pick K for K-means by comparing silhouette scores for K = 3..6 and show the plot in the report.
- Tune the fraud threshold for precision vs. recall; compare GBT with Random Forest and Logistic Regression.
- Add more dashboard features: date range picker, drill-down from state to city, "score a new transaction" form.
- Report: justify HDFS + Parquet + MongoDB against alternatives (e.g. only PostgreSQL, Cassandra, Delta Lake).
