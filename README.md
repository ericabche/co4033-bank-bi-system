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
 
## Status
 
In progress – final submission due 20 December 2026.
 
| Part | Status |
|---|---|
| Infrastructure (Docker, HDFS, Spark, MongoDB) | ✅ Done |
| `01_preprocess` – CSV to clean Parquet | ✅ Done, tested on the full dataset |
| `02_descriptive` + `03_segmentation` (approach 1) | ✅ Done, run on the full dataset |
| `04_fraud_model` (approach 2) | ✅ Done, tested on the full dataset |
| Fraud and Segments pages | ✅ Done, checked with real data |
| Overview and Geography pages | 🔄 Done. Real data from job 02 is loaded, final check in progress |
| Report and slides | ⏳ In progress |
 
> **Note:** The images below are early sketches of the planned design,
> not screenshots of the finished system. All numbers in them are sample values.
 
## Architecture
 
![System architecture](docs/images/architecture.png)
 
Data flows from top to bottom through layers that each have one job.
The raw CSV file (24 million card transactions from IBM TabFormer) is loaded unchanged
into **HDFS**, so the pipeline can always be re-run from the original data.
**Apache Spark** cleans and transforms the data and writes it as **Parquet**,
partitioned by year and month. Two analytics approaches run on the curated data:
a **descriptive** approach (monthly KPIs, aggregates by channel, state and merchant
category, and K-means customer segmentation) and a **predictive** approach
(fraud detection with gradient-boosted trees in Spark MLlib, compared with
Logistic Regression). The results are stored in **MongoDB**, which the
**Streamlit dashboard** reads from. This keeps the dashboard fast, because the heavy
processing runs once in batch rather than on every click. The dashboard has four
pages, one per group member.
 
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
 
## The data in numbers
 
Results from `01_preprocess.py` on the full dataset:
 
| | |
|---|---|
| Rows in the raw CSV | 24,386,900 |
| Rows after cleaning | 24,386,834 (66 removed) |
| Size as CSV / as Parquet | 2.2 GB / 385 MB (about 83 % smaller) |
| Channels | Swipe 63.1 %, Chip 25.8 %, Online 11.1 % |
| Fraud | 29,757 rows = **0.12 %** |
 
Fraud is very rare: a model that always says "not fraud" is 99.88 % accurate but
useless. That is why the fraud model is judged on PR-AUC, precision and recall,
not accuracy.
 
## Results on the full dataset
 
**Customer segmentation (K-means).** Silhouette score for K = 3, 4, 5, 6:
0.661, 0.497, 0.459, 0.457. K = 3 is used.
 
| Segment | Customers | Avg. transactions | Avg. total amount | Online share | Avg. active days |
|---|---|---|---|---|---|
| 0 Heavy online users | 190 | 19,823 | $885,531 | 38.4 % | 4,814 |
| 1 Core in-store customers | 1,376 | 14,009 | $740,275 | 7.0 % | 4,636 |
| 2 Short-history customers | 434 | 230 | $9,784 | 12.2 % | 95 |
 
**Fraud detection.** Trained on 2018-and-earlier data (20.6 million rows, 25,179 frauds),
tested on 2018 and later (3.8 million rows, 4,578 frauds). Each model is shown at its
own best-F1 threshold.
 
| Model | ROC-AUC | PR-AUC | Threshold | Precision | Recall |
|---|---|---|---|---|---|
| Gradient-boosted trees | 0.988 | 0.194 | 0.95 | 20.6 % | 31.7 % |
| Logistic Regression | 0.976 | 0.040 | 0.97 | 5.8 % | 17.2 % |
 
PR-AUC is the most honest number here: a random model would get about 0.001.
 
## Dashboard preview
 
![Fraud page mockup](docs/images/dashboard-mockup.png)
 
A mockup of the **Fraud** page, showing the layout planned for all four pages.
The sidebar switches between Overview, Segments, Fraud and Geography.
Filters narrow the data by time period, channel and amount, and the
Export button downloads the current view as CSV. The KPI cards summarise the
model's quality, and the table lists the transactions with the highest risk score
from the fraud model, so an analyst can review them first.
 
## Folder structure
 
```
co4033-bank-bi-system/
├── docker-compose.yml       HDFS, Spark, MongoDB and dashboard
├── spark/
│   └── Dockerfile           Spark image with numpy and pandas (needed by MLlib)
├── data/                    dataset goes here (not in Git)
├── docs/
│   ├── TASKS.md             tasks, checklists and data contract
│   └── images/              architecture diagrams and dashboard mockup
├── jobs/                    Spark jobs, run in order
│   ├── common.py            shared paths and Spark/Mongo helpers
│   ├── 01_preprocess.py     CSV -> clean Parquet
│   ├── 02_descriptive.py    monthly KPIs, channel, state, MCC aggregates
│   ├── 03_segmentation.py   customer features + K-means (K = 3–6, best silhouette)
│   ├── 04_fraud_model.py    features, GBT + Logistic Regression, metrics, alerts
│   └── tests/               validators for 01_preprocess + edge-case test data
├── dashboard/               Streamlit app
│   ├── overview.py          page 1: Overview (start page)
│   ├── db.py                shared MongoDB connection
│   ├── assistant.py         AI analyst box used by every page
│   ├── seed_demo_data.py    fills MongoDB with fake data for building pages
│   └── pages/
│       ├── 1_segments.py    page 2: Segments
│       ├── 2_fraud.py       page 3: Fraud
│       └── 3_geography.py   page 4: Geography
└── scripts/
    ├── make_sample.py       small fake dataset with the same columns, for testing
    ├── upload_to_hdfs.sh    data/ -> HDFS
    └── run_pipeline.sh      runs the Spark jobs on the cluster
```
 
## Requirements
 
- Docker Desktop with at least **8 GB memory** assigned (Settings → Resources). **10 GB** is better:
  on 8 GB the fraud job can print an `OutOfMemoryError` warning (Spark then retries the task)
- About **15 GB free disk space** for the full dataset: the data itself, plus
  Spark's temporary files when it sorts 24 million rows (the fraud job needs the most)
- On Mac: keep the project **outside iCloud** folders (Desktop, Documents),
  for example in `~/Projects`. See [Troubleshooting](#troubleshooting).
## Getting the data
 
The dataset is not stored in this repo (it is about 2.2 GB).
 
1. Download "Credit Card Transactions" by Erik Altman from Kaggle:
   https://www.kaggle.com/datasets/ealtman2019/credit-card-transactions
2. Unzip it and rename the large transactions CSV to `transactions.csv`.
3. Put it in the `data/` folder.
4. After uploading to HDFS (see below) you can delete `data/transactions.csv`
   to save space. HDFS keeps its own copy.
To test without the real data, run `python3 scripts/make_sample.py 100000`.
This writes a small fake file, `data/sample_transactions.csv`, and never touches the real one.
 
## Quick start
 
```bash
# 1. Start everything (--build also builds the Spark image with numpy and pandas)
docker compose up -d --build
 
# 2. Load data into HDFS: either a small test file ...
python3 scripts/make_sample.py 100000
./scripts/upload_to_hdfs.sh sample_transactions.csv
#    ... or the real dataset (see "Getting the data")
./scripts/upload_to_hdfs.sh
 
# 3. Run the pipeline (all jobs in order)
./scripts/run_pipeline.sh
 
# 4. Open the dashboard
open http://localhost:8501
```
 
Web UIs: HDFS http://localhost:9870 · Spark http://localhost:8080 · Dashboard http://localhost:8501
 
Run a single step again: `./scripts/run_pipeline.sh 03_segmentation.py`
 
**After `git pull`:** if `spark/Dockerfile` or `dashboard/requirements.txt` changed,
run `docker compose up -d --build` again.
 
### Build a page before the jobs are ready
 
Fill MongoDB with fake data for all collections:
 
```bash
docker compose exec dashboard python seed_demo_data.py
```
 
The dashboard reloads by itself when you save a file in `dashboard/`.
 
## AI analyst (chatbot)

Every dashboard page has an **AI analyst** box under the title. "Explain this page"
gives a short analysis of what the page shows with the current filters; the chat
answers follow-up questions. Answers follow four parts: *what the numbers show*,
*possible reasons* (marked as hypotheses), *what we should do* and *how sure we are*.

How it works (`dashboard/assistant.py`):

- Each page collects the aggregated numbers it shows into a small context
  (no `user_id` or `card_id` is ever sent).
- Changes, ratios and **data-quality warnings** are calculated in Python, not by the
  language model, e.g. "only 13 fraud cases in the test set", "ROC-AUC close to 0.5",
  "segments hardly differ on online share", "a segment name is not supported by the numbers".
- The context and the question go to Claude through the Anthropic API, and the answer
  is streamed into the page. The model is told to use only numbers from the context.

Setup:

```bash
cp .env.example .env            # then put your key in .env
docker compose up -d --build    # installs the anthropic package and passes the key
```

Without a key the box shows a short message and the rest of the dashboard works as before.

## Testing
 
```bash
# Check the clean Parquet on the full dataset (13 checks)
./scripts/run_pipeline.sh tests/validate_preprocess_production.py
 
# Edge-case test (12 checks): see the steps at the top of
# jobs/tests/validate_preprocess_edge_test.py
```
 
`jobs/tests/data/README.md` explains each row in `edge_cases.csv`.
 
## How the customer segmentation works
 
- **One row per customer** with seven features: number of transactions, average
  and total amount, online share, number of merchant categories, number of
  merchants and active days.
- **Preparation:** log for the very skewed features, then all features are scaled
  (StandardScaler), because K-means is based on distances.
- **Choice of K:** K-means is trained for K = 3, 4, 5 and 6. The K with the best
  silhouette score is used, and all scores are saved for the dashboard and the report.
- **Stable numbers:** segment 0 is always the segment with the highest average
  total amount, so the numbers mean the same every time the job runs.
## How the fraud model works
 
- **Features** are known at the moment of the transaction: amount, hour, weekday,
  channel, merchant category, errors, foreign merchant, and the user's history
  (number of earlier transactions, amount compared with the user's average,
  time since the previous transaction, change of state).
- **Time-based split:** trains on years before 2018 and tests on 2018 and later,
  so no future data leaks into training.
- **Class imbalance:** all fraud rows are kept, the non-fraud rows are sampled
  (at most 50 per fraud row), and fraud gets a higher weight.
- **Evaluation:** ROC-AUC, PR-AUC, and precision and recall at the threshold
  with the best F1 score. GBT is compared with Logistic Regression.
- The dashboard has a threshold slider, so the user can trade fewer false alarms
  against more fraud found.
## Troubleshooting
 
| Problem | Fix |
|---|---|
| `ModuleNotFoundError: numpy` or `pandas` | The Spark image is old: `docker compose up -d --build` |
| `No space left on device` | `docker compose restart spark-master spark-worker` (removes Spark temp files) and `docker builder prune -af`. Free at least 15 GB. |
| `Input/output error` on `/opt/jobs/...` (Mac) | The project is in an iCloud folder and macOS moved files to the cloud. Move the project to `~/Projects`, or restart Docker Desktop. |
| `OutOfMemory` / `ExecutorLostFailure` | Give Docker more memory, or raise `SPARK_WORKER_MEMORY` in `docker-compose.yml` and `--executor-memory` in `scripts/run_pipeline.sh` |
| `put: /data/transactions.csv: No such file` | The CSV is not in `data/`, or it has a different name |
| Dashboard page is empty | The job for that page has not run yet. Run it, or use `seed_demo_data.py` |
 
## Tasks
 
Who does what, checklists, deadlines and the **data contract** (column and MongoDB
collection names that all parts must use) are in [docs/TASKS.md](docs/TASKS.md).
Read it before you start coding.
 
## How we work
 
- Never push directly to `main`. All changes go through a pull request with one approval.
- Create one branch per task: `feature/<name>`, `fix/<name>` or `docs/<name>`.
- Start from the newest main: `git checkout main && git pull`.
- Delete the branch after it is merged.
- Do not change the column names from `01_preprocess.py` without telling the group,
  because the other jobs depend on them.
  
## Next steps (ideas for a higher score)
 
- Pick K for K-means by comparing silhouette scores for K = 3..6 and show the plot in the report.
- Compare GBT with a third model (for example Random Forest).
- Add more dashboard features: date range picker, drill-down from state to city, "score a new transaction" form.
- Report: justify HDFS + Parquet + MongoDB against alternatives (e.g. only PostgreSQL, Cassandra, Delta Lake).
 