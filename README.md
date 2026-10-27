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