# Bank BI – Big Data Analytics for Card Transactions

Course project for **CO4033 Big Data Analytics and Business Intelligence**,
Ho Chi Minh City University of Technology (HCMUT), semester 261 (2026–2027).

**Group 2 – Topic: Banking**

| Student ID | Name |
|---|---|
| 2352687 | Dương Bảo Long |
| 2352756 | Nguyễn Trần Hoàng Minh |
| 2660019 | Jimmy Bui |
| 2660020 | Erica Bich Che |

The system ingests 24 million credit card transactions (IBM TabFormer) into HDFS,
cleans and transforms them with Apache Spark, and applies two analytics approaches:
descriptive analytics with K-means customer segmentation, and predictive fraud
detection with gradient-boosted trees (Spark MLlib). Results are stored in MongoDB
and explored through a four-page Streamlit dashboard: Overview, Segments, Fraud
and Geography.