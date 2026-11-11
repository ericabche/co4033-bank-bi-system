# Edge-case test data

`edge_cases.csv` has 11 rows with the same columns as the real dataset.
Each row tests one rule in `jobs/01_preprocess.py`.
After cleaning, **4 rows must remain** (users 1001–1004).
`jobs/tests/validate_preprocess_edge_test.py` checks the result.

| Row | User | What is special | Expected result |
|---|---|---|---|
| 1 | 1001 | Amount `"$1,234.56"` with comma, time `7:08` without leading zero | Kept: amount 1234.56, valid timestamp |
| 2 | 1002 | Negative amount `$-50.00`, Swipe | Kept: `is_refund = 1` |
| 3 | 1003 | Online purchase with empty state and zip, time with seconds `23:59:30` | Kept: `state = ONLINE` |
| 4 | 1004 | Normal transaction | Kept |
| 5 | 1004 | Exact copy of row 4 | Removed: duplicate |
| 6 | 1005 | Empty amount | Removed: no amount |
| 7 | 1006 | Invalid time `25:00` | Removed: no valid timestamp |
| 8 | 1007 | Unknown channel `Tap Transaction` | Removed: channel not Chip/Swipe/Online |
| 9 | 1008 | Fraud label `Maybe` | Removed: label not Yes/No |
| 10 | (empty) | Missing user | Removed: no user_id |
| 11 | 1009 | Amount `abc` (not a number) | Removed: amount cannot be parsed |
