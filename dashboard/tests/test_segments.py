"""Streamlit tests using in-memory data, without MongoDB."""
from pathlib import Path
from types import ModuleType
from unittest.mock import patch
import unittest

import pandas as pd
from streamlit.testing.v1 import AppTest

PAGE = Path(__file__).resolve().parents[1] / "pages" / "1_segments.py"
FEATURES = ["n_tx", "avg_amount", "total_amount", "online_share",
            "n_categories", "n_merchants", "active_days"]


class SegmentsPageTests(unittest.TestCase):
    def run_page(self, missing=False, chosen=True, empty=False):
        users = pd.DataFrame([
            ["u1", 0, 10, 20, 200, 0, 2, 3, 4],
            ["u2", 1, 2, 10, 20, 0, 1, 1, 2],
        ], columns=["user_id", "segment", *FEATURES])
        profiles = users.groupby("segment", as_index=False).agg(
            n_users=("user_id", "count"), **{f: (f, "mean") for f in FEATURES})
        if missing:
            profiles = profiles.drop(columns=["active_days"])
        data = {"user_segments": users, "segment_profiles": profiles,
                "segment_k_scores": pd.DataFrame({"k": [2], "silhouette": [.6], "chosen": [chosen]})}
        db = ModuleType("db")
        db.load = lambda name: pd.DataFrame() if empty else data[name].copy()
        with patch.dict("sys.modules", {"db": db}):
            app = AppTest.from_file(str(PAGE)).run(timeout=20)
            if not missing and not empty:
                app.multiselect[0].set_value([]).run(timeout=20)
        return app

    def test_zero_average_and_empty_filter(self):
        app = self.run_page()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("No customers match" in item.value for item in app.info))

    def test_no_chosen_k_warns(self):
        app = self.run_page(chosen=False)
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("exactly one chosen" in item.value for item in app.warning))

    def test_missing_field(self):
        app = self.run_page(missing=True)
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("active_days" in item.value for item in app.error))

    def test_empty_database(self):
        self.assertEqual(len(self.run_page(empty=True).exception), 0)


if __name__ == "__main__":
    unittest.main()
