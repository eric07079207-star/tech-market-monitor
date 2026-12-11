import unittest
import pandas as pd
from src.model_comparison import paired_comparison


class ComparisonTests(unittest.TestCase):
    def test_confidence_is_not_win_rate(self):
        from src.lstm import prediction_confidence
        self.assertEqual(prediction_confidence(.99, 1000)[1], "未校準（非勝率）")

    def test_holiday_target(self):
        import exchange_calendars as xcals
        calendar = xcals.get_calendar("XNYS")
        self.assertEqual(str(calendar.session_offset("2026-12-04", 20).date()), "2027-01-05")

    def test_same_rows_only(self):
        old = pd.DataFrame({"symbol": ["TSLA"] * 2, "date": ["2026-01-02", "2026-01-05"],
                            "target_date": ["2026-02-02", "2026-02-03"],
                            "label": [1, 0], "predicted_label": [0, 0]})
        new = old.iloc[:1].copy()
        new["predicted_label"] = 1
        result = paired_comparison(old, new)
        self.assertEqual(result["rows"], 1)
        self.assertEqual(result["accuracy_difference"], 1)
        self.assertEqual(paired_comparison(pd.concat([old, old]), new)["status"], "duplicate_keys")
        new["label"] = 0
        self.assertEqual(paired_comparison(old, new)["status"], "conflicting_labels")
