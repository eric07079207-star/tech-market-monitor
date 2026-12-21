import csv
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch

from docx import Document
from pathlib import Path

import exchange_calendars as xcals
import pandas as pd

from scripts.build_project_memory_doc import archive_previous_docx, memory_revision
from src.project_memory import MemoryBundle
from src.health import data_health_report
from src.lstm import build_lstm_feature_table, build_lstm_monitor_feature_table
from src.routine_memory import sync_routine_memory


def metadata(timestamp="2026-12-21T16:01:00+00:00", status="success", failed=()):
    return {
        "pipeline_finished_at_utc": timestamp,
        "pipeline_status": status,
        "pipeline_success_count": 29 - len(failed),
        "pipeline_fallback_count": 0,
        "pipeline_failure_count": len(failed),
        "pipeline_failed_modules": list(failed),
    }


class RoutineMemoryTests(unittest.TestCase):
    def setUp(self):
        state = self.enterContext(tempfile.TemporaryDirectory())
        self.active = Path(state) / "active_context.md"
        self.log = Path(state) / "memory_changelog.csv"
        self.active.write_text("# 原有資料\n\n- 保留這段\n", encoding="utf-8")
        self.log.write_text("date,change_summary,reason,source\n2026-12-01,原有決策,原有理由,手動\n", encoding="utf-8")

    def sync(self, payload):
        return sync_routine_memory(payload, active_path=self.active, changelog_path=self.log)

    def rows(self):
        with self.log.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    def test_same_state_advances_checkpoint_without_duplicate_log(self):
        self.sync(metadata())
        self.sync(metadata("2026-12-22T00:01:00Z"))
        active = self.active.read_text(encoding="utf-8")
        self.assertIn("- 保留這段", active)
        self.assertEqual(active.count("## 最新例行資料檢查"), 1)
        self.assertIn("2026-12-22T00:01:00+00:00", active)
        self.assertEqual(len(self.rows()), 2)
        self.assertEqual(self.rows()[-1]["date"], "2026-12-22")

    def test_fail_and_recover_record_changes_and_reject_older_snapshots(self):
        self.sync(metadata())
        self.sync(metadata("2026-12-22T01:01:00Z", "failed", ("market_macro", "secret=private")))
        self.assertNotIn("secret=private", self.active.read_text(encoding="utf-8"))
        self.assertIn("market_macro", self.rows()[-1]["reason"])
        self.assertIn("失敗", self.rows()[-1]["change_summary"])
        self.sync(metadata("2026-12-21T15:01:00Z"))
        self.assertEqual(len(self.rows()), 3)
        self.sync(metadata("2026-12-22T02:01:00Z"))
        self.assertEqual(len(self.rows()), 4)
        self.assertIn("成功", self.rows()[-1]["change_summary"])

    def test_missing_metadata_and_bad_changelog_preserve_existing_files(self):
        original = self.active.read_bytes()
        self.sync({})
        self.assertEqual(self.active.read_bytes(), original)
        self.log.write_text("unrecognized\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "changelog"):
            self.sync(metadata())
        self.assertEqual(self.active.read_bytes(), original)


    def test_word_archive_tracks_meaningful_changes_not_scan_time(self):
        self.sync(metadata())
        empty = pd.DataFrame()
        initial = MemoryBundle("", "", self.active.read_text(encoding="utf-8"),
                               empty, pd.DataFrame(self.rows()), empty, empty, self.active.parent)
        revision = memory_revision(initial)
        self.sync(metadata("2026-12-22T00:01:00Z"))
        replay = replace(initial, active_context=self.active.read_text(encoding="utf-8"),
                         memory_changelog=pd.DataFrame(self.rows()))
        self.assertEqual(memory_revision(replay), revision)
        output = self.active.parent / "memory.docx"
        doc = Document()
        doc.core_properties.identifier = revision
        doc.save(output)
        with patch("scripts.build_project_memory_doc.MEMORY_ARCHIVE_DIR", self.active.parent):
            archive_previous_docx(output, memory_revision(replay))
            self.assertEqual(len(list(self.active.parent.glob("*.docx"))), 1)
            self.sync(metadata("2026-12-22T01:01:00Z", "failed", ("market_macro",)))
            failed = replace(replay, memory_changelog=pd.DataFrame(self.rows()))
            self.assertNotEqual(memory_revision(failed), revision)
            archive_previous_docx(output, memory_revision(failed))
            self.assertEqual(len(list(self.active.parent.glob("*.docx"))), 2)


class HealthAndInferenceTests(unittest.TestCase):
    def test_scan_time_and_result_do_not_replace_observation_date(self):
        cache = metadata("2026-12-21T09:00:00Z", "failed", ("market_prices",))
        cache["pipeline_module_summary"] = {"market_prices": "failed", "market_macro": "fallback"}
        cache["pipeline_module_scan_utc"] = {"market_prices": "2026-12-21T08:58:00Z"}
        empty = pd.DataFrame()
        prices = pd.DataFrame({"date": ["2026-12-18"], "symbol": ["QQQ"], "close": [500]})
        report = data_health_report(prices, empty, empty, empty, empty, cache).set_index("資料項目")
        self.assertEqual(report.loc["市場價格", "最新資料日期"], "2026-12-18")
        self.assertEqual(report.loc["市場價格", "最新掃描 UTC"], "2026-12-21 08:58 UTC")
        self.assertIn("失敗", report.loc["市場價格", "掃描結果"])
        self.assertEqual(report.loc["總經資料", "最新掃描 UTC"], "未記錄模組時間")
        self.assertIn("舊快取", report.loc["總經資料", "掃描結果"])
        self.assertEqual(report.loc["AI摘要歷史", "掃描結果"], "未記錄")

    def test_latest_monitor_row_does_not_require_a_future_label(self):
        days = xcals.get_calendar("XNYS").sessions_in_range("2024-01-02", "2026-06-30")
        prices = pd.DataFrame({
            "date": days, "symbol": "QQQ", "close": list(range(100, 100 + len(days))), "volume": [1000 + i % 75 for i in range(len(days))],
        })
        prices["high"] = prices["close"] + 1
        prices["low"] = prices["close"] - 1
        prices["open"] = prices["close"]
        monitor = build_lstm_monitor_feature_table(prices, ["QQQ"])
        train = build_lstm_feature_table(prices, ["QQQ"])
        self.assertEqual(len(monitor), 1)
        self.assertEqual(monitor.iloc[0].prediction_date.date(), days[-1].date())
        self.assertGreater(monitor.iloc[0].target_date, monitor.iloc[0].prediction_date)
        self.assertFalse({"future_return", "label"} & set(monitor.columns))
        self.assertTrue({"future_return", "label"} <= set(train.columns))
        self.assertLess(train["date"].max(), monitor["prediction_date"].min())
