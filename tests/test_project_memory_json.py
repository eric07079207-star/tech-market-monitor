import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.project_memory_json import export_project_memory_json


class ProjectMemoryJsonTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cache = root / "cache"
        self.memory = root / "memory"
        (self.cache / "lstm/tsla_specialist").mkdir(parents=True)
        self.memory.mkdir()
        self.write("metadata.json", {
            "pipeline_run_id": "20261222T033943+0000",
            "pipeline_finished_at_utc": "2026-12-22T03:41:38+00:00",
            "pipeline_status": "partial", "pipeline_success_count": 28,
            "pipeline_fallback_count": 1, "pipeline_failure_count": 0,
            "pipeline_module_summary": {"market_prices": "fallback"},
            "pipeline_module_scan_utc": {"market_prices": "2026-12-22T03:39:52Z"},
        })
        self.write("lstm/lstm_status.json", {
            "model_version": "test-v1", "prediction_date": "2026-12-21",
            "last_predict_at_utc": "2026-12-22T03:47:15Z",
            "last_train_at_utc": "2026-11-11T02:37:22Z",
            "production_accuracy": 0.46, "production_baseline_accuracy": 0.55,
            "production_eligible": False, "last_challenger_promoted": False,
        })
        (self.memory / "decision_register.csv").write_text(
            "decision_id,date,status,category,title,decision,reason,impact_scope,superseded_by\n"
            "D-001,2026-12-21,已執行,治理,公開決策,token=secretvalue,原因,資料,\n"
            "D-002,2026-12-21,討論中,治理,尚未同意,私聊,原因,資料,\n"
            "D-003,2026-12-21,已執行,治理,舊版,取代,原因,資料,D-001\n"
            "D-004,2026-12-21,待執行,治理,待辦,已確認後續,原因,資料,\n",
            encoding="utf-8",
        )
        (self.memory / "conversation_log.md").write_text("PRIVATE_CHAT", encoding="utf-8")

    def write(self, path, content):
        (self.cache / path).write_text(json.dumps(content), encoding="utf-8")

    def export(self):
        return export_project_memory_json(self.cache, self.memory)

    def test_timestamps_eligibility_and_scope(self):
        (self.cache / "prices.parquet").touch()
        (self.cache / "macro.parquet").touch()
        def read(path, columns):
            if path.name == "prices.parquet":
                return pd.DataFrame({"symbol": ["NVDA", "TSLA"], "date": ["2026-12-21", "2026-12-18"]})
            return pd.DataFrame({"series": ["ICSA", "DGS10"], "date": ["2026-12-12", "2026-12-18"]})
        with patch("src.project_memory_json.pd.read_parquet", side_effect=read):
            path = self.export()
        raw = path.read_text()
        payload = json.loads(raw)
        self.assertEqual(payload["pipeline"]["result"], "partial")
        self.assertEqual(payload["pipeline"]["modules"]["market_prices"]["status"], "fallback")
        self.assertEqual(payload["observations"]["market_prices"]["by_series"]["TSLA"], "2026-12-18")
        self.assertEqual(payload["observations"]["market_macro"]["by_series"]["ICSA"], "2026-12-12")
        model = payload["models"]["shared_lstm"]
        self.assertEqual(model["input_observation_date"], "2026-12-21")
        self.assertEqual(model["inference_at_utc"], "2026-12-22T03:47:15+00:00")
        self.assertEqual(model["retained_model_trained_at_utc"], "2026-11-11T02:37:22+00:00")
        self.assertFalse(model["production_eligible"])
        self.assertIsNone(payload["models"]["tsla_specialist"]["production_eligible"])
        self.assertEqual([row["decision_id"] for row in payload["decisions"]["implemented"]], ["D-001"])
        self.assertEqual([row["decision_id"] for row in payload["decisions"]["pending"]], ["D-004"])
        for forbidden in ("PRIVATE_CHAT", "secretvalue", "尚未同意", "舊版"):
            self.assertNotIn(forbidden, raw)

    def test_identical_snapshot_and_older_guard(self):
        path = self.export()
        original = path.read_bytes()
        stamp = path.stat().st_mtime_ns
        self.export()
        self.assertEqual(path.stat().st_mtime_ns, stamp)
        self.write("metadata.json", {"pipeline_finished_at_utc": "2026-12-20T00:00:00Z"})
        self.export()
        self.assertEqual(path.read_bytes(), original)
        self.write("metadata.json", {"pipeline_finished_at_utc": "2026-12-23T00:00:00Z", "pipeline_status": "failed"})
        self.export()
        self.assertEqual(json.loads(path.read_text())["pipeline"]["result"], "failed")

    def test_missing_and_invalid_values_do_not_imply_success(self):
        self.write("lstm/lstm_status.json", {"production_eligible": "true", "production_accuracy": float("nan")})
        data = json.loads(self.export().read_text())
        self.assertIsNone(data["models"]["shared_lstm"]["production_eligible"])
        self.assertIsNone(data["models"]["shared_lstm"]["holdout_accuracy"])
        self.assertFalse(data["observations"]["market_prices"]["available"])
        self.assertIsNone(data["observations"]["market_prices"]["latest_observation_date"])


if __name__ == "__main__":
    unittest.main()
