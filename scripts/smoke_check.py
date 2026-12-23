from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _check_lstm_evaluation_consistency() -> None:
    backtest_path = ROOT / "data/cache/lstm/lstm_backtest.parquet"
    evaluation_path = ROOT / "data/cache/lstm/lstm_evaluation.json"
    if not backtest_path.exists() or not evaluation_path.exists():
        return

    backtest = pd.read_parquet(backtest_path)
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8")).get("lstm", {})
    if backtest.empty or evaluation.get("status") != "可用":
        return

    expected_rows = len(backtest)
    expected_accuracy = float((backtest["label"] == backtest["predicted_label"]).mean())
    if int(evaluation.get("rows", -1)) != expected_rows:
        raise RuntimeError(
            f"lstm_evaluation_row_mismatch: evaluation={evaluation.get('rows')} backtest={expected_rows}"
        )
    if abs(float(evaluation.get("accuracy", -1.0)) - expected_accuracy) > 1e-12:
        raise RuntimeError(
            "lstm_evaluation_accuracy_mismatch: "
            f"evaluation={evaluation.get('accuracy')} backtest={expected_accuracy}"
        )
    print(f"lstm_evaluation_ok rows={expected_rows} accuracy={expected_accuracy:.4f}")


def main() -> None:
    modules = [
        "app",
        "src.api_balance",
        "src.ai_summary",
        "src.data",
        "src.health",
        "src.news",
        "src.sentiment",
    ]
    for module_name in modules:
        importlib.import_module(module_name)
        print(f"import_ok {module_name}")

    _check_lstm_evaluation_consistency()

    from streamlit.testing.v1 import AppTest

    app_path = ROOT / "app.py"
    app_test = AppTest.from_file(str(app_path))
    app_test.run(timeout=180)
    if len(app_test.exception):
        raise RuntimeError(f"streamlit_app_exception: {list(app_test.exception)}")

    main_tabs = ["市場總覽", "總經與信用市場", "個股研究與候選股", "量化研究", "系統管理"]
    labels = [tab.label for tab in app_test.tabs]
    for label in main_tabs:
        if labels.count(label) != 1:
            raise RuntimeError(f"dashboard_tab_missing_or_duplicate: {label}")
    if any(label in labels for label in ("我的持倉", "持倉數據", "量化數據中心", "Word 網頁版")):
        raise RuntimeError("removed_dashboard_tab_visible")
    if any("持倉頁密碼" in widget.label for widget in app_test.text_input):
        raise RuntimeError("private_portfolio_input_visible")
    print("dashboard_navigation_ok five main tabs, no private portfolio input")
    from src.price_quality import price_quality, complete_bars
    price_path = ROOT / "data/cache/prices.parquet"
    if price_path.exists():
        raw = pd.read_parquet(price_path)
        quality = price_quality(raw)
        quality = price_quality(complete_bars(raw, quality["expected_session"]), expected=quality["expected_session"])
        if not quality["ready"]:
            warnings = [str(w.value) for w in app_test.warning]
            if not any("暫停即時技術訊號" in w for w in warnings):
                raise RuntimeError("stale_price_guard_not_visible")
            print("stale_price_guard_ok")

    print(f"streamlit_ok title_count={len(app_test.title)} markdown_count={len(app_test.markdown)}")


if __name__ == "__main__":
    main()
