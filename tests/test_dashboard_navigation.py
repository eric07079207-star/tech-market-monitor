from pathlib import Path
import ast
import unittest
import pandas as pd

from src.dashboard_macro import macro_observations, market_price_context, macro_trends

ROOT = Path(__file__).resolve().parents[1]


class DashboardNavigationTests(unittest.TestCase):
    def test_navigation_has_five_primary_tabs_and_no_portfolio_access(self):
        source = (ROOT / "app.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        assignments = [n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Tuple) and any(isinstance(v, ast.Name) and v.id == "tab_market" for v in t.elts) for t in n.targets)]
        self.assertEqual(len(assignments), 1)
        self.assertEqual(ast.literal_eval(assignments[0].value.args[0]), ["市場總覽", "總經與信用市場", "個股研究與候選股", "量化研究", "系統管理"])
        for token in ("load_portfolio_config", "portfolio_view", "portfolio_news_impact", "st_autorefresh", "我的持倉", "Word 網頁版", "隨機 3 則"):
            self.assertNotIn(token, source)
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "historical_analogs"]
        self.assertEqual(len(calls), 1)

    def test_macro_units_dates_and_missingness(self):
        x = pd.DataFrame({"series":["DGS2"]*6+["BAMLH0A0HYM2"],"date":pd.date_range("2026-12-01", periods=7),"value":[4.,4.1,4.2,4.3,4.4,4.5,3.65],"source":"FRED"})
        result = macro_observations(x).set_index("系列")
        self.assertEqual(result.loc["DGS2","數值"],4.5)
        self.assertEqual(result.loc["DGS2","較前次觀測變化"],10)
        self.assertEqual(result.loc["DGS2","較前一第5次觀測變化"],50)
        self.assertEqual(result.loc["BAMLH0A0HYM2","數值"],365)
        self.assertTrue(pd.isna(result.loc["BAMLH0A0HYM2","較前次觀測變化"]))
        self.assertTrue(pd.isna(result.loc["DGS30","數值"]))
        self.assertEqual(len(macro_observations(pd.DataFrame())),len(result))

    def test_trends_keep_observation_dates_without_filling(self):
        x = pd.DataFrame({"series":["BAMLH0A0HYM2","BAMLH0A0HYM2","DGS10"],"date":["2026-12-18","2026-12-21","2026-12-22"],"value":[3.65,None,4.98]})
        result = macro_trends(x,["BAMLH0A0HYM2"])
        self.assertEqual(len(result),1)
        self.assertEqual(result.iloc[0]["數值"],365)
        self.assertEqual(str(result.iloc[0]["日期"].date()),"2026-12-18")

    def test_price_context_not_fund_flows(self):
        data = pd.DataFrame([{"symbol":"TLT","date":"2026-12-22","close":90,"ret_1d":.01,"ret_20d":-.02}])
        result = market_price_context(data).set_index("標的")
        self.assertEqual(result.loc["TLT","1日價格變動"],"1.00%")
        self.assertTrue(pd.isna(result.loc["HYG","收盤價或指數"]))
        self.assertFalse(any("流" in c for c in result.columns))


if __name__ == "__main__":
    unittest.main()
