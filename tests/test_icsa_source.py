import unittest
from unittest.mock import Mock, patch

import pandas as pd

from src import data
from src.config import FRED_SERIES


def observation(date, value, source, provider, series="ICSA"):
    return {
        "date": pd.Timestamp(date), "series": series, "label": series,
        "value": value, "source": source, "provider_series": provider,
    }


class InitialClaimsTests(unittest.TestCase):
    @patch.dict("os.environ", {"FRED_API_KEY": ""})
    @patch("src.data.requests.get")
    def test_public_csv_uses_official_series_and_filters_start_locally(self, get):
        get.return_value = Mock(text=(
            "observation_date,ICSA\n"
            "2026-11-28,181000\n2026-12-05,195000\n2026-12-12,181000\n"
            "2026-12-19,.\n"
        ))
        result = data.fetch_fred_series("2026-12-01", {"ICSA": FRED_SERIES["ICSA"]})
        self.assertEqual(get.call_args.args[0], "https://fred.stlouisfed.org/graph/fredgraph.csv?id=ICSA")
        self.assertEqual(result["date"].dt.strftime("%Y-%m-%d").tolist(), ["2026-12-05", "2026-12-12"])
        self.assertEqual(result["value"].tolist(), [195000, 181000])
        self.assertTrue(result["source"].eq("FRED CSV fallback").all())

    @patch("src.data.fetch_bea_pce_series", return_value=pd.DataFrame())
    @patch("src.data.fetch_bls_series", return_value=pd.DataFrame())
    @patch("src.data.fetch_treasury_yields", return_value=pd.DataFrame())
    @patch("src.data.fetch_fred_series")
    def test_macro_refresh_replaces_legacy_history_and_keeps_other_series(self, fred, *_):
        previous = pd.DataFrame([
            observation("2026-11-21", 300000, "DOL", "eta539_c3_aggregate"),
            observation("2026-11-28", 265613, "DOL", "eta539_c3_aggregate"),
            observation("2026-11-28", 4.8, "Treasury", "BC_10YEAR", "DGS10"),
        ])
        fred.return_value = pd.DataFrame([
            observation("2026-11-28", 181000, "FRED API", "ICSA"),
            observation("2026-12-12", 181000, "FRED API", "ICSA"),
        ])
        updated = data.fetch_macro_series("2026-11-01", previous)
        self.assertIn("ICSA", fred.call_args.kwargs["series_map"])
        self.assertEqual(updated.loc[updated.series.eq("ICSA"), "value"].tolist(), [181000, 181000])
        self.assertEqual(updated.loc[updated.series.eq("DGS10"), "value"].tolist(), [4.8])
        self.assertNotIn("eta539_c3_aggregate", updated["provider_series"].tolist())

    def test_failed_first_migration_does_not_accept_legacy_as_official(self):
        old = pd.DataFrame([observation("2026-11-28", 265613, "DOL", "eta539_c3_aggregate")])
        self.assertTrue(data._merge_macro_frames(old, []).empty)
        self.assertTrue(data._merge_macro_frames(old.drop(columns="source"), []).empty)

    def test_later_refresh_keeps_only_compatible_cache_and_uses_revised_values(self):
        old = pd.DataFrame([
            observation("2026-11-28", 265613, "DOL", "eta539_c3_aggregate"),
            observation("2026-12-05", 193000, "FRED API", "ICSA"),
            observation("2026-12-12", 181000, "FRED API", "ICSA"),
        ])
        offline = data._merge_macro_frames(old, [])
        self.assertEqual(offline["value"].tolist(), [193000, 181000])
        newer = pd.DataFrame([observation("2026-12-05", 195000, "FRED CSV fallback", "ICSA")])
        result = data._merge_macro_frames(old, [newer])
        self.assertEqual(result["value"].tolist(), [195000, 181000])
        self.assertTrue(result["provider_series"].eq("ICSA").all())


if __name__ == "__main__":
    unittest.main()
