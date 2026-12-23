"""Read-only dashboard tables; never treat price moves as net fund flows."""
from __future__ import annotations

import pandas as pd

SERIES = (
    ("BAMLH0A0HYM2", "高收益債信用利差", "bp", 100),
    ("BAMLC0A0CM", "投資級債信用利差", "bp", 100),
    ("DGS3MO", "3 個月美債殖利率", "%", 1),
    ("DGS2", "2 年美債殖利率", "%", 1),
    ("DGS5", "5 年美債殖利率", "%", 1),
    ("DGS10", "10 年美債殖利率", "%", 1),
    ("DGS30", "30 年美債殖利率", "%", 1),
    ("T10Y2Y", "10 年減 2 年期限利差", "bp", 100),
    ("NFCI", "芝加哥聯準銀行金融條件", "指數", 1),
    ("UNRATE", "美國失業率", "%", 1),
    ("ICSA", "初領失業救濟人數", "人", 1),
    ("CPIAUCSL", "美國 CPI", "指數", 1),
    ("PAYEMS", "非農就業人數", "千人", 1),
    ("PCEPI", "PCE 年增率", "%", 1),
)
ASSETS = {"^VIX": "VIX", "DX-Y.NYB": "美元指數", "TLT": "長期美債 ETF", "HYG": "高收益債 ETF", "QQQ": "Nasdaq 100 ETF", "SPY": "S&P 500 ETF"}


def macro_observations(macro: pd.DataFrame) -> pd.DataFrame:
    columns = ["指標", "系列", "觀測日", "數值", "數值單位", "較前次觀測變化", "較前一第5次觀測變化", "變化單位", "來源"]
    data = macro.copy()
    if {"series", "date", "value"}.issubset(data.columns):
        data["date"] = pd.to_datetime(data["date"], errors="coerce")
        data["value"] = pd.to_numeric(data["value"], errors="coerce")
        data = data.dropna(subset=["date", "value"]).sort_values("date").drop_duplicates(["series", "date"], keep="last")
    else:
        data = pd.DataFrame(columns=["series", "date", "value", "source"])
    rows = []
    for key, label, unit, scale in SERIES:
        group = data[data["series"] == key]
        change_scale = 100 if unit in {"bp", "%"} else 1
        change_unit = "bp" if unit in {"bp", "%"} else unit
        row = [label, key, None, None, unit, None, None, change_unit, "尚無資料"]
        if len(group):
            latest = group.iloc[-1]
            row[2] = latest["date"].date().isoformat()
            row[3] = round(float(latest["value"]) * scale, 3)
            for n, pos in ((1,5), (5,6)):
                if len(group) > n:
                    row[pos] = round(float(latest["value"] - group.iloc[-n-1]["value"]) * change_scale, 3)
            row[8] = str(latest.get("source", "來源未標示"))
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def market_price_context(snapshot: pd.DataFrame) -> pd.DataFrame:
    cols = ["標的", "名稱", "觀測日", "收盤價或指數", "1日價格變動", "20日價格變動"]
    rows = []
    for ticker, name in ASSETS.items():
        data = snapshot[snapshot["symbol"] == ticker] if "symbol" in snapshot else pd.DataFrame()
        if data.empty:
            rows.append([ticker, name, None, None, None, None])
            continue
        r = data.iloc[-1]
        dt = pd.to_datetime(r.get("date"), errors="coerce")
        row = [ticker, name, None if pd.isna(dt) else dt.date().isoformat(), r.get("close")]
        for column in ("ret_1d", "ret_20d"):
            value = pd.to_numeric(r.get(column), errors="coerce")
            row.append(None if pd.isna(value) else f"{value:.2%}")
        rows.append(row)
    return pd.DataFrame(rows, columns=cols)


def macro_trends(macro: pd.DataFrame, keys: list[str], observations: int = 90) -> pd.DataFrame:
    """Keep each series' actual dates, no forward-fill or fabricated data."""
    columns = ["日期", "數值", "指標"]
    if not {"series", "date", "value"}.issubset(macro.columns):
        return pd.DataFrame(columns=columns)
    frames = []
    for key, label, _unit, scale in SERIES:
        if key not in keys:
            continue
        rows = macro.loc[macro["series"] == key, ["date", "value"]].copy()
        rows["date"] = pd.to_datetime(rows["date"], errors="coerce")
        rows["value"] = pd.to_numeric(rows["value"], errors="coerce")
        rows = rows.dropna().sort_values("date").drop_duplicates("date", keep="last").tail(observations)
        if not rows.empty:
            rows["value"] *= scale
            rows["指標"] = label
            frames.append(rows.rename(columns={"date": "日期", "value": "數值"}))
    return pd.concat(frames, ignore_index=True)[columns] if frames else pd.DataFrame(columns=columns)
