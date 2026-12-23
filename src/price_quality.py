"""Session-aware daily price validation; scans are not observations."""
from __future__ import annotations
from datetime import timedelta
import pandas as pd
from .config import ALL_TICKERS, FRED_SERIES

# VIX/DXY have distinct trading hours; use the last US completed equity
# session as a conservative common reference for cross-asset daily analysis.
INDEX_SYMBOLS = {'^VIX', 'DX-Y.NYB'}
EQUITY_SYMBOLS = tuple(dict.fromkeys(ALL_TICKERS))


def expected_session(now=None):
    import exchange_calendars as xcals
    now = pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now)
    if now.tzinfo is None:
        raise ValueError('timezone required')
    now = now.tz_convert('UTC')
    calendar = xcals.get_calendar('XNYS')
    local = now.tz_convert('America/New_York').date()
    session = calendar.date_to_session(pd.Timestamp(local), direction='previous')
    # Allow a modest vendor publishing grace; early closes come from calendar.
    if now < calendar.session_close(session) + pd.Timedelta(hours=1):
        session = calendar.previous_session(session)
    return pd.Timestamp(session).date().isoformat()


def clean_prices(frame):
    if frame is None or frame.empty or not {'date','symbol','close'}.issubset(frame.columns):
        return pd.DataFrame(columns=['date','symbol','close'])
    result = frame.copy()
    result['date'] = pd.to_datetime(result['date'], errors='coerce').dt.tz_localize(None).dt.normalize()
    result['close'] = pd.to_numeric(result['close'], errors='coerce')
    result = result[result.close.gt(0) & result.close.lt(float('inf'))].dropna(subset=['date','symbol'])
    return result.sort_values(['symbol','date']).drop_duplicates(['symbol','date'], keep='last')


def price_quality(frame, now=None, expected=None, symbols=EQUITY_SYMBOLS):
    current = pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now)
    try:
        expected = expected or expected_session(current)
    except Exception:
        expected = None
    valid = clean_prices(frame)
    dates = valid.groupby('symbol').date.max()
    rows = {}
    for symbol in dict.fromkeys(symbols):
        d = dates.get(symbol, pd.NaT)
        latest = None if pd.isna(d) else d.date().isoformat()
        state = 'missing' if latest is None else ('unknown' if expected is None else ('fresh' if latest == expected else ('stale' if latest < expected else 'unclosed')))
        rows[symbol] = {'latest': latest, 'status': state}
    blocked = [s for s, row in rows.items() if row['status'] != 'fresh']
    return {'expected_session': expected, 'checked_at_utc': current.isoformat(), 'by_symbol': rows, 'blocked_symbols': blocked, 'ready': bool(rows) and not blocked}


def complete_bars(frame, expected):
    data = clean_prices(frame)
    if expected is None:
        return data
    # Drop unfinished equity daily bars (including Yahoo's intraday daily row).
    return data[data.date <= pd.Timestamp(expected)].copy()


def choose_histories(fresh, previous, retry, expected, symbols=EQUITY_SYMBOLS):
    """Never splice adjusted histories from differing retrievals; each symbol
    chooses one full history. Keep earlier verified history on regression/loss.
    retry(symbol) gets a complete history with the same adjustment convention.
    """
    fresh, previous = complete_bars(fresh, expected), complete_bars(previous, expected)
    selected, provenance = [], {}
    for s in dict.fromkeys([*symbols, *fresh.symbol.unique(), *previous.symbol.unique()]):
        old = previous[previous.symbol.eq(s)]
        new = fresh[fresh.symbol.eq(s)]
        def usable(c):
            if c.empty: return False
            if not old.empty and (c.date.max() < old.date.max() or len(c) < .99 * len(old) or not set(old.loc[old.date >= c.date.min(), "date"]).issubset(set(c.date))):
                return False
            return True
        best = new if usable(new) else old
        provenance[s] = 'primary' if usable(new) else 'retained_cache'
        if s in symbols and expected and (best.empty or best.date.max() < pd.Timestamp(expected)):
            try:
                alternate = complete_bars(retry(s), expected)
                alternate = alternate[alternate.symbol.eq(s)]
                if usable(alternate) and (best.empty or alternate.date.max() > best.date.max()):
                    best, provenance[s] = alternate, 'individual_retry'
            except Exception:
                pass
            if best.empty or best.date.max() < pd.Timestamp(expected):
                provenance[s] += "_stale_after_retry"
        if not best.empty:
            selected.append(best)
    return (pd.concat(selected, ignore_index=True) if selected else fresh.iloc[:0]), provenance


def macro_quality(frame, now=None):
    now = pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now)
    data = frame.copy()
    if not data.empty and {'series','date','value'}.issubset(data.columns):
        data['date'] = pd.to_datetime(data.date, errors='coerce', utc=True)
        dates = data.dropna(subset=['date','value']).groupby('series').date.max()
    else:
        dates = {}
    # Publication-lag thresholds, not intraday guarantees. Monthly/weekly
    # series are intentionally not held to equity trading-session dates.
    limits = {'CPIAUCSL':70,'UNRATE':70,'PAYEMS':70,'PCEPI':100,'ICSA':21,'NFCI':21}
    return {s:{'latest': None if pd.isna(d := dates.get(s, pd.NaT)) else d.date().isoformat(),
               'status': 'missing' if pd.isna(d) else ('stale' if (now-d).days > limits.get(s,10) else 'within_publication_window'),
               'max_age_days':limits.get(s,10)} for s in dict.fromkeys([*FRED_SERIES, *limits])}
