from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

BINANCE_ENDPOINTS = [
    "https://data-api.binance.vision",
    "https://api.binance.com",
    "https://api-gcp.binance.com",
    "https://api.binance.us",
]

BYBIT_ENDPOINTS = [
    "https://api.bybit.com",
    "https://api.bytick.com",
]

HOUR_MS = 60 * 60 * 1000

FALLBACK_USDT_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT",
]


def _request_json(urls: List[str], path: str, params: Optional[dict] = None, timeout: int = 20):
    last_err: Optional[Exception] = None
    for base_url in urls:
        url = f"{base_url}{path}"
        for _ in range(2):
            try:
                resp = requests.get(url, params=params, timeout=timeout)
                if resp.status_code == 429:
                    time.sleep(1.5)
                    continue
                if resp.status_code in (403, 451):
                    last_err = requests.HTTPError(f"{resp.status_code} from {base_url}", response=resp)
                    break
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:
                last_err = exc
                time.sleep(0.4)
    if last_err:
        raise last_err
    raise RuntimeError(f"All endpoints failed for {path}")


@st.cache_data(ttl=3600, show_spinner=False)
def get_binance_spot_usdt_symbols() -> List[str]:
    info_json = _request_json(BINANCE_ENDPOINTS, "/api/v3/exchangeInfo")
    symbols_info = info_json.get("symbols", [])
    spot_usdt = {
        s["symbol"]
        for s in symbols_info
        if s.get("status") == "TRADING"
        and s.get("isSpotTradingAllowed", True)
        and s.get("quoteAsset") == "USDT"
        and not any(s["symbol"].endswith(suffix) for suffix in ("UPUSDT", "DOWNUSDT", "BULLUSDT", "BEARUSDT"))
    }
    return sorted(spot_usdt)


@st.cache_data(ttl=3600, show_spinner=False)
def get_bybit_spot_usdt_symbols() -> List[str]:
    info_json = _request_json(
        BYBIT_ENDPOINTS,
        "/v5/market/instruments-info",
        params={"category": "spot"},
    )
    items = info_json.get("result", {}).get("list", [])
    spot_usdt = {
        s["symbol"]
        for s in items
        if s.get("status") == "Trading"
        and s.get("quoteCoin") == "USDT"
        and not any(s["symbol"].endswith(suffix) for suffix in ("3LUSDT", "3SUSDT", "2LUSDT", "2SUSDT"))
    }
    return sorted(spot_usdt)


@st.cache_data(ttl=3600, show_spinner=False)
def get_deduplicated_pairs() -> List[Tuple[str, str]]:
    binance_syms: List[str] = []
    bybit_syms: List[str] = []

    try:
        binance_syms = get_binance_spot_usdt_symbols()
    except Exception:
        binance_syms = []

    try:
        bybit_syms = get_bybit_spot_usdt_symbols()
    except Exception:
        bybit_syms = []

    seen = set()
    pairs: List[Tuple[str, str]] = []

    for sym in binance_syms:
        if sym not in seen:
            seen.add(sym)
            pairs.append((sym, "Binance"))

    for sym in bybit_syms:
        if sym not in seen:
            seen.add(sym)
            pairs.append((sym, "Bybit"))

    if not pairs:
        return [(sym, "Binance") for sym in FALLBACK_USDT_SYMBOLS]

    pairs.sort(key=lambda x: x[0])
    return pairs


def fetch_binance_klines(symbol: str, limit: int) -> pd.DataFrame:
    interval_ms = HOUR_MS
    rows: List[list] = []
    remaining = limit
    end_ms: Optional[int] = None

    while remaining > 0:
        batch_limit = min(1000, remaining)
        params: dict = {
            "symbol": symbol,
            "interval": "1h",
            "limit": batch_limit,
        }
        if end_ms is not None:
            params["endTime"] = end_ms
        batch = _request_json(BINANCE_ENDPOINTS, "/api/v3/klines", params=params)
        if not batch:
            break
        rows = batch + rows
        remaining -= len(batch)
        if len(batch) < batch_limit:
            break
        end_ms = int(batch[0][0]) - interval_ms

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(
        rows,
        columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades",
            "taker_buy_base", "taker_buy_quote", "ignore",
        ],
    )
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)
    df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
    return df.iloc[-limit:].reset_index(drop=True)


def fetch_bybit_klines(symbol: str, limit: int) -> pd.DataFrame:
    rows: List[list] = []
    end_ms: Optional[int] = None
    while len(rows) < limit:
        params = {"category": "spot", "symbol": symbol, "interval": "60", "limit": 1000}
        if end_ms is not None:
            params["end"] = end_ms
        data = _request_json(BYBIT_ENDPOINTS, "/v5/market/kline", params=params)
        if data.get("retCode", 0) != 0:
            raise RuntimeError(data.get("retMsg", "Bybit error"))
        batch = data.get("result", {}).get("list", [])
        if not batch:
            break
        rows += batch  # Bybit returns newest first
        if len(batch) < 1000:
            break
        end_ms = int(batch[-1][0]) - 1
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=["open_time", "open", "high", "low", "close", "volume", "turnover"])
    df["open_time"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)
    df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time")
    return df.iloc[-limit:].reset_index(drop=True)


def fetch_klines(symbol: str, exchange: str, limit: int) -> pd.DataFrame:
    fetch = fetch_bybit_klines if exchange == "Bybit" else fetch_binance_klines
    return fetch(symbol, limit)


@dataclass
class Settings:
    min_high_age: int = 200          # H1 candles between previous high and breakout
    impulse_gain_pct: float = 15.0   # gain that created the previous high...
    impulse_min_bars: int = 5        # ...within 5 to 40 candles before it
    impulse_max_bars: int = 40
    max_ext_pct: float = 15.0        # max close above the previous high
    min_daily_run: int = 3           # consecutive higher daily closes
    base_zone_pct: float = 10.0      # current price in bottom X% of rally range
    min_touches: int = 3             # includes the rally high
    touch_spacing: int = 15
    touch_tol_pct: float = 1.0
    last_touch_max_age: int = 20     # last touch within this many latest candles
    pivot_bars: int = 3              # candles each side of a swing high


@dataclass
class Match:
    symbol: str
    exchange: str
    level_idx: int
    level: float
    bos_idx: int
    base_idx: int
    rally_low: float
    peak_idx: int
    rally_high: float
    daily_run: int
    touches: List[int]
    slope: float
    last_close: float
    base_pos_pct: float


def find_breakouts(highs, lows, closes, s: Settings) -> List[Tuple[int, int]]:
    """(breakout_idx, level_idx) pairs, newest first. One (the highest level) per candle."""
    n = len(closes)
    found = {}
    for p in range(s.impulse_max_bars, n - s.min_high_age):
        level = closes[p]
        # Swing high: highest close of the impulse window
        if level < closes[p - s.impulse_max_bars:p].max():
            continue
        base = lows[p - s.impulse_max_bars:p - s.impulse_min_bars + 1].min()
        if base <= 0 or (highs[p] / base - 1) * 100 < s.impulse_gain_pct:
            continue
        above = np.flatnonzero(closes[p + 1:] > level)
        if above.size == 0:
            continue
        b = p + 1 + int(above[0])  # FIRST close above the level
        if b - p < s.min_high_age:
            continue
        if b not in found or level > closes[found[b]]:
            found[b] = p
    return sorted(found.items(), reverse=True)


def daily_rally(df: pd.DataFrame, b: int, min_days: int) -> Optional[Tuple[int, int, int]]:
    """Run of rising daily closes containing the breakout: (first candle, last candle of
    the run, last candle of the day that ended it). None if too short or still running."""
    days = df["open_time"].dt.floor("D")
    daily = df.groupby(days)["close"].last()
    up = (daily.diff() > 0).to_numpy()
    i = daily.index.get_loc(days.iloc[b])
    if not up[i]:
        return None
    first = last = i
    while first > 0 and up[first - 1]:
        first -= 1
    while last + 1 < len(up) and up[last + 1]:
        last += 1
    if last - first + 1 < min_days or last + 1 >= len(up):
        return None
    start = int(np.flatnonzero(days == daily.index[first])[0])
    end = int(np.flatnonzero(days == daily.index[last])[-1])
    after = int(np.flatnonzero(days == daily.index[last + 1])[-1])
    return start, end, after


def has_second_touch(highs, closes, peak: int, stop: int, s: Settings) -> bool:
    """Did a falling line from the high get its second touch before candle `stop`?"""
    k = s.pivot_bars
    for j in range(peak + s.touch_spacing, stop - k):
        if highs[j] >= highs[j - k:j + k + 1].max() and highs[j] < highs[peak]:
            line = highs[peak] + (highs[j] - highs[peak]) / (j - peak) * np.arange(j - peak + 1)
            if np.all(closes[peak + 1:j + 1] <= line[1:] * (1 + s.touch_tol_pct / 100)):
                return True
    return False


def find_trendline(highs, closes, peak: int, s: Settings) -> Optional[Tuple[float, List[int]]]:
    """Falling line from the rally high with no close above it and enough spaced touches."""
    n, k = len(highs), s.pivot_bars
    tol = s.touch_tol_pct / 100.0
    pivots = [j for j in range(peak + k, n - k) if highs[j] >= highs[j - k:j + k + 1].max()]
    x = np.arange(n - peak)
    best = None
    for anchor in pivots:
        if anchor - peak < s.touch_spacing:
            continue
        slope = (highs[anchor] - highs[peak]) / (anchor - peak)
        if slope >= 0:
            continue
        line = highs[peak] + slope * x
        if np.any(closes[peak + 1:] > line[1:] * (1 + tol)):
            continue
        touches = [peak]
        for j in pivots:
            value = line[j - peak]
            if j - touches[-1] >= s.touch_spacing and value > 0 and abs(highs[j] / value - 1) <= tol:
                touches.append(j)
            elif len(touches) > 1 and j - touches[-2] >= s.touch_spacing and abs(highs[j] / value - 1) <= tol:
                touches[-1] = j  # prefer the more recent touch
        if n - 1 - touches[-1] > s.last_touch_max_age:
            continue
        if len(touches) >= s.min_touches and (best is None or len(touches) > len(best[1])):
            best = (float(slope), touches)
    return best


def detect(df: pd.DataFrame, symbol: str, exchange: str, s: Settings,
           live_price: float) -> Optional[Match]:
    """df holds CLOSED H1 candles only. live_price is the current price."""
    if len(df) < s.min_high_age + s.impulse_max_bars + 1:
        return None
    highs = df["high"].to_numpy(float)
    lows = df["low"].to_numpy(float)
    closes = df["close"].to_numpy(float)
    n = len(df)

    for b, p in find_breakouts(highs, lows, closes, s):
        level = closes[p]
        rally = daily_rally(df, b, s.min_daily_run)
        if rally is None:
            continue
        start, end, after_end = rally
        base = start + int(np.argmin(lows[start:end + 1]))
        low = lows[base]
        peak = base + int(np.argmax(highs[base:after_end + 1]))

        # A close above the high BEFORE the 2nd touch moves the high; after it, discard
        failed = False
        while True:
            above = np.flatnonzero(closes[peak + 1:] > highs[peak])
            if above.size == 0:
                break
            i = peak + 1 + int(above[0])
            if has_second_touch(highs, closes, peak, i, s):
                failed = True
                break
            peak = i
        if failed:
            continue
        high = highs[peak]

        if (closes[b:].max() / level - 1) * 100 > s.max_ext_pct:
            continue
        if np.any(closes[peak + 1:] < low):
            continue
        position = (live_price - low) / (high - low) * 100
        if not 0 <= position <= s.base_zone_pct:
            continue
        run = len(df["open_time"].iloc[start:end + 1].dt.floor("D").unique())
        line = find_trendline(highs, closes, peak, s)
        if line is None:
            continue
        return Match(symbol, exchange, p, float(level), b, base, float(low), peak,
                     float(high), run, line[1], line[0], float(live_price), round(float(position), 2))
    return None


def plot_match_chart(df: pd.DataFrame, m: Match) -> go.Figure:
    start = max(0, m.level_idx - 60)
    sub = df.iloc[start:]
    t = df["open_time"]
    fig = go.Figure(go.Candlestick(x=sub["open_time"], open=sub["open"], high=sub["high"],
                                   low=sub["low"], close=sub["close"], name=m.symbol))
    for y, x0, color, label in ((m.level, m.level_idx, "#2563eb", "Previous high"),
                                (m.rally_high, m.peak_idx, "#dc2626", "Rally high"),
                                (m.rally_low, m.base_idx, "#16a34a", "Rally low")):
        fig.add_trace(go.Scatter(x=[t.iloc[x0], t.iloc[-1]], y=[y, y], mode="lines",
                                 line=dict(color=color, dash="dash"), name=label))
    zone_top = m.rally_low + (m.rally_high - m.rally_low) * st.session_state.get("zone", 10.0) / 100
    fig.add_hrect(y0=m.rally_low, y1=zone_top, fillcolor="rgba(34,197,94,0.18)", line_width=0)
    end_val = m.rally_high + m.slope * (len(df) - 1 - m.peak_idx)
    fig.add_trace(go.Scatter(x=[t.iloc[m.peak_idx], t.iloc[-1]], y=[m.rally_high, end_val],
                             mode="lines", line=dict(color="#ea580c"), name="Trendline"))
    fig.add_trace(go.Scatter(x=[t.iloc[i] for i in m.touches], y=[df["high"].iloc[i] for i in m.touches],
                             mode="markers", marker=dict(size=10, color="#ea580c"), name="Touches"))
    fig.update_layout(title=f"{m.symbol} ({m.exchange}) H1", height=560,
                      xaxis_rangeslider_visible=False, template="plotly_white")
    return fig


def main() -> None:
    st.set_page_config(page_title="H1 Breakout Retrace Screener", layout="wide")
    st.title("Binance & Bybit Spot USDT: H1 Breakout → Retrace to Base")
    d = Settings()
    with st.sidebar:
        st.header("Scan")
        candles = st.slider("H1 candles to load", 1000, 5000, 2000, 500)
        max_symbols = st.number_input("Max pairs (0 = all)", 0, 2000, 0, 50)
        workers = st.slider("Concurrent workers", 2, 12, 6)
        st.header("Pattern rules")
        s = Settings(
            min_high_age=int(st.number_input("Min age of previous high (candles)", 50, 1000, d.min_high_age)),
            impulse_gain_pct=st.number_input("Gain into previous high (%)", 5.0, 100.0, d.impulse_gain_pct),
            max_ext_pct=st.number_input("Max close above previous high (%)", 1.0, 50.0, d.max_ext_pct),
            min_daily_run=int(st.number_input("Consecutive rising daily closes", 1, 10, d.min_daily_run)),
            base_zone_pct=st.slider("Base zone (bottom % of rally)", 5.0, 100.0, d.base_zone_pct, key="zone"),
            min_touches=int(st.number_input("Min trendline touches", 2, 10, d.min_touches)),
            touch_spacing=int(st.number_input("Min candles between touches", 5, 100, d.touch_spacing)),
            touch_tol_pct=st.number_input("Touch tolerance (%)", 0.2, 5.0, d.touch_tol_pct, 0.1),
            last_touch_max_age=int(st.number_input("Last touch within (candles)", 5, 200, d.last_touch_max_age)),
        )
        run = st.button("Run Screener", type="primary", use_container_width=True)

    if run:
        pairs = get_deduplicated_pairs()
        if max_symbols:
            pairs = pairs[: int(max_symbols)]
        progress = st.progress(0.0)
        results, errors = [], 0

        def worker(sym: str, exch: str):
            df = fetch_klines(sym, exch, candles)
            if df.empty:
                return None
            price = float(df["close"].iloc[-1])
            # Drop the unfinished candle so "close" rules use real closes only
            if df["open_time"].iloc[-1] + pd.Timedelta(hours=1) > pd.Timestamp.now(tz="UTC"):
                df = df.iloc[:-1]
            m = detect(df, sym, exch, s, price)
            return (m, df) if m else None

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(worker, *p) for p in pairs]
            for done, fut in enumerate(as_completed(futures), 1):
                try:
                    res = fut.result()
                    if res:
                        results.append(res)
                except Exception:
                    errors += 1
                progress.progress(done / len(futures), text=f"{done}/{len(futures)} | matches {len(results)}")
        results.sort(key=lambda r: r[0].base_pos_pct)
        st.session_state["results"] = results
        st.session_state["errors"] = errors

    results = st.session_state.get("results", [])
    if st.session_state.get("errors"):
        st.warning(f"{st.session_state['errors']} pairs failed to load.")
    if not results:
        st.info("No matches yet. Click Run Screener.")
        return

    table = pd.DataFrame([{
        "Pair": m.symbol, "Exchange": m.exchange, "Previous high": m.level,
        "Breakout (UTC)": df["open_time"].iloc[m.bos_idx].strftime("%Y-%m-%d %H:%M"),
        "Rally low": m.rally_low, "Rally high": m.rally_high, "Daily run": m.daily_run,
        "Touches": len(m.touches), "Price": m.last_close, "Position in range %": m.base_pos_pct,
    } for m, df in results])
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.download_button("Download CSV", table.to_csv(index=False), "h1_matches.csv", "text/csv")
    i = st.selectbox("Inspect pair", range(len(results)), format_func=lambda i: results[i][0].symbol)
    st.plotly_chart(plot_match_chart(results[i][1], results[i][0]), use_container_width=True)


if __name__ == "__main__":
    main()
