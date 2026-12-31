from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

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

TIMEFRAMES = ["1h", "2h", "4h", "1d"]

BINANCE_INTERVAL_MS = {
    "1h": 60 * 60 * 1000,
    "2h": 2 * 60 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
    "1d": 24 * 60 * 60 * 1000,
}

BYBIT_INTERVAL_MAP = {
    "1h": "60",
    "4h": "240",
    "1d": "D",
}

FALLBACK_USDT_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT",
]


@dataclass
class BosRallyMatch:
    symbol: str
    exchange: str
    timeframe: str
    prev_high_idx: int
    prev_high_time: pd.Timestamp
    prev_high_val: float
    bos_idx: int
    bos_time: pd.Timestamp
    bos_close: float
    rally_low: float
    rally_high: float
    rally_candles: int
    rally_gain_pct: float
    rally_peak_idx: int
    rally_peak_time: pd.Timestamp
    candles_since_bos: int
    tl_slope_per_bar: float
    tl_end_value: float
    tl_touches: int
    range_band_low: float
    range_band_high: float
    distance_to_range_pct: float
    last_time: pd.Timestamp
    last_close: float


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


def fetch_binance_klines(symbol: str, interval: str, limit: int = 800) -> pd.DataFrame:
    interval_ms = BINANCE_INTERVAL_MS[interval]
    rows: List[list] = []
    remaining = limit
    end_ms: Optional[int] = None

    while remaining > 0:
        batch_limit = min(1000, remaining)
        params: dict = {
            "symbol": symbol,
            "interval": interval,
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


def _resample_klines(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    if df.empty:
        return df
    tmp = df.set_index("open_time")
    agg = tmp.resample(rule, label="left", closed="left").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }).dropna().reset_index()
    return agg


def fetch_bybit_klines(symbol: str, interval: str, limit: int = 800) -> pd.DataFrame:
    end_dt = datetime.now(timezone.utc)
    if interval == "2h":
        start_ms = int((end_dt - timedelta(days=120)).timestamp() * 1000)
        end_ms = int(end_dt.timestamp() * 1000)
        params = {
            "category": "spot",
            "symbol": symbol,
            "interval": "60",
            "start": start_ms,
            "end": end_ms,
            "limit": min(1000, max(limit * 2, 400)),
        }
        data = _request_json(BYBIT_ENDPOINTS, "/v5/market/kline", params=params)
        batch = data.get("result", {}).get("list", [])
        if not batch:
            return pd.DataFrame()
        df_1h = pd.DataFrame(
            batch,
            columns=["open_time", "open", "high", "low", "close", "volume", "turnover"],
        )
        df_1h["open_time"] = pd.to_datetime(df_1h["open_time"].astype("int64"), unit="ms", utc=True)
        for col in ("open", "high", "low", "close", "volume"):
            df_1h[col] = df_1h[col].astype(float)
        df_1h = df_1h.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
        df_2h = _resample_klines(df_1h, "2h")
        return df_2h.iloc[-limit:].reset_index(drop=True)

    bybit_interval = BYBIT_INTERVAL_MAP[interval]
    duration_days = {"1h": 90, "4h": 260, "1d": 1200}[interval]
    start_ms = int((end_dt - timedelta(days=duration_days)).timestamp() * 1000)
    end_ms = int(end_dt.timestamp() * 1000)

    params = {
        "category": "spot",
        "symbol": symbol,
        "interval": bybit_interval,
        "start": start_ms,
        "end": end_ms,
        "limit": min(1000, max(limit, 200)),
    }
    data = _request_json(BYBIT_ENDPOINTS, "/v5/market/kline", params=params)
    batch = data.get("result", {}).get("list", [])
    if not batch:
        return pd.DataFrame()

    df = pd.DataFrame(
        batch,
        columns=["open_time", "open", "high", "low", "close", "volume", "turnover"],
    )
    df["open_time"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)
    df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
    return df.iloc[-limit:].reset_index(drop=True)


def fetch_klines(symbol: str, exchange: str, interval: str, limit: int = 800) -> pd.DataFrame:
    if exchange == "Bybit":
        return fetch_bybit_klines(symbol, interval, limit=limit)
    return fetch_binance_klines(symbol, interval, limit=limit)


def _find_declining_trendline_from_peak(
    highs: np.ndarray,
    closes: np.ndarray,
    peak_idx: int,
    touch_tol_pct: float = 0.03,
    max_close_break_pct: float = 0.02,
    min_touches: int = 3,
    min_touch_spacing: int = 20,
) -> Optional[Tuple[float, float, int]]:
    """
    Draws a declining trendline starting from the high of the initial rally (`peak_idx`).
    Requires at least `min_touches` (3) touches, where each subsequent touch is at least
    `min_touch_spacing` (20) candles after the previous touch.
    """
    n = len(highs)
    peak_val = float(highs[peak_idx])
    if (n - 1 - peak_idx) < (min_touch_spacing * (min_touches - 1)):
        return None

    candidates: List[int] = []
    for j in range(peak_idx + min_touch_spacing, n - 1):
        if highs[j] >= highs[j - 1] and highs[j] >= highs[j + 1] and highs[j] < peak_val:
            candidates.append(j)
    if not candidates:
        candidates = [j for j in range(peak_idx + min_touch_spacing, n - 1) if highs[j] < peak_val]

    best: Optional[Tuple[int, float, float]] = None
    for j in candidates:
        slope = (float(highs[j]) - peak_val) / float(j - peak_idx)
        if slope >= 0.0:
            continue

        x_rel = np.arange(0, n - peak_idx, dtype=float)
        line_vals = peak_val + slope * x_rel
        sub_closes = closes[peak_idx:]
        sub_highs = highs[peak_idx:]

        if np.any(sub_closes > line_vals * (1.0 + max_close_break_pct)):
            continue

        dist_ratio = np.abs(sub_highs - line_vals) / np.maximum(line_vals, 1e-12)
        total_touches = 1
        last_touch_rel = 0
        for rel_i in range(1, len(sub_highs)):
            if dist_ratio[rel_i] <= touch_tol_pct and (rel_i - last_touch_rel) >= min_touch_spacing:
                total_touches += 1
                last_touch_rel = rel_i

        if total_touches >= min_touches:
            end_val = float(line_vals[-1])
            if best is None or total_touches > best[0]:
                best = (total_touches, float(slope), end_val)

    if best is None:
        return None
    return best[1], best[2], best[0]


def _max_consecutive_green(opens: np.ndarray, closes: np.ndarray, start_idx: int, end_idx: int) -> int:
    if end_idx < start_idx:
        return 0
    best = 0
    cur = 0
    for i in range(start_idx, end_idx + 1):
        if closes[i] > opens[i]:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def detect_bos_rally_range_match(
    df: pd.DataFrame,
    symbol: str,
    exchange: str,
    timeframe: str,
    bos_lookback: int = 200,
    min_candles_after_bos: int = 300,
    range_proximity_pct: float = 10.0,
    min_rally_gain_pct: float = 20.0,
    min_rally_candles: int = 40,
    max_rally_candles: int = 100,
    min_tl_touches: int = 3,
    min_touch_spacing: int = 20,
    touch_tol_pct: float = 0.03,
    max_post_bos_ext_pct: float = 15.0,
    min_rally_green_candles: int = 3,
) -> Optional[BosRallyMatch]:
    """
    BOS + Rally + Range Retest Screener (no consecutive green-candle requirement):
      1. Finds a Break of Structure (BOS) where a candle closes above the highest high
         of the prior `bos_lookback` candles (default 200).
      2. Measures the initial rally from the swing low leading into the BOS up to the
         rally peak after the BOS (must gain >= `min_rally_gain_pct`).
      3. Confirms at least `min_candles_after_bos` (default 300) candles have formed
         since the BOS/rally event.
      4. Checks if the current close is within `range_proximity_pct` (default 10%) of
         the initial rally's [rally_low, rally_high] range.
    """
    n = len(df)
    if n < bos_lookback + min_candles_after_bos + 2:
        return None

    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    times = df["open_time"]

    last_close = float(closes[-1])
    last_time = times.iloc[-1]

    # Search from most recent valid BOS index backwards
    max_bos_idx = n - 1 - min_candles_after_bos
    for bos_idx in range(max_bos_idx, bos_lookback - 1, -1):
        win_start = bos_idx - bos_lookback
        # Rule 1 (v13): Confirm BOS using CLOSE of candles instead of highs
        prev_high_rel = int(np.argmax(closes[win_start:bos_idx]))
        prev_high_idx = win_start + prev_high_rel
        prev_high_val = float(closes[prev_high_idx])

        bos_close = float(closes[bos_idx])
        if bos_close <= prev_high_val:
            continue

        # Rally low from the trough preceding BOS, rally high up to post-BOS peak
        low_seg = lows[prev_high_idx : bos_idx + 1]
        rally_low_idx = prev_high_idx + int(np.argmin(low_seg))
        rally_low = float(lows[rally_low_idx])

        post_end = min(n, rally_low_idx + max_rally_candles + 1)
        if post_end <= bos_idx:
            continue
        high_seg = highs[bos_idx:post_end]
        rally_peak_idx = bos_idx + int(np.argmax(high_seg))
        rally_high = float(highs[rally_peak_idx])

        # Rule 2 (v13): Rally must NOT make more than 15% above previous high (measured from CLOSE of candles)
        max_close_after_prev = float(np.max(closes[bos_idx:post_end]))
        post_bos_ext_pct = ((max_close_after_prev - prev_high_val) / max(prev_high_val, 1e-12)) * 100.0
        if post_bos_ext_pct > max_post_bos_ext_pct:
            continue

        rally_candles = rally_peak_idx - rally_low_idx + 1
        if rally_candles < min_rally_candles or rally_candles > max_rally_candles:
            continue

        if _max_consecutive_green(opens, closes, rally_low_idx, rally_peak_idx) < min_rally_green_candles:
            continue

        if rally_low <= 0 or rally_high <= rally_low:
            continue

        rally_gain_pct = ((rally_high - rally_low) / rally_low) * 100.0
        if rally_gain_pct < min_rally_gain_pct:
            continue

        # Trendline starting from rally peak high: >=3 touches, >=20 candles spacing
        tl = _find_declining_trendline_from_peak(
            highs=highs,
            closes=closes,
            peak_idx=rally_peak_idx,
            touch_tol_pct=touch_tol_pct,
            min_touches=min_tl_touches,
            min_touch_spacing=min_touch_spacing,
        )
        if tl is None:
            continue
        slope_per_bar, tl_end_val, tl_touches = tl

        rally_range = rally_high - rally_low
        margin = rally_range * (range_proximity_pct / 100.0)
        band_low = rally_low - margin
        band_high = rally_high + margin

        if band_low <= last_close <= band_high:
            if last_close < rally_low:
                dist_pct = ((rally_low - last_close) / max(rally_range, 1e-12)) * 100.0
            elif last_close > rally_high:
                dist_pct = ((last_close - rally_high) / max(rally_range, 1e-12)) * 100.0
            else:
                dist_pct = 0.0

            return BosRallyMatch(
                symbol=symbol,
                exchange=exchange,
                timeframe=timeframe,
                prev_high_idx=prev_high_idx,
                prev_high_time=times.iloc[prev_high_idx],
                prev_high_val=prev_high_val,
                bos_idx=bos_idx,
                bos_time=times.iloc[bos_idx],
                bos_close=bos_close,
                rally_low=rally_low,
                rally_high=rally_high,
                rally_candles=int(rally_candles),
                rally_gain_pct=round(rally_gain_pct, 2),
                rally_peak_idx=int(rally_peak_idx),
                rally_peak_time=times.iloc[rally_peak_idx],
                candles_since_bos=int((n - 1) - bos_idx),
                tl_slope_per_bar=float(slope_per_bar),
                tl_end_value=float(tl_end_val),
                tl_touches=int(tl_touches),
                range_band_low=band_low,
                range_band_high=band_high,
                distance_to_range_pct=round(dist_pct, 2),
                last_time=last_time,
                last_close=last_close,
            )

    return None


def plot_match_chart(df: pd.DataFrame, match: BosRallyMatch) -> go.Figure:
    start_idx = max(0, match.prev_high_idx - 20)
    sub = df.iloc[start_idx:].copy()

    fig = go.Figure(
        data=[
            go.Candlestick(
                x=sub["open_time"],
                open=sub["open"],
                high=sub["high"],
                low=sub["low"],
                close=sub["close"],
                name=f"{match.symbol} ({match.timeframe.upper()})",
            )
        ]
    )

    # Previous 200-candle high (BOS level)
    fig.add_shape(
        type="line",
        x0=match.prev_high_time,
        x1=match.last_time,
        y0=match.prev_high_val,
        y1=match.prev_high_val,
        line=dict(color="#2563eb", width=2.0, dash="dash"),
    )

    # Initial rally low & high + 10% proximity band
    fig.add_hrect(
        y0=match.rally_low,
        y1=match.rally_high,
        fillcolor="rgba(34, 197, 94, 0.14)",
        layer="below",
        line_width=0,
    )
    fig.add_hrect(
        y0=match.range_band_low,
        y1=match.range_band_high,
        fillcolor="rgba(59, 130, 246, 0.08)",
        layer="below",
        line_width=0,
    )

    # Declining trendline starting from the high of the initial rally
    fig.add_shape(
        type="line",
        x0=match.rally_peak_time,
        x1=match.last_time,
        y0=match.rally_high,
        y1=match.tl_end_value,
        line=dict(color="#dc2626", width=2.2),
    )

    fig.add_annotation(
        x=match.bos_time,
        y=match.bos_close,
        text="BOS Close",
        showarrow=True,
        arrowhead=2,
        yshift=18,
        font=dict(size=11, color="#111827"),
    )

    fig.update_layout(
        title=(
            f"{match.symbol} ({match.exchange}) — {match.timeframe.upper()} | "
            f"BOS > {match.prev_high_val:.6g} | Rally: +{match.rally_gain_pct}% | "
            f"Bars Since BOS: {match.candles_since_bos}"
        ),
        xaxis_rangeslider_visible=False,
        height=540,
        template="plotly_white",
    )
    return fig


def main() -> None:
    st.set_page_config(
        page_title="Binance & Bybit — BOS & Rally Range Screener (H1 / H2 / H4 / D1)",
        layout="wide",
    )
    st.title("Binance & Bybit Spot USDT — BOS & Rally Range Screener")
    st.caption(
        "Scans deduplicated Spot USDT pairs on **Binance** and **Bybit** across **1H, 2H, 4H, and 1D**. "
        "No consecutive green-candle rule: looks for a **close above the previous 200-candle highest close (BOS)**, max **15% extension above that close**, "
        "**≥300 candles formed** since BOS, and current price **within 10%** of the initial rally range."
    )

    with st.sidebar:
        st.header("Scan Settings")
        timeframes = st.multiselect("Timeframes", TIMEFRAMES, default=TIMEFRAMES)
        candle_limit = st.slider("Lookback Candles", min_value=520, max_value=1500, value=900, step=50)
        max_symbols = st.slider("Max Pairs to Scan (0 = All)", min_value=0, max_value=1000, value=200, step=25)
        workers = st.slider("Concurrent Workers", min_value=2, max_value=16, value=8)

        st.divider()
        st.header("BOS & Rally Rules")
        bos_lookback = st.number_input("Previous Close High Lookback (BOS)", value=200, min_value=20, max_value=500, step=10)
        max_post_bos_ext_pct = st.slider("Max Rally Extension Above Prev High (Close %)", min_value=1.0, max_value=50.0, value=15.0, step=1.0)
        min_candles_after_bos = st.number_input("Min Candles Formed Since BOS", value=300, min_value=10, max_value=1000, step=25)
        range_proximity_pct = st.slider("Range Proximity Band (%)", min_value=0.0, max_value=50.0, value=10.0, step=1.0)
        min_rally_gain_pct = st.number_input("Min Initial Rally Gain %", value=20.0, min_value=1.0, max_value=500.0, step=2.5)
        min_rally_candles = st.number_input("Min Initial Rally Candles", value=40, min_value=5, max_value=200, step=5)
        max_rally_candles = st.number_input("Max Initial Rally Candles", value=100, min_value=10, max_value=300, step=5)
        min_rally_green_candles = st.number_input("Min Consecutive Green Candles in Rally", value=3, min_value=1, max_value=20, step=1)
        min_tl_touches = st.number_input("Min Trendline Touches (incl. High)", value=3, min_value=2, max_value=10, step=1)
        min_touch_spacing = st.number_input("Min Candles Between Touches", value=20, min_value=5, max_value=100, step=1)
        touch_tol_pct = st.number_input("Trendline Touch Tolerance (%)", value=3.0, min_value=0.5, max_value=10.0, step=0.5) / 100.0

        run_scan = st.button("Run Screener", type="primary", use_container_width=True)

    if not timeframes:
        st.warning("Please select at least one timeframe (1h, 2h, 4h, or 1d).")
        return

    if "bos_matches" not in st.session_state:
        st.session_state["bos_matches"] = []
        st.session_state["bos_cache"] = {}

    if run_scan:
        with st.spinner("Loading deduplicated Spot USDT pairs from Binance & Bybit..."):
            pairs = get_deduplicated_pairs()
            if max_symbols > 0:
                pairs = pairs[:max_symbols]

        tasks = [(sym, exch, tf) for sym, exch in pairs for tf in timeframes]
        total = len(tasks)
        progress = st.progress(0.0, text=f"Scanning 0/{total} tasks...")

        matches: List[BosRallyMatch] = []
        cache: Dict[Tuple[str, str, str], pd.DataFrame] = {}
        done = 0

        def _worker(sym: str, exch: str, tf: str):
            df = fetch_klines(sym, exch, tf, limit=candle_limit)
            if df.empty:
                return sym, exch, tf, df, None
            res = detect_bos_rally_range_match(
                df=df,
                symbol=sym,
                exchange=exch,
                timeframe=tf,
                bos_lookback=int(bos_lookback),
                min_candles_after_bos=int(min_candles_after_bos),
                range_proximity_pct=float(range_proximity_pct),
                min_rally_gain_pct=float(min_rally_gain_pct),
                min_rally_candles=int(min_rally_candles),
                max_rally_candles=int(max_rally_candles),
                min_tl_touches=int(min_tl_touches),
                min_touch_spacing=int(min_touch_spacing),
                touch_tol_pct=float(touch_tol_pct),
                max_post_bos_ext_pct=float(max_post_bos_ext_pct),
                min_rally_green_candles=int(min_rally_green_candles),
            )
            return sym, exch, tf, df, res

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_worker, s, e, t) for s, e, t in tasks]
            for fut in as_completed(futures):
                done += 1
                try:
                    sym, exch, tf, df, res = fut.result()
                    if res is not None:
                        cache[(sym, exch, tf)] = df
                        matches.append(res)
                except Exception:
                    pass
                progress.progress(done / max(total, 1), text=f"Scanning {done}/{total} | Matches: {len(matches)}")

        matches.sort(key=lambda m: (m.timeframe, m.distance_to_range_pct, -m.rally_gain_pct, m.symbol))
        st.session_state["bos_matches"] = matches
        st.session_state["bos_cache"] = cache

    matches = st.session_state["bos_matches"]
    cache = st.session_state["bos_cache"]

    if not matches:
        st.info("No matching pairs found yet. Click **Run Screener** to scan.")
        return

    rows = [
        {
            "Sr.no.": idx + 1,
            "Pair": f"{m.symbol} ({m.timeframe.upper()} | {m.exchange})",
            "Prev High": m.prev_high_val,
            "BOS Time": m.bos_time.strftime("%Y-%m-%d %H:%M"),
            "BOS Close": m.bos_close,
            "Rally Low": m.rally_low,
            "Rally High": m.rally_high,
            "Rally Candles": m.rally_candles,
            "Rally Gain %": m.rally_gain_pct,
            "TL Touches": m.tl_touches,
            "Bars Since BOS": m.candles_since_bos,
            "Dist to Range %": m.distance_to_range_pct,
            "Last Close": m.last_close,
        }
        for idx, m in enumerate(matches)
    ]
    df_out = pd.DataFrame(rows)

    c1, c2 = st.columns(2)
    c1.metric("Matches Found", len(df_out))
    c2.metric("Unique Pairs", len({m.symbol for m in matches}))

    st.dataframe(df_out, use_container_width=True, hide_index=True)
    st.download_button(
        "Download CSV",
        data=df_out.to_csv(index=False).encode("utf-8"),
        file_name="binance_bybit_bos_rally_h1_h2_h4_d1.csv",
        mime="text/csv",
    )

    st.subheader("Pattern Chart Inspector")
    labels = [
        f"{m.symbol} | {m.timeframe.upper()} | {m.exchange} | BOS: {m.bos_time.strftime('%Y-%m-%d')} | Bars: {m.candles_since_bos}"
        for m in matches
    ]
    sel = st.selectbox("Select pair to inspect", range(len(labels)), format_func=lambda i: labels[i])
    chosen = matches[sel]
    df_sel = cache.get((chosen.symbol, chosen.exchange, chosen.timeframe))
    if df_sel is not None and not df_sel.empty:
        st.plotly_chart(plot_match_chart(df_sel, chosen), use_container_width=True)


if __name__ == "__main__":
    main()
