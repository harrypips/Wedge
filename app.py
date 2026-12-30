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

TIMEFRAMES = ["4h"]

BINANCE_INTERVAL_MS = {
    "4h": 4 * 60 * 60 * 1000,
    "1d": 24 * 60 * 60 * 1000,
    "1w": 7 * 24 * 60 * 60 * 1000,
}

BYBIT_INTERVAL_MAP = {
    "4h": "240",
    "1d": "D",
    "1w": "W",
}

FALLBACK_USDT_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT",
]


@dataclass
class DescendingTriangleMatch:
    symbol: str
    exchange: str
    timeframe: str
    rally_start_idx: int
    rally_peak_idx: int
    rally_start_time: pd.Timestamp
    rally_peak_time: pd.Timestamp
    baseline: float
    rally_peak_high: float
    rally_last_bull_close_idx: int
    rally_last_bull_close_val: float
    rally_move_pct: float
    rally_candles: int
    rally_body_pct: float
    rally_wick_pct: float
    r1_retrace_idx: int
    r1_retrace_time: pd.Timestamp
    r1_retrace_low: float
    r1_retrace_depth_pct: float
    r2_peak_idx: int
    r2_peak_time: pd.Timestamp
    r2_peak_high: float
    r2_retrace_low: float
    r2_retrace_depth_pct: float
    retrace_candles: int
    retrace_low: float
    retrace_depth_pct: float
    max_consec_closes_below: int
    total_closes_below: int
    tl_slope_per_bar: float
    tl_end_value: float
    tl_touches: int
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


def fetch_binance_klines(symbol: str, interval: str, limit: int = 500) -> pd.DataFrame:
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


def fetch_bybit_klines(symbol: str, interval: str, limit: int = 500) -> pd.DataFrame:
    bybit_interval = BYBIT_INTERVAL_MAP[interval]
    end_dt = datetime.now(timezone.utc)
    duration_days = {"4h": 140, "1d": 600, "1w": 3650}[interval]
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


def fetch_klines(symbol: str, exchange: str, interval: str, limit: int = 500) -> pd.DataFrame:
    if exchange == "Bybit":
        return fetch_bybit_klines(symbol, interval, limit=limit)
    return fetch_binance_klines(symbol, interval, limit=limit)


def _max_consecutive_true(mask: np.ndarray) -> int:
    max_run = 0
    current = 0
    for val in mask:
        if val:
            current += 1
            if current > max_run:
                max_run = current
        else:
            current = 0
    return max_run


def _find_declining_trendline_from_peak(
    highs: np.ndarray,
    closes: np.ndarray,
    peak_idx: int,
    touch_tol_pct: float = 0.025,
    max_close_break_pct: float = 0.02,
    min_bars: int = 50,
    min_touch_spacing: int = 10,
) -> Optional[Tuple[float, float, int]]:
    n = len(highs)
    peak_val = highs[peak_idx]
    retrace_len = (n - 1) - peak_idx
    if retrace_len < min_bars:
        return None

    candidates: List[int] = []
    for j in range(peak_idx + min_touch_spacing, n - 1):
        if highs[j] >= highs[j - 1] and highs[j] >= highs[j + 1]:
            if highs[j] < peak_val:
                candidates.append(j)

    if not candidates:
        candidates = [j for j in range(peak_idx + min_touch_spacing, n - 1) if highs[j] < peak_val]

    best: Optional[Tuple[int, float, float]] = None
    for j in candidates:
        slope = (highs[j] - peak_val) / float(j - peak_idx)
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
            if dist_ratio[rel_i] <= touch_tol_pct:
                if (rel_i - last_touch_rel) >= min_touch_spacing:
                    total_touches += 1
                    last_touch_rel = rel_i

        if total_touches < 2:
            continue

        end_val = float(line_vals[-1])
        if best is None or total_touches > best[0]:
            best = (total_touches, float(slope), end_val)

    if best is None:
        return None
    return best[1], best[2], best[0]


def _find_h4_initial_rallies(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    min_rally_move_pct: float = 25.0,
    min_rally_candles: int = 10,
    max_rally_candles: int = 40,
    min_body_pct: float = 60.0,
    max_wick_pct: float = 30.0,
    max_post_peak_idx: int = 0,
) -> List[Tuple[int, int, int, float, float, float, float, int, float, float]]:
    """
    Finds candidate initial bullish rallies strictly on H4 candles (counted from low to high):
      - Length: >= min_rally_candles (default 10) up to max_rally_candles (default 40)
      - Move from rally low to rally high >= min_rally_move_pct (default 25%)
      - Rally body share >= min_body_pct (default 60%)
      - Rally wick share <= max_wick_pct (default 30%); discards rallies with > 30% wicks
    """
    n = len(highs)
    if n < min_rally_candles + 2 or max_post_peak_idx <= min_rally_candles:
        return []

    ranges = np.maximum(highs - lows, 1e-12)
    bodies = np.abs(closes - opens)
    candidates: List[Tuple[int, int, int, float, float, float, float, int, float, float]] = []

    for peak_idx in range(max_post_peak_idx, min_rally_candles - 2, -1):
        peak_high = float(highs[peak_idx])
        best_for_peak = None

        for r_len in range(min_rally_candles, max_rally_candles + 1):
            start_idx = peak_idx - r_len + 1
            if start_idx < 0:
                break
            base_low = float(lows[start_idx])
            start_open = float(opens[start_idx])
            peak_close = float(closes[peak_idx])

            if base_low <= 0 or peak_high <= base_low:
                continue
            if peak_close <= start_open:
                continue

            if start_idx > 0 and base_low > float(np.min(lows[max(0, start_idx - 3) : start_idx + 1])):
                continue

            move_pct = ((peak_high - base_low) / base_low) * 100.0
            if move_pct < min_rally_move_pct:
                continue

            total_range = peak_high - base_low
            body_span = peak_close - start_open
            body_pct = (body_span / max(total_range, 1e-12)) * 100.0

            seg_range = float(np.sum(ranges[start_idx : peak_idx + 1]))
            seg_body = float(np.sum(bodies[start_idx : peak_idx + 1]))
            seg_wick_pct = max(0.0, ((seg_range - seg_body) / max(seg_range, 1e-12)) * 100.0)
            span_wick_pct = max(0.0, 100.0 - body_pct)
            wick_pct = max(seg_wick_pct, span_wick_pct)

            if body_pct < min_body_pct or wick_pct > max_wick_pct:
                continue

            bull_indices = np.where(closes[start_idx : peak_idx + 1] > opens[start_idx : peak_idx + 1])[0]
            if len(bull_indices) == 0:
                continue
            last_bull_idx = int(start_idx + bull_indices[-1])
            last_bull_close_val = float(closes[last_bull_idx])

            cand = (
                start_idx,
                peak_idx,
                last_bull_idx,
                base_low,
                peak_high,
                last_bull_close_val,
                round(move_pct, 2),
                int(r_len),
                round(body_pct, 1),
                round(wick_pct, 1),
            )
            if best_for_peak is None or cand[6] > best_for_peak[6]:
                best_for_peak = cand

        if best_for_peak is not None:
            candidates.append(best_for_peak)

    return candidates


def detect_qnt_style_wedge(
    df: pd.DataFrame,
    symbol: str,
    exchange: str,
    timeframe: str = "4h",
    min_rally_move_pct: float = 25.0,
    min_rally_candles: int = 10,
    max_rally_candles: int = 40,
    min_body_pct: float = 60.0,
    max_wick_pct: float = 30.0,
    min_retrace_candles: int = 50,
    min_r1_retrace_pct: float = 70.0,
    min_r2_retrace_pct: float = 90.0,
    max_consec_closes_below: int = 2,
    min_tl_touches: int = 3,
    touch_tol_pct: float = 0.03,
    min_touch_spacing: int = 10,
) -> Optional[DescendingTriangleMatch]:
    n = len(df)
    if n < min_rally_candles + min_retrace_candles + 2:
        return None

    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    times = df["open_time"]

    max_post_peak_idx = n - min_retrace_candles - 2
    rallies = _find_h4_initial_rallies(
        opens=opens,
        highs=highs,
        lows=lows,
        closes=closes,
        min_rally_move_pct=min_rally_move_pct,
        min_rally_candles=min_rally_candles,
        max_rally_candles=max_rally_candles,
        min_body_pct=min_body_pct,
        max_wick_pct=max_wick_pct,
        max_post_peak_idx=max_post_peak_idx,
    )
    if not rallies:
        return None

    for (
        best_start_idx,
        peak_idx,
        last_bull_idx,
        baseline,
        peak_high,
        last_bull_close_val,
        best_move,
        rally_candles,
        body_pct_val,
        wick_pct_val,
    ) in rallies:
        if np.any(closes[peak_idx + 1 :] > peak_high):
            continue

        rally_range = peak_high - baseline
        if rally_range <= 0:
            continue

        retrace_closes = closes[peak_idx + 1 :]
        retrace_lows = lows[peak_idx + 1 :]
        retrace_len = len(retrace_closes)
        if retrace_len < min_retrace_candles:
            continue

        below_mask = retrace_closes < baseline
        max_consec = _max_consecutive_true(below_mask)
        if max_consec > max_consec_closes_below:
            continue

        total_below = int(np.sum(below_mask))

        r1_target_price = peak_high - (min_r1_retrace_pct / 100.0) * rally_range
        qualifying_r1 = np.where(lows[peak_idx + 1 : n - 2] <= r1_target_price)[0]
        if len(qualifying_r1) == 0:
            continue

        r1_rel = int(qualifying_r1[0])
        r1_low_idx = peak_idx + 1 + r1_rel
        r1_low = float(lows[r1_low_idx])
        for k in range(r1_low_idx + 1, min(n - 2, r1_low_idx + 15)):
            if lows[k] <= r1_low:
                r1_low = float(lows[k])
                r1_low_idx = k

        r1_depth_pct = ((peak_high - r1_low) / rally_range) * 100.0
        if r1_depth_pct < min_r1_retrace_pct:
            continue

        if r1_low_idx + 2 >= n:
            continue
        r2_search_highs = highs[r1_low_idx + 1 : n - 1]
        if len(r2_search_highs) == 0:
            continue
        r2_peak_rel = int(np.argmax(r2_search_highs))
        r2_peak_idx = r1_low_idx + 1 + r2_peak_rel
        r2_peak_high = float(highs[r2_peak_idx])
        r2_range = r2_peak_high - r1_low
        if r2_range <= 0 or r2_peak_high <= r1_low:
            continue

        r2_after_lows = lows[r2_peak_idx + 1 :]
        if len(r2_after_lows) == 0:
            continue
        r2_retrace_low = float(np.min(r2_after_lows))
        r2_depth_pct = ((r2_peak_high - r2_retrace_low) / r2_range) * 100.0
        if r2_depth_pct < min_r2_retrace_pct:
            continue

        tl = _find_declining_trendline_from_peak(
            highs=highs,
            closes=closes,
            peak_idx=peak_idx,
            touch_tol_pct=touch_tol_pct,
            min_bars=min_retrace_candles,
            min_touch_spacing=min_touch_spacing,
        )
        if tl is None:
            continue

        slope_per_bar, tl_end_val, tl_touches = tl
        if tl_touches < min_tl_touches:
            continue

        retrace_min_low = float(np.min(retrace_lows))
        return DescendingTriangleMatch(
            symbol=symbol,
            exchange=exchange,
            timeframe="4h",
            rally_start_idx=best_start_idx,
            rally_peak_idx=peak_idx,
            rally_start_time=times.iloc[best_start_idx],
            rally_peak_time=times.iloc[peak_idx],
            baseline=baseline,
            rally_peak_high=float(peak_high),
            rally_last_bull_close_idx=int(last_bull_idx),
            rally_last_bull_close_val=float(last_bull_close_val),
            rally_move_pct=round(float(best_move), 2),
            rally_candles=int(rally_candles),
            rally_body_pct=body_pct_val,
            rally_wick_pct=wick_pct_val,
            r1_retrace_idx=r1_low_idx,
            r1_retrace_time=times.iloc[r1_low_idx],
            r1_retrace_low=r1_low,
            r1_retrace_depth_pct=round(float(r1_depth_pct), 1),
            r2_peak_idx=r2_peak_idx,
            r2_peak_time=times.iloc[r2_peak_idx],
            r2_peak_high=r2_peak_high,
            r2_retrace_low=r2_retrace_low,
            r2_retrace_depth_pct=round(float(r2_depth_pct), 1),
            retrace_candles=int(retrace_len),
            retrace_low=retrace_min_low,
            retrace_depth_pct=round(float(r1_depth_pct), 1),
            max_consec_closes_below=int(max_consec),
            total_closes_below=total_below,
            tl_slope_per_bar=float(slope_per_bar),
            tl_end_value=float(tl_end_val),
            tl_touches=int(tl_touches),
            last_time=times.iloc[-1],
            last_close=float(closes[-1]),
        )

    return None


def plot_match_chart(df: pd.DataFrame, match: DescendingTriangleMatch) -> go.Figure:
    start_idx = max(0, match.rally_start_idx - 12)
    sub = df.iloc[start_idx:].copy()

    fig = go.Figure(
        data=[
            go.Candlestick(
                x=sub["open_time"],
                open=sub["open"],
                high=sub["high"],
                low=sub["low"],
                close=sub["close"],
                name=f"{match.symbol} (4H)",
            )
        ]
    )

    fig.add_shape(
        type="line",
        x0=match.rally_start_time,
        x1=match.last_time,
        y0=match.baseline,
        y1=match.baseline,
        line=dict(color="#111827", width=2.2),
    )

    # 1st trendline: starts from high of initial rally
    fig.add_shape(
        type="line",
        x0=match.rally_peak_time,
        x1=match.last_time,
        y0=match.rally_peak_high,
        y1=match.tl_end_value,
        line=dict(color="#2563eb", width=2.2),
    )

    # 2nd trendline: starts from close of last bullish candle in the rally
    last_bull_time = df["open_time"].iloc[match.rally_last_bull_close_idx]
    tl2_end_val = match.tl_end_value * (match.rally_last_bull_close_val / max(match.rally_peak_high, 1e-12))
    fig.add_shape(
        type="line",
        x0=last_bull_time,
        x1=match.last_time,
        y0=match.rally_last_bull_close_val,
        y1=tl2_end_val,
        line=dict(color="#dc2626", width=2.0, dash="dash"),
    )

    fig.add_annotation(
        x=match.rally_start_time,
        y=match.baseline,
        text="Rally Bottom (Baseline)",
        showarrow=True,
        arrowhead=2,
        yshift=-22,
        font=dict(size=11, color="#111827"),
    )

    fig.update_layout(
        title=(
            f"{match.symbol} ({match.exchange}) — 4H | "
            f"Rally: +{match.rally_move_pct}% ({match.rally_candles}x 4H, {match.rally_body_pct}% body) | "
            f"1st/2nd Retrace: {match.r1_retrace_depth_pct}%/{match.r2_retrace_depth_pct}% | "
            f"TL Touches: {match.tl_touches}"
        ),
        xaxis_rangeslider_visible=False,
        height=540,
        template="plotly_white",
    )
    return fig


def main() -> None:
    st.set_page_config(
        page_title="Binance & Bybit — H4 Rally & Descending Wedge Screener",
        layout="wide",
    )
    st.title("Binance & Bybit Spot USDT — H4 Rally & Descending Wedge Screener")
    st.caption(
        "Scans Spot USDT pairs on **Binance** and **Bybit** (shared pairs from Binance only) on **4H only**. "
        "Initial rally uses **H4 candles** (≥10 candles, ≥25% low-to-high move, ≥60% body ratio)."
    )

    with st.sidebar:
        st.header("Scan Settings")
        timeframes = ["4h"]
        st.info("Timeframe locked to **4H** (initial rally and wedge both use **4H** candles).")
        candle_limit = st.slider("4H Lookback Candles", min_value=100, max_value=500, value=500, step=50)
        max_symbols = st.slider("Max Pairs to Scan (0 = All)", min_value=0, max_value=1000, value=200, step=25)
        workers = st.slider("Concurrent Workers", min_value=2, max_value=16, value=8)

        st.divider()
        st.header("Rally & Wedge Rules")
        min_rally_move_pct = st.number_input("Min H4 Rally Move % (Low to High)", value=25.0, min_value=5.0, max_value=500.0, step=5.0)
        min_rally_candles = st.number_input("Min H4 Rally Candles", value=10, min_value=10, max_value=80, step=1)
        max_rally_candles = st.number_input("Max H4 Rally Candles", value=40, min_value=10, max_value=150, step=5)
        min_body_pct = st.slider("Min Rally Body %", min_value=60, max_value=95, value=60, step=5)
        max_wick_pct = st.slider("Max Rally Wick % (Discard > 30%)", min_value=5, max_value=30, value=30, step=5)
        min_retrace_candles = st.number_input("Min 4H Candles Inside Wedge", value=50, min_value=50, max_value=300, step=5)
        min_r1_retrace_pct = st.slider("Min 1st Rally Retracement Depth (%)", min_value=50, max_value=100, value=70, step=5)
        min_r2_retrace_pct = st.slider("Min 2nd Rally Retracement Depth (%)", min_value=50, max_value=100, value=90, step=5)
        max_consec_below = st.number_input("Max Consecutive Closes Below Baseline", value=2, min_value=0, max_value=5, step=1)
        min_tl_touches = st.number_input("Min Declining Line Touches (incl. Peak)", value=3, min_value=2, max_value=10, step=1)
        min_touch_spacing = st.number_input("Min Candles Between Touches", value=10, min_value=1, max_value=100, step=1)
        touch_tol_pct = st.number_input("Trendline Touch Tolerance (%)", value=3.0, min_value=0.5, max_value=10.0, step=0.5) / 100.0

        run_scan = st.button("Run Screener", type="primary", use_container_width=True)

    if "wedge_matches" not in st.session_state:
        st.session_state["wedge_matches"] = []
        st.session_state["wedge_cache"] = {}

    if run_scan:
        with st.spinner("Loading deduplicated Spot USDT pairs from Binance & Bybit..."):
            pairs = get_deduplicated_pairs()
            if max_symbols > 0:
                pairs = pairs[:max_symbols]

        tasks = [(sym, exch, tf) for sym, exch in pairs for tf in timeframes]
        total = len(tasks)
        progress = st.progress(0.0, text=f"Scanning 0/{total} tasks...")

        matches: List[DescendingTriangleMatch] = []
        cache: Dict[Tuple[str, str, str], pd.DataFrame] = {}
        done = 0

        def _worker(sym: str, exch: str, tf: str):
            df = fetch_klines(sym, exch, "4h", limit=candle_limit)
            if df.empty:
                return sym, exch, tf, df, None
            res = detect_qnt_style_wedge(
                df=df,
                symbol=sym,
                exchange=exch,
                timeframe="4h",
                min_rally_move_pct=float(min_rally_move_pct),
                min_rally_candles=int(min_rally_candles),
                max_rally_candles=int(max_rally_candles),
                min_body_pct=float(min_body_pct),
                max_wick_pct=float(max_wick_pct),
                min_retrace_candles=int(min_retrace_candles),
                min_r1_retrace_pct=float(min_r1_retrace_pct),
                min_r2_retrace_pct=float(min_r2_retrace_pct),
                max_consec_closes_below=int(max_consec_below),
                min_tl_touches=int(min_tl_touches),
                touch_tol_pct=float(touch_tol_pct),
                min_touch_spacing=int(min_touch_spacing),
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

        matches.sort(key=lambda m: (-m.tl_touches, -m.r1_retrace_depth_pct, m.symbol))
        st.session_state["wedge_matches"] = matches
        st.session_state["wedge_cache"] = cache

    matches = st.session_state["wedge_matches"]
    cache = st.session_state["wedge_cache"]

    if not matches:
        st.info("No matching 4H descending wedge patterns found yet. Click **Run Screener** to scan.")
        return

    rows = [
        {
            "Sr.no.": idx + 1,
            "Pair": f"{m.symbol} (4H | {m.exchange})",
            "Rally Start Date": m.rally_start_time.strftime("%Y-%m-%d"),
            "Rally Peak Date": m.rally_peak_time.strftime("%Y-%m-%d"),
            "Rally %": m.rally_move_pct,
            "Rally Candles": m.rally_candles,
            "Body %": m.rally_body_pct,
            "Wick %": m.rally_wick_pct,
            "Wedge Candles": m.retrace_candles,
            "1st Retrace %": m.r1_retrace_depth_pct,
            "2nd Retrace %": m.r2_retrace_depth_pct,
            "TL Touches": m.tl_touches,
            "Max Consec < Base": m.max_consec_closes_below,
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
        file_name="binance_bybit_h4_rally_descending_wedge.csv",
        mime="text/csv",
    )

    st.subheader("Pattern Chart Inspector")
    labels = [
        f"{m.symbol} | 4H | {m.exchange} | Peak: {m.rally_peak_time.strftime('%Y-%m-%d')} | Touches: {m.tl_touches}"
        for m in matches
    ]
    sel = st.selectbox("Select pair to inspect", range(len(labels)), format_func=lambda i: labels[i])
    chosen = matches[sel]
    df_sel = cache.get((chosen.symbol, chosen.exchange, chosen.timeframe))
    if df_sel is not None and not df_sel.empty:
        st.plotly_chart(plot_match_chart(df_sel, chosen), use_container_width=True)


if __name__ == "__main__":
    main()
