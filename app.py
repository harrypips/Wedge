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

TIMEFRAMES = ["8h", "1d", "1w"]

BINANCE_INTERVAL_MS = {
    "8h": 8 * 60 * 60 * 1000,
    "1d": 24 * 60 * 60 * 1000,
    "1w": 7 * 24 * 60 * 60 * 1000,
}

BYBIT_INTERVAL_MAP = {
    "8h": "480",   # Bybit uses 480m; falls back to resampling 4h if unsupported
    "1d": "D",
    "1w": "W",
}

FALLBACK_USDT_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT",
]


@dataclass
class RallyConsolidationMatch:
    symbol: str
    exchange: str
    timeframe: str
    rally_start_idx: int
    rally_end_idx: int
    rally_start_time: pd.Timestamp
    rally_end_time: pd.Timestamp
    rally_candles: int
    rally_low: float
    rally_high: float
    rally_gain_pct: float
    rally_body_pct: float
    last_candle_wick_pct: float
    post_rally_candles: int
    price_pos_pct: float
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


def fetch_binance_klines(symbol: str, interval: str, limit: int = 300) -> pd.DataFrame:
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


def _resample_4h_to_8h(df_4h: pd.DataFrame) -> pd.DataFrame:
    if df_4h.empty:
        return df_4h
    df_tmp = df_4h.set_index("open_time")
    agg = df_tmp.resample("8h", label="left", closed="left").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }).dropna().reset_index()
    return agg


def fetch_bybit_klines(symbol: str, interval: str, limit: int = 300) -> pd.DataFrame:
    end_dt = datetime.now(timezone.utc)
    if interval == "8h":
        # Fetch 4h (240m) and resample to 8h for reliable Bybit spot support
        start_ms = int((end_dt - timedelta(days=260)).timestamp() * 1000)
        end_ms = int(end_dt.timestamp() * 1000)
        params = {
            "category": "spot",
            "symbol": symbol,
            "interval": "240",
            "start": start_ms,
            "end": end_ms,
            "limit": min(1000, max(limit * 2, 400)),
        }
        data = _request_json(BYBIT_ENDPOINTS, "/v5/market/kline", params=params)
        batch = data.get("result", {}).get("list", [])
        if not batch:
            return pd.DataFrame()
        df_4h = pd.DataFrame(
            batch,
            columns=["open_time", "open", "high", "low", "close", "volume", "turnover"],
        )
        df_4h["open_time"] = pd.to_datetime(df_4h["open_time"].astype("int64"), unit="ms", utc=True)
        for col in ("open", "high", "low", "close", "volume"):
            df_4h[col] = df_4h[col].astype(float)
        df_4h = df_4h.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
        df_8h = _resample_4h_to_8h(df_4h)
        return df_8h.iloc[-limit:].reset_index(drop=True)

    bybit_interval = BYBIT_INTERVAL_MAP[interval]
    duration_days = {"1d": 600, "1w": 3650}[interval]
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


def fetch_klines(symbol: str, exchange: str, interval: str, limit: int = 300) -> pd.DataFrame:
    if exchange == "Bybit":
        return fetch_bybit_klines(symbol, interval, limit=limit)
    return fetch_binance_klines(symbol, interval, limit=limit)


def detect_consecutive_green_rally(
    df: pd.DataFrame,
    symbol: str,
    exchange: str,
    timeframe: str,
    min_green_candles: int = 3,
    min_body_pct: float = 70.0,
    min_gain_pct: float = 15.0,
    max_last_candle_wick_pct: float = 60.0,
    min_post_rally_candles: int = 10,
    bottom_lookback: int = 10,
    min_price_zone_pct: float = 2.0,
    max_price_zone_pct: float = 40.0,
) -> Optional[RallyConsolidationMatch]:
    """
    Screens a pair on `timeframe` (8h, 1d, or 1w):
      1. At least `min_green_candles` (3) consecutive green candles (close > open).
      2. From low of 1st candle to high of last candle, at least `min_body_pct` (70%)
         must be covered by the body of these candles.
      3. Gain of these consecutive candles (from 1st low to last high) must be > `min_gain_pct` (15%).
      4. If the last (highest-high) candle has wicks > `max_last_candle_wick_pct` (60%) of its
         own high-low range, discard that rally/pair.
      5. After the initial rally stops, NO subsequent candle may close above `rally_high`
         or below `rally_low` (strict containment). If any candle does, discard it.
      6. Shortlist only if at least `min_post_rally_candles` (10) candles have formed after the rally.
    """
    n = len(df)
    if n < min_green_candles + min_post_rally_candles:
        return None

    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    times = df["open_time"]

    is_green = closes > opens

    # Search backwards from the most recent valid rally end
    max_end = n - 1 - min_post_rally_candles
    if max_end < min_green_candles - 1:
        return None

    # Find maximal contiguous runs of green candles
    runs: List[Tuple[int, int]] = []
    i = 0
    while i <= max_end:
        if is_green[i]:
            start = i
            while i + 1 < n and is_green[i + 1]:
                i += 1
            end = i
            if (end - start + 1) >= min_green_candles:
                runs.append((start, end))
        i += 1

    # Check most recent runs first
    for run_start, run_end in reversed(runs):
        # Ensure we have at least `min_post_rally_candles` after the rally stops
        post_count = (n - 1) - run_end
        if post_count < min_post_rally_candles:
            continue

        rally_len = run_end - run_start + 1
        first_low = float(lows[run_start])
        last_high = float(highs[run_end])
        if first_low <= 0 or last_high <= first_low:
            continue

        rally_range = last_high - first_low

        # Rule 1: From low of 1st candle to high of last candle, >= 70% should be body
        total_body = float(np.sum(closes[run_start : run_end + 1] - opens[run_start : run_end + 1]))
        body_pct = (total_body / max(rally_range, 1e-12)) * 100.0
        if body_pct < min_body_pct:
            continue

        # Rule 2: Gain of these consecutive candles > 15%
        gain_pct = ((last_high - first_low) / first_low) * 100.0
        if gain_pct <= min_gain_pct:
            continue

        # Rule 4a: If the last candle (highest high) has wicks > 60% of its range, discard
        peak_idx = run_start + int(np.argmax(highs[run_start : run_end + 1]))
        last_c_range = float(highs[peak_idx] - lows[peak_idx])
        if last_c_range <= 0:
            continue
        last_c_body = abs(float(closes[peak_idx] - opens[peak_idx]))
        last_c_wick_pct = ((last_c_range - last_c_body) / last_c_range) * 100.0
        if last_c_wick_pct > max_last_candle_wick_pct:
            continue

        # New Rule 1: Rally must start from the bottom (local low over prior `bottom_lookback` candles)
        if run_start > 0:
            lb_start = max(0, run_start - bottom_lookback)
            if first_low > float(np.min(lows[lb_start : run_start + 1])):
                continue

        # New Rule 2: Rally must NOT be so small that it sits within a previous huge bearish candle
        if run_start > 0:
            prev_lookback = max(0, run_start - 3)
            bearish_prev_highs = [
                float(highs[k])
                for k in range(prev_lookback, run_start)
                if closes[k] < opens[k]
            ]
            if bearish_prev_highs and last_high <= max(bearish_prev_highs):
                continue

        # Rule 4b: After initial rally stops, NO candle may close above rally_high or below rally_low
        post_closes = closes[run_end + 1 :]
        if np.any(post_closes > last_high) or np.any(post_closes < first_low):
            continue

        # New Rule 3: Current price near base of initial rally (e.g. 2% to 40% of rally range -> 10.2 to 14 on 10->20)
        last_close_val = float(closes[-1])
        price_pos_pct = ((last_close_val - first_low) / rally_range) * 100.0
        if price_pos_pct < min_price_zone_pct or price_pos_pct > max_price_zone_pct:
            continue

        return RallyConsolidationMatch(
            symbol=symbol,
            exchange=exchange,
            timeframe=timeframe,
            rally_start_idx=run_start,
            rally_end_idx=run_end,
            rally_start_time=times.iloc[run_start],
            rally_end_time=times.iloc[run_end],
            rally_candles=int(rally_len),
            rally_low=first_low,
            rally_high=last_high,
            rally_gain_pct=round(float(gain_pct), 2),
            rally_body_pct=round(float(body_pct), 1),
            last_candle_wick_pct=round(float(last_c_wick_pct), 1),
            post_rally_candles=int(post_count),
            price_pos_pct=round(float(price_pos_pct), 1),
            last_time=times.iloc[-1],
            last_close=last_close_val,
        )

    return None


def plot_match_chart(df: pd.DataFrame, match: RallyConsolidationMatch) -> go.Figure:
    start_idx = max(0, match.rally_start_idx - 10)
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

    # Initial rally low & high containment lines
    fig.add_shape(
        type="line",
        x0=match.rally_start_time,
        x1=match.last_time,
        y0=match.rally_low,
        y1=match.rally_low,
        line=dict(color="#111827", width=2.0),
    )
    fig.add_shape(
        type="line",
        x0=match.rally_end_time,
        x1=match.last_time,
        y0=match.rally_high,
        y1=match.rally_high,
        line=dict(color="#2563eb", width=2.0),
    )

    # Highlight target base buy zone (2% to 40% of initial rally)
    zone_low = match.rally_low + 0.02 * (match.rally_high - match.rally_low)
    zone_high = match.rally_low + 0.40 * (match.rally_high - match.rally_low)
    fig.add_hrect(
        y0=zone_low,
        y1=zone_high,
        fillcolor="rgba(59, 130, 246, 0.08)",
        layer="below",
        line_width=0,
    )

    # Highlight rally box
    fig.add_vrect(
        x0=match.rally_start_time,
        x1=match.rally_end_time,
        fillcolor="rgba(34, 197, 94, 0.14)",
        layer="below",
        line_width=0,
    )

    fig.update_layout(
        title=(
            f"{match.symbol} ({match.exchange}) — {match.timeframe.upper()} | "
            f"{match.rally_candles} Green Candles | Gain: +{match.rally_gain_pct}% | "
            f"Body: {match.rally_body_pct}% | Post-Rally: {match.post_rally_candles}c"
        ),
        xaxis_rangeslider_visible=False,
        height=540,
        template="plotly_white",
    )
    return fig


def main() -> None:
    st.set_page_config(
        page_title="Binance & Bybit — Consecutive Green Rally Screener (H8 / D1 / W1)",
        layout="wide",
    )
    st.title("Binance & Bybit Spot USDT — Consecutive Green Rally Screener")
    st.caption(
        "Scans deduplicated Spot USDT pairs on **Binance** and **Bybit** across **8H, 1D, and 1W**. "
        "Filters for **3+ consecutive green candles** with **>15% gain**, **≥70% body**, "
        "**last-candle wick ≤60%**, and **≥10 subsequent candles** closing strictly inside the rally's low–high range."
    )

    with st.sidebar:
        st.header("Scan Settings")
        timeframes = st.multiselect("Timeframes", TIMEFRAMES, default=TIMEFRAMES)
        candle_limit = st.slider("Lookback Candles", min_value=60, max_value=500, value=250, step=25)
        max_symbols = st.slider("Max Pairs to Scan (0 = All)", min_value=0, max_value=1000, value=200, step=25)
        workers = st.slider("Concurrent Workers", min_value=2, max_value=16, value=8)

        st.divider()
        st.header("Rally Rules")
        min_green_candles = st.number_input("Min Consecutive Green Candles", value=3, min_value=2, max_value=20, step=1)
        min_body_pct = st.slider("Min Body Share of Rally (%)", min_value=40, max_value=100, value=70, step=5)
        min_gain_pct = st.number_input("Min Rally Gain % (> value)", value=15.0, min_value=1.0, max_value=500.0, step=1.0)
        max_last_wick_pct = st.slider("Max Last Candle Wick % (Discard > %)", min_value=10, max_value=90, value=60, step=5)
        min_post_candles = st.number_input("Min Candles After Rally (Contained)", value=10, min_value=1, max_value=100, step=1)
        bottom_lookback = st.number_input("Bottom Lookback Candles", value=10, min_value=3, max_value=50, step=1)
        min_price_zone_pct = st.slider("Min Current Price Zone (% of Rally)", min_value=0, max_value=30, value=2, step=1)
        max_price_zone_pct = st.slider("Max Current Price Zone (% of Rally)", min_value=10, max_value=80, value=40, step=5)

        run_scan = st.button("Run Screener", type="primary", use_container_width=True)

    if not timeframes:
        st.warning("Please select at least one timeframe (8h, 1d, or 1w).")
        return

    if "rally_matches" not in st.session_state:
        st.session_state["rally_matches"] = []
        st.session_state["rally_cache"] = {}

    if run_scan:
        with st.spinner("Loading deduplicated Spot USDT pairs from Binance & Bybit..."):
            pairs = get_deduplicated_pairs()
            if max_symbols > 0:
                pairs = pairs[:max_symbols]

        tasks = [(sym, exch, tf) for sym, exch in pairs for tf in timeframes]
        total = len(tasks)
        progress = st.progress(0.0, text=f"Scanning 0/{total} tasks...")

        matches: List[RallyConsolidationMatch] = []
        cache: Dict[Tuple[str, str, str], pd.DataFrame] = {}
        done = 0

        def _worker(sym: str, exch: str, tf: str):
            df = fetch_klines(sym, exch, tf, limit=candle_limit)
            if df.empty:
                return sym, exch, tf, df, None
            res = detect_consecutive_green_rally(
                df=df,
                symbol=sym,
                exchange=exch,
                timeframe=tf,
                min_green_candles=int(min_green_candles),
                min_body_pct=float(min_body_pct),
                min_gain_pct=float(min_gain_pct),
                max_last_candle_wick_pct=float(max_last_wick_pct),
                min_post_rally_candles=int(min_post_candles),
                bottom_lookback=int(bottom_lookback),
                min_price_zone_pct=float(min_price_zone_pct),
                max_price_zone_pct=float(max_price_zone_pct),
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

        matches.sort(key=lambda m: (m.timeframe, -m.rally_gain_pct, m.symbol))
        st.session_state["rally_matches"] = matches
        st.session_state["rally_cache"] = cache

    matches = st.session_state["rally_matches"]
    cache = st.session_state["rally_cache"]

    if not matches:
        st.info("No matching pairs found yet. Click **Run Screener** to scan.")
        return

    rows = [
        {
            "Sr.no.": idx + 1,
            "Pair": f"{m.symbol} ({m.timeframe.upper()} | {m.exchange})",
            "Rally Start": m.rally_start_time.strftime("%Y-%m-%d %H:%M"),
            "Rally End": m.rally_end_time.strftime("%Y-%m-%d %H:%M"),
            "Green Candles": m.rally_candles,
            "Gain %": m.rally_gain_pct,
            "Body %": m.rally_body_pct,
            "Last Wick %": m.last_candle_wick_pct,
            "Post-Rally Candles": m.post_rally_candles,
            "Price Zone %": m.price_pos_pct,
            "Rally Low": m.rally_low,
            "Rally High": m.rally_high,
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
        file_name="binance_bybit_green_rally_h8_d1_w1.csv",
        mime="text/csv",
    )

    st.subheader("Pattern Chart Inspector")
    labels = [
        f"{m.symbol} | {m.timeframe.upper()} | {m.exchange} | +{m.rally_gain_pct}% ({m.rally_candles}c) | Post: {m.post_rally_candles}c"
        for m in matches
    ]
    sel = st.selectbox("Select pair to inspect", range(len(labels)), format_func=lambda i: labels[i])
    chosen = matches[sel]
    df_sel = cache.get((chosen.symbol, chosen.exchange, chosen.timeframe))
    if df_sel is not None and not df_sel.empty:
        st.plotly_chart(plot_match_chart(df_sel, chosen), use_container_width=True)


if __name__ == "__main__":
    main()
