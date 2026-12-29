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

TIMEFRAMES = ["4h", "1d", "1w"]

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

TIMEFRAME_DURATION = {
    "4h": pd.Timedelta(hours=4),
    "1d": pd.Timedelta(days=1),
    "1w": pd.Timedelta(days=7),
}

FALLBACK_USDT_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT",
]


@dataclass
class ScanMatch:
    symbol: str
    exchange: str
    timeframe: str
    mode: str
    impulse_idx: int
    impulse_time: pd.Timestamp
    impulse_open: float
    impulse_high: float
    impulse_low: float
    impulse_close: float
    baseline: float
    move_pct: float
    body_pct: float
    metric_count: int
    upper_rejections: int
    wick_sweeps: int
    last_time: pd.Timestamp
    last_close: float
    high_slope: float
    low_slope: float
    is_under_process: bool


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
    """
    Returns deduplicated (symbol, exchange) list.
    Pairs listed on BOTH Binance and Bybit are read from Binance only.
    """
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


def _normalized_slope(values: np.ndarray) -> float:
    n = len(values)
    if n < 3:
        return 0.0
    x = np.arange(n, dtype=float)
    slope, _ = np.polyfit(x, values, 1)
    mean_val = float(np.mean(values))
    return float(slope / mean_val) if mean_val > 0 else 0.0


def _swing_slope(series: pd.Series, order: int = 2, kind: str = "high") -> float:
    vals = series.astype(float).to_numpy()
    n = len(vals)
    if n < (2 * order + 2):
        return _normalized_slope(vals)
    idx_pts: List[int] = []
    for i in range(order, n - order):
        win = vals[i - order : i + order + 1]
        if kind == "high" and vals[i] == np.max(win):
            idx_pts.append(i)
        elif kind == "low" and vals[i] == np.min(win):
            idx_pts.append(i)
    if len(idx_pts) < 2:
        return _normalized_slope(vals)
    x = np.asarray(idx_pts, dtype=float)
    y = vals[idx_pts]
    slope, _ = np.polyfit(x, y, 1)
    mean_y = float(np.mean(y))
    return float(slope / mean_y) if mean_y > 0 else 0.0


def _count_upper_rejections(
    highs: np.ndarray,
    opens: np.ndarray,
    closes: np.ndarray,
    order: int = 1,
    min_upper_wick_ratio: float = 0.25,
) -> Tuple[int, np.ndarray, np.ndarray]:
    n = len(highs)
    if n == 0:
        return 0, np.array([], dtype=float), np.array([], dtype=float)
    pivots: List[int] = []
    if n >= (2 * order + 1):
        for j in range(order, n - order):
            win = highs[j - order : j + order + 1]
            if highs[j] == np.max(win):
                body_top = max(opens[j], closes[j])
                upper_wick = max(0.0, highs[j] - body_top)
                rng = max(1e-12, highs[j] - min(opens[j], closes[j]))
                if (upper_wick / rng) >= min_upper_wick_ratio or closes[j] < opens[j]:
                    pivots.append(j)
    if len(pivots) < 2:
        wicks = [
            j
            for j in range(n)
            if (highs[j] - max(opens[j], closes[j])) >= min_upper_wick_ratio * max(1e-12, highs[j] - opens[j])
        ]
        if len(wicks) > len(pivots):
            pivots = wicks
    if not pivots:
        return 0, np.array([], dtype=float), np.array([], dtype=float)
    idx_arr = np.asarray(pivots, dtype=float)
    return len(pivots), idx_arr, highs[pivots]


def detect_active_inside_range(
    df: pd.DataFrame,
    symbol: str,
    exchange: str,
    timeframe: str,
    min_body_pct: float = 60.0,
    min_move_pct: float = 7.0,
    max_move_pct: float = 40.0,
    min_inside_candles: int = 8,
) -> Optional[ScanMatch]:
    n = len(df)
    if n < min_inside_candles + 2:
        return None

    for i in range(n - min_inside_candles - 1, -1, -1):
        row = df.iloc[i]
        o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
        if c <= o or h <= l or o <= 0:
            continue
        body_pct = ((c - o) / (h - l)) * 100.0
        move_pct = ((c - o) / o) * 100.0
        if body_pct < min_body_pct or not (min_move_pct <= move_pct <= max_move_pct):
            continue

        after = df.iloc[i + 1 :]
        if len(after) < min_inside_candles:
            continue
        closes = after["close"]
        if (closes > h).any() or (closes < l).any():
            continue

        wick_sweeps = int(((after["low"] < l) & (after["close"] >= l)).sum())
        upper_rej, _, _ = _count_upper_rejections(
            after["high"].to_numpy(), after["open"].to_numpy(), after["close"].to_numpy()
        )
        return ScanMatch(
            symbol=symbol,
            exchange=exchange,
            timeframe=timeframe,
            mode="Inside Range",
            impulse_idx=i,
            impulse_time=row["open_time"],
            impulse_open=o,
            impulse_high=h,
            impulse_low=l,
            impulse_close=c,
            baseline=l,
            move_pct=round(move_pct, 2),
            body_pct=round(body_pct, 2),
            metric_count=int(len(after)),
            upper_rejections=upper_rej,
            wick_sweeps=wick_sweeps,
            last_time=df.iloc[-1]["open_time"],
            last_close=float(df.iloc[-1]["close"]),
            high_slope=0.0,
            low_slope=0.0,
            is_under_process=True,
        )
    return None


def detect_impulse_wedge(
    df: pd.DataFrame,
    symbol: str,
    exchange: str,
    timeframe: str,
    min_body_pct: float = 60.0,
    min_move_pct: float = 7.0,
    max_move_pct: Optional[float] = 40.0,
    min_wedge_candles: int = 6,
    min_upper_rejections: int = 2,
    baseline_type: str = "low",
    allow_wick_sweeps: bool = True,
    require_falling_wedge: bool = True,
    require_under_process: bool = True,
) -> Optional[ScanMatch]:
    n = len(df)
    if n < min_wedge_candles + 2:
        return None

    duration = TIMEFRAME_DURATION[timeframe]
    for i in range(n - min_wedge_candles - 1, -1, -1):
        row = df.iloc[i]
        o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
        if c <= o or h <= l or o <= 0:
            continue
        body_pct = ((c - o) / (h - l)) * 100.0
        move_pct = ((c - o) / o) * 100.0
        if body_pct < min_body_pct or move_pct < min_move_pct:
            continue
        if max_move_pct is not None and move_pct > max_move_pct:
            continue

        baseline = l if baseline_type == "low" else o
        impulse_end = row["open_time"] + duration
        wedge_df = df[(df["open_time"] >= impulse_end) & (df.index > i)]
        if len(wedge_df) < min_wedge_candles:
            continue

        is_under_process = bool(wedge_df.index[-1] == (n - 1))
        if require_under_process and not is_under_process:
            continue

        if (wedge_df["close"] < baseline).any():
            continue

        wick_sweeps = int(((wedge_df["low"] < baseline) & (wedge_df["close"] >= baseline)).sum())
        if not allow_wick_sweeps and wick_sweeps > 0:
            continue

        upper_rej, rej_x, rej_y = _count_upper_rejections(
            wedge_df["high"].to_numpy(),
            wedge_df["open"].to_numpy(),
            wedge_df["close"].to_numpy(),
        )
        if upper_rej < min_upper_rejections:
            continue

        if len(rej_x) >= 2:
            mean_y = float(np.mean(rej_y))
            slope_r, _ = np.polyfit(rej_x, rej_y, 1)
            high_slope = float(slope_r / mean_y) if mean_y > 0 else 0.0
        else:
            high_slope = _swing_slope(wedge_df["high"], order=2, kind="high")

        low_slope = _swing_slope(wedge_df["low"], order=2, kind="low")
        is_falling_wedge = (high_slope < 0.0) and (high_slope < low_slope)
        if require_falling_wedge and not is_falling_wedge:
            continue

        return ScanMatch(
            symbol=symbol,
            exchange=exchange,
            timeframe=timeframe,
            mode="Impulse + Wedge",
            impulse_idx=i,
            impulse_time=row["open_time"],
            impulse_open=o,
            impulse_high=h,
            impulse_low=l,
            impulse_close=c,
            baseline=baseline,
            move_pct=round(move_pct, 2),
            body_pct=round(body_pct, 2),
            metric_count=int(len(wedge_df)),
            upper_rejections=upper_rej,
            wick_sweeps=wick_sweeps,
            last_time=df.iloc[-1]["open_time"],
            last_close=float(df.iloc[-1]["close"]),
            high_slope=round(high_slope, 6),
            low_slope=round(low_slope, 6),
            is_under_process=is_under_process,
        )
    return None


def plot_match_chart(df: pd.DataFrame, match: ScanMatch) -> go.Figure:
    start_idx = max(0, match.impulse_idx - 10)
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

    fig.add_hline(
        y=match.baseline,
        line_dash="dash",
        line_color="#10b981",
        annotation_text=f"Baseline: {match.baseline:.6g}",
        annotation_position="bottom right",
    )

    if match.mode == "Inside Range":
        fig.add_shape(
            type="rect",
            x0=match.impulse_time,
            x1=match.last_time,
            y0=match.impulse_low,
            y1=match.impulse_high,
            fillcolor="rgba(16, 185, 129, 0.14)",
            line=dict(color="rgba(16, 185, 129, 0.85)", width=1.5),
        )

    fig.update_layout(
        title=(
            f"{match.symbol} ({match.exchange}) — {match.timeframe.upper()} | "
            f"{match.mode} | Date: {match.impulse_time.strftime('%Y-%m-%d')} | "
            f"Numbers: {match.metric_count}"
        ),
        xaxis_rangeslider_visible=False,
        height=520,
        template="plotly_dark",
    )
    return fig


def main() -> None:
    st.set_page_config(
        page_title="Binance & Bybit Spot USDT — 4H / 1D / 1W Screener",
        layout="wide",
    )
    st.title("Binance & Bybit Spot USDT — 4H / Daily / Weekly Screener")
    st.caption(
        "Scans deduplicated Spot USDT pairs across Binance and Bybit (shared pairs read from Binance only) "
        "on 4H, Daily (1D), and Weekly (1W) over the previous 500 candles."
    )

    with st.sidebar:
        st.header("Scan Settings")
        timeframes = st.multiselect("Timeframes", ["4h", "1d", "1w"], default=["4h", "1d", "1w"])
        mode = st.selectbox("Pattern Mode", ["Impulse + Wedge", "Inside Range"])
        candle_limit = st.slider("Lookback Candles", min_value=100, max_value=500, value=500, step=50)
        max_symbols = st.slider("Max Pairs to Scan (0 = All)", min_value=0, max_value=1000, value=150, step=25)
        workers = st.slider("Concurrent Workers", min_value=2, max_value=16, value=8)

        st.divider()
        st.header("Impulse Rules")
        min_body_pct = st.number_input("Min Body % of (High-Low)", value=60.0, min_value=10.0, max_value=100.0, step=5.0)
        min_move_pct = st.number_input("Min Bullish Move %", value=7.0, min_value=1.0, max_value=200.0, step=1.0)
        use_max_move = st.checkbox("Cap Max Bullish Move %", value=True)
        max_move_pct = st.number_input("Max Bullish Move %", value=40.0, min_value=5.0, max_value=1000.0, step=5.0)

        if mode == "Inside Range":
            min_inside = st.number_input("Min Candles Inside Range", value=8, min_value=1, max_value=100, step=1)
        else:
            min_wedge_candles = st.number_input("Min Wedge Candles", value=6, min_value=3, max_value=100, step=1)
            min_upper_rej = st.number_input("Min Upper Rejections", value=2, min_value=1, max_value=20, step=1)
            baseline_type = st.selectbox("Baseline", ["low", "open"], index=0)
            allow_wick_sweeps = st.checkbox("Allow Wick Sweeps Below Baseline", value=True)
            require_falling_wedge = st.checkbox("Require Falling Wedge Slope", value=True)
            require_under_process = st.checkbox("Under-Process Setups Only", value=True)

        run_scan = st.button("Run Screener", type="primary", use_container_width=True)

    if not timeframes:
        st.warning("Select at least one timeframe (4h, 1d, or 1w).")
        return

    if "scan_matches" not in st.session_state:
        st.session_state["scan_matches"] = []
        st.session_state["klines_cache"] = {}

    if run_scan:
        with st.spinner("Loading deduplicated Spot USDT pairs from Binance & Bybit..."):
            pairs = get_deduplicated_pairs()
            if max_symbols > 0:
                pairs = pairs[:max_symbols]

        tasks = [(sym, exch, tf) for sym, exch in pairs for tf in timeframes]
        total = len(tasks)
        progress = st.progress(0.0, text=f"Scanning 0/{total} tasks...")

        matches: List[ScanMatch] = []
        cache: Dict[Tuple[str, str, str], pd.DataFrame] = {}
        done = 0

        def _worker(sym: str, exch: str, tf: str):
            df = fetch_klines(sym, exch, tf, limit=candle_limit)
            if df.empty:
                return sym, exch, tf, df, None
            cap = float(max_move_pct) if use_max_move else None
            if mode == "Inside Range":
                res = detect_active_inside_range(
                    df=df,
                    symbol=sym,
                    exchange=exch,
                    timeframe=tf,
                    min_body_pct=float(min_body_pct),
                    min_move_pct=float(min_move_pct),
                    max_move_pct=cap if cap is not None else 1000.0,
                    min_inside_candles=int(min_inside),
                )
            else:
                res = detect_impulse_wedge(
                    df=df,
                    symbol=sym,
                    exchange=exch,
                    timeframe=tf,
                    min_body_pct=float(min_body_pct),
                    min_move_pct=float(min_move_pct),
                    max_move_pct=cap,
                    min_wedge_candles=int(min_wedge_candles),
                    min_upper_rejections=int(min_upper_rej),
                    baseline_type=baseline_type,
                    allow_wick_sweeps=bool(allow_wick_sweeps),
                    require_falling_wedge=bool(require_falling_wedge),
                    require_under_process=bool(require_under_process),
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

        matches.sort(key=lambda m: (m.timeframe, -m.metric_count, m.symbol))
        st.session_state["scan_matches"] = matches
        st.session_state["klines_cache"] = cache

    matches = st.session_state["scan_matches"]
    cache = st.session_state["klines_cache"]

    if not matches:
        st.info("No matching setups found yet. Click **Run Screener** to scan.")
        return

    rows = [
        {
            "Sr.no.": idx + 1,
            "Pair": f"{m.symbol} ({m.timeframe.upper()} | {m.exchange})",
            "Numbers": m.metric_count,
            "Date": m.impulse_time.strftime("%Y-%m-%d"),
            "Upper Rejections": m.upper_rejections,
            "Wick Sweeps": m.wick_sweeps,
            "Move %": m.move_pct,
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
        file_name="binance_bybit_4h_1d_1w_screener.csv",
        mime="text/csv",
    )

    st.subheader("Chart Inspector")
    labels = [
        f"{m.symbol} | {m.timeframe.upper()} | {m.exchange} | {m.impulse_time.strftime('%Y-%m-%d')} | Numbers: {m.metric_count}"
        for m in matches
    ]
    sel = st.selectbox("Select pair", range(len(labels)), format_func=lambda i: labels[i])
    chosen = matches[sel]
    df_sel = cache.get((chosen.symbol, chosen.exchange, chosen.timeframe))
    if df_sel is not None and not df_sel.empty:
        st.plotly_chart(plot_match_chart(df_sel, chosen), use_container_width=True)


if __name__ == "__main__":
    main()
