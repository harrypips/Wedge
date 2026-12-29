# Binance & Bybit Spot USDT — 4H / Daily / Weekly Screener

A Streamlit screener that fetches deduplicated Spot USDT pairs from **Binance** and **Bybit** (prioritizing Binance for shared pairs) and scans the previous **500 candles** on **4h (H4)**, **1d (Daily)**, and **1w (Weekly)**.

## Features
- **Multi-Timeframe Scanning:** `4h`, `1d`, and `1w` using public Binance (`/api/v3/klines`) and Bybit v5 (`/v5/market/kline`) spot endpoints.
- **Modes:**
  - **Impulse + Wedge:** Detects strong bullish impulse candles, enforces baseline close defense (`close >= baseline`), optionally allows wick sweeps below the baseline, counts upper-side rejections (`>= 2` by default), and flags under-process wedges.
  - **Inside Range:** Detects active inside-range consolidations after a strong bullish candle.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
