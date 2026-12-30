# Binance & Bybit Spot USDT — 4H Rally & Descending Wedge Screener (v6)

Scans deduplicated Spot USDT pairs across **Binance** and **Bybit** (prioritizing Binance for shared pairs) on **4H (H4) only** (`1D` and `1W` discarded), using **Daily (1D)** candles to detect the initial vertical rally.

## Rules
- **Timeframe:** `4h` only.
- **Initial Rally (Daily Candles):** 5 to 15 daily candles, ≥ 70% body ratio, ≤ 30% wick ratio.
- **2-Wave Bottoming & Wedge:** ≥ 70% 1st retracement, 2nd rally without closing above 1st peak high, ≥ 90% 2nd retracement, ≥ 50 4H candles inside the wedge, ≤ 2 consecutive closes below horizontal baseline, declining resistance line with ≥ 3 touches spaced by ≥ 10 candles.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
