# Binance & Bybit Spot USDT — 4H Rally & Descending Wedge Screener (v7)

Scans deduplicated Spot USDT pairs across **Binance** and **Bybit** (prioritizing Binance for shared pairs) on **4H (H4) only**.

## Rules
- **Timeframe:** `4h` only (no separate `1d` fetch required).
- **Initial Rally (H4 Candles):** Minimum 10 H4 candles (up to 40 by default), ≥ 25% low-to-high gain, and ≥ 60% body ratio (`(close_peak - open_start) / (high_peak - low_start)`).
- **2-Wave Bottoming & Wedge:** ≥ 70% 1st retracement, 2nd rally without closing above 1st peak high, ≥ 90% 2nd retracement, ≥ 50 4H candles inside the wedge, ≤ 2 consecutive closes below horizontal baseline, declining resistance line with ≥ 3 touches spaced by ≥ 10 candles.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
