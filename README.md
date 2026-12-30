# Binance & Bybit Spot USDT — 4H Rally & Descending Wedge Screener (v8)

Scans deduplicated Spot USDT pairs across **Binance** and **Bybit** (prioritizing Binance for shared pairs) on **4H (H4) only**.

## Rules
- **Timeframe:** `4h` only.
- **Initial Rally (Low-to-High):** Minimum 10 H4 candles, ≥ 25% low-to-high move, ≥ 60% body ratio, and **≤ 30% wicks** (pairs/rallies with > 30% wicks are discarded).
- **Trendlines:**
  - **1st Trendline:** Anchored at the **high** of the initial rally.
  - **2nd Trendline:** Anchored at the **close** of the last bullish candle in the initial rally.
- **2-Wave Bottoming & Wedge:** ≥ 70% 1st retracement, 2nd rally without closing above 1st peak high, ≥ 90% 2nd retracement, ≥ 50 4H candles inside the wedge, ≤ 2 consecutive closes below horizontal baseline, ≥ 3 touches spaced by ≥ 10 candles.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
