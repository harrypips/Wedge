# Binance & Bybit Spot USDT — Vertical Rally & Descending Wedge Screener

A Streamlit web application that scans **deduplicated Spot USDT pairs** across **Binance** and **Bybit** (prioritizing Binance for shared pairs) on **4H**, **Daily (1D)**, and **Weekly (1W)** timeframes over the previous **500 candles**.

## Pattern Rules Implemented
1. **Vertical Bullish Rally from Bottom:** Strong upward rally (`>= 25%` move within `<= 8` candles by default) anchored at the genuine bottom of the impulse leg.
2. **No Rally Continuation:** Rejects any setup where price closes above the rally peak during the retracement.
3. **Flat Horizontal Baseline:** Anchored straight across from the low of the initial rally candle.
4. **Baseline Defense:** Allows brief wicks or at most **2 consecutive candle closes** below the baseline (configurable).
5. **Retracement Depth:** Price must pull back at least **65%** of the rally range toward the baseline.
6. **Declining Resistance Trendline:** Anchored strictly at the **top of the rally**, sloping downward and respected by price with at least **3 touches** (peak + 2 subsequent highs).

## Local Setup & Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
