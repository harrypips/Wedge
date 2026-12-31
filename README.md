# Binance & Bybit Spot USDT — BOS, Rally & Trendline Screener (v14)

Scans deduplicated Spot USDT pairs on **Binance** and **Bybit** (prioritizing Binance for shared pairs) across **1H (`1h`), 2H (`2h`), 4H (`4h`), and 1D (`1d`)**.

## Rules
1. **Break of Structure (BOS — Close Only):** Candle must **close above** the **highest close** of the prior **200 candles**.
2. **Max Extension Above Previous High (Close-to-Close):** After breaking the previous high, the rally's closes must **not exceed +15%** above that previous high close.
3. **Initial Rally:**
   - **Min gain:** `20%`
   - **Min candles:** `40`
   - **Max candles:** `100`
   - **Consecutive green candles:** At least **3** consecutive green candles (`close > open`) within the initial rally.
4. **Declining Trendline from Rally High:** Starts at the rally high, **≥ 3 touches**, **≥ 20 candles** between touches.
5. **Post-BOS History & Proximity:** **≥ 300 candles** formed since BOS, with current price within **±10%** of the initial rally range.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
