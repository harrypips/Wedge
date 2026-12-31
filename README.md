# Binance & Bybit Spot USDT — BOS, Rally & Trendline Screener (v12)

Scans deduplicated Spot USDT pairs on **Binance** and **Bybit** (prioritizing Binance for shared pairs) across **1H (`1h`), 2H (`2h`), 4H (`4h`), and 1D (`1d`)**.

## Rules
1. **Break of Structure (BOS):** Candle closes above the highest high of the prior **200 candles**.
2. **Initial Rally:**
   - **Min gain:** `20%`
   - **Min candles:** `40`
   - **Max candles:** `100`
3. **Declining Trendline from Rally High:**
   - Starts at the **high of the initial rally**.
   - **At least 3 touches** total (including the rally high).
   - Each touch is counted only if **at least 20 candles** have passed since the previous touch.
4. **Post-BOS History & Proximity:** **≥ 300 candles** formed since BOS, with current price within **±10%** of the initial rally range.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
