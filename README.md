# Binance & Bybit Spot USDT — BOS & Rally Range Screener (v11)

Scans deduplicated Spot USDT pairs on **Binance** and **Bybit** (prioritizing Binance for shared pairs) across **1H (`1h`), 2H (`2h`), 4H (`4h`), and 1D (`1d`)**.

## Rules
1. **No Consecutive Green-Candle Filter:** Initial rally can form in any candle sequence.
2. **Break of Structure (BOS):** A candle must **close above** the highest high of the previous **200 candles** (configurable).
3. **Post-BOS History:** At least **300 candles** must have formed after the BOS/rally (configurable).
4. **Rally Range Proximity:** Current close must be within **10%** of the initial rally's `[rally_low, rally_high]` range (configurable).

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
