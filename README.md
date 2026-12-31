# Binance & Bybit Spot USDT — Consecutive Green Rally Screener (v9)

Scans deduplicated Spot USDT pairs on **Binance** and **Bybit** (prioritizing Binance for shared pairs) across **8H (`8h`), 1D (`1d`), and 1W (`1w`)**.

## Rules
1. **Consecutive Green Candles:** At least **3** consecutive candles closed green (`close > open`).
2. **Body Share:** From the **low of the 1st candle** to the **high of the last candle**, at least **70%** must be body.
3. **Gain:** Gain from 1st candle low to last candle high must be **> 15%**.
4. **Last Candle Wick Filter:** If the last (highest-high) candle's wicks exceed **60%** of its own high-low range, the pair is discarded.
5. **Post-Rally Containment:** After the initial rally stops, if **any** subsequent candle closes **above** the rally high or **below** the rally low, the pair is discarded.
6. **Minimum Consolidation:** Shortlists only pairs where **≥ 10 candles** have formed after the rally stopped.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
