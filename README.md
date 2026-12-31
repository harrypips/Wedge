# Binance & Bybit Spot USDT — Consecutive Green Rally Screener (v10)

Scans deduplicated Spot USDT pairs on **Binance** and **Bybit** (prioritizing Binance for shared pairs) across **8H (`8h`), 1D (`1d`), and 1W (`1w`)**.

## Rules
1. **Consecutive Green Candles:** At least **3** consecutive candles closed green (`close > open`).
2. **Body Share:** From the **low of the 1st candle** to the **high of the last candle**, at least **70%** must be body.
3. **Gain:** Gain from 1st candle low to last candle high must be **> 15%**.
4. **Bottom Start:** Rally must start from a local bottom (lowest low over the prior 10 candles by default).
5. **Not Inside Prior Huge Bearish Candle:** Rally high must break above the high of any bearish candle in the prior 3 bars.
6. **Last Candle Wick Filter:** If the highest-high candle in the rally has wicks > **60%** of its range, discard the pair.
7. **Post-Rally Containment:** No subsequent candle closes above rally high or below rally low, with **≥ 10 candles** formed after the rally.
8. **Current Price Near Base:** Current close must sit between **2% and 40%** of the rally range (e.g., `10.2` to `14.0` for a `10 → 20` rally).

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
