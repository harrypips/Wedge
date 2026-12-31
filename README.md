# H1 Breakout → Retrace-to-Base Screener (Binance & Bybit Spot USDT)

## Rules
1. **Previous high:** an H1 swing high (close) reached by a gain of at least 15% within the 5–40 candles before it.
2. **Breakout:** first H1 close above it, at least 200 candles later.
3. **Extension:** no close more than 15% above the previous high.
4. **Rally:** at least 3 consecutive daily candles, each closing higher (UTC), including the breakout. It finishes on the first day that does not close higher.
5. **Retrace:** after the trendline's 2nd touch, a close above the rally high discards the pair (before it, the high moves up). A close below the rally low also discards it.
6. **Trendline:** falling from the rally high, 3+ touches (the high counts), 15+ candles apart, 1% tolerance.
7. **Current price:** in the bottom 10% of the rally range.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
