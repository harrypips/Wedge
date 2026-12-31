"""Scan every 4 hours and send the shortlisted pairs to Telegram. Keep next to app.py."""
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

from app import Settings, detect, fetch_klines, get_deduplicated_pairs

TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
USERNAME = "harypips151"
EVERY_HOURS = 4


def telegram(method: str, **data):
    try:
        reply = requests.post(f"https://api.telegram.org/bot{TOKEN}/{method}", data=data, timeout=30).json()
    except requests.RequestException as exc:
        # Do not print the URL: it contains the token
        raise RuntimeError(f"Telegram connection failed ({type(exc).__name__})") from None
    if not reply.get("ok"):
        raise RuntimeError(f"Telegram error: {reply.get('description')}")
    return reply["result"]


def find_chat_id() -> str:
    if os.environ.get("TELEGRAM_CHAT_ID"):
        return os.environ["TELEGRAM_CHAT_ID"]
    for update in reversed(telegram("getUpdates")):
        chat = update.get("message", {}).get("chat", {})
        if chat.get("username", "").lower() == USERNAME.lower():
            return str(chat["id"])
    raise SystemExit(f"Open your bot in Telegram as @{USERNAME}, press Start, then run again.")


def check(symbol: str, exchange: str, settings: Settings):
    df = fetch_klines(symbol, exchange, 2000)
    if df.empty:
        return None
    price = float(df["close"].iloc[-1])
    if df["open_time"].iloc[-1] + pd.Timedelta(hours=1) > pd.Timestamp.now(tz="UTC"):
        df = df.iloc[:-1]
    return detect(df, symbol, exchange, settings, price)


def scan() -> str:
    pairs = get_deduplicated_pairs()
    settings, matches, errors = Settings(), [], 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(check, s, e, settings) for s, e in pairs]
        for future in as_completed(futures):
            try:
                match = future.result()
                if match:
                    matches.append(match)
            except Exception:
                errors += 1
    matches.sort(key=lambda m: m.base_pos_pct)
    lines = [f"H1 screener {pd.Timestamp.now(tz='UTC'):%d %b %H:%M} UTC",
             f"Scanned {len(pairs)} | Matches {len(matches)} | Failed {errors}"]
    lines += [f"{i}. {m.symbol} ({m.exchange}) price {m.last_close:.6g}, "
              f"base {m.rally_low:.6g}, high {m.rally_high:.6g}" for i, m in enumerate(matches, 1)]
    return "\n".join(lines)


def main() -> None:
    chat_id = find_chat_id()
    once = os.environ.get("RUN_ONCE") == "1"  # used by GitHub Actions
    if not once:
        telegram("sendMessage", chat_id=chat_id, text="Screener started.")
    while True:
        try:
            text = scan()
            while text:  # Telegram allows 4096 characters per message
                cut = len(text) if len(text) <= 4000 else text.rfind("\n", 0, 4000)
                telegram("sendMessage", chat_id=chat_id, text=text[:cut])
                text = text[cut:].lstrip("\n")
        except Exception as exc:
            print("Scan failed:", exc)
            if once:
                raise SystemExit(1)
        if once:
            return
        # Sleep to 1 minute after the next 4-hour candle close (UTC)
        step = EVERY_HOURS * 3600
        time.sleep(step - time.time() % step + 60)


if __name__ == "__main__":
    main()
