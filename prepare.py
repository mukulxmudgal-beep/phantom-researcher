"""
prepare.py — One-time data download.
Downloads 2 years of 1m OHLCV data for BTC, ETH, SOL from Binance public API.
Saves to data/ as CSV files.
"""
import os, time, requests, csv
from datetime import datetime, timezone

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
SYMBOLS  = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
INTERVAL = "1m"
BASE_URL = "https://api.binance.com/api/v3/klines"
LIMIT    = 1000  # max per request

def fetch_klines(symbol: str, start_ms: int, end_ms: int) -> list:
    rows = []
    current = start_ms
    while current < end_ms:
        params = {"symbol": symbol, "interval": INTERVAL,
                  "startTime": current, "endTime": end_ms, "limit": LIMIT}
        r = requests.get(BASE_URL, params=params, timeout=10)
        if r.status_code == 429:
            print("Rate limited, sleeping 30s...")
            time.sleep(30)
            continue
        data = r.json()
        if not data or isinstance(data, dict):
            break
        rows.extend(data)
        current = int(data[-1][0]) + 60_000
        print(f"  {symbol}: fetched up to {datetime.fromtimestamp(current/1000, tz=timezone.utc).date()}", end="\r")
        time.sleep(0.3)
    return rows

def save_csv(symbol: str, rows: list):
    path = os.path.join(DATA_DIR, f"{symbol}_1m.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "open", "high", "low", "close", "volume"])
        for r in rows:
            w.writerow([r[0], r[1], r[2], r[3], r[4], r[5]])
    print(f"\n  Saved {len(rows)} rows → {path}")

def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    # 2 years back from today
    end_ms   = int(time.time() * 1000)
    start_ms = end_ms - (2 * 365 * 24 * 60 * 60 * 1000)
    print(f"Downloading 2y of 1m data for {SYMBOLS}...")
    for sym in SYMBOLS:
        path = os.path.join(DATA_DIR, f"{sym}_1m.csv")
        if os.path.exists(path):
            print(f"  {sym}: already exists, skipping")
            continue
        print(f"\nFetching {sym}...")
        rows = fetch_klines(sym, start_ms, end_ms)
        save_csv(sym, rows)
    print("\nDone. Data ready.")

if __name__ == "__main__":
    main()
