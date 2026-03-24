"""
train.py — The strategy file the AI agent edits each generation.
Contains the backtest engine + current best parameters.
The researcher modifies PARAMS and reruns this file to evaluate performance.

PARAMS is the only section the AI should edit.
"""
import os, csv, math
import pandas as pd
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# PARAMS — edited by the auto-researcher each generation
# ─────────────────────────────────────────────────────────────────────────────
PARAMS = {
    # Signal thresholds
    "min_adx": 22.0,           # minimum ADX to trade (trend strength filter)
    "rsi_oversold": 35.0,      # RSI below this = potential long
    "rsi_overbought": 65.0,    # RSI above this = potential short
    "volume_spike_mult": 2.5,  # volume must be Nx above average to trade

    # Stop loss / take profit
    "sl_atr_mult": 1.8,        # stop loss = entry ± ATR × this
    "tp1_r": 2.0,              # TP1 at 2R, close 35% of position
    "tp2_r": 4.0,              # TP2 at 4R, close 35% of position
    "tp3_r": 8.0,              # TP3 at 8R, close remaining 30%

    # Risk per trade
    "risk_pct": 0.01,          # risk 1% of balance per trade
    "max_concurrent": 3,       # max simultaneous open trades
    "leverage": 5,             # leverage multiplier

    # EMA trend filter
    "ema_fast": 9,
    "ema_slow": 21,
    "ema_trend_required": True,  # only trade in direction of EMA crossover

    # Lookback periods
    "atr_period": 14,
    "rsi_period": 9,
    "volume_avg_period": 20,
    "adx_period": 14,
}

# ─────────────────────────────────────────────────────────────────────────────
# Backtest engine — do not modify
# ─────────────────────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
# Use 2024 for training, 2025+ for validation (walk-forward, no lookahead)
TRAIN_CUTOFF = pd.Timestamp("2025-01-01", tz="UTC")


def load_data(symbol: str) -> pd.DataFrame:
    path = os.path.join(DATA_DIR, f"{symbol}_1m.csv")
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df.set_index("timestamp", inplace=True)
    df = df.astype({"open": float, "high": float, "low": float,
                    "close": float, "volume": float})
    return df


def compute_indicators(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    # ATR
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift()).abs(),
        (df["low"]  - df["close"].shift()).abs(),
    ], axis=1).max(axis=1)
    df["atr"] = tr.ewm(span=p["atr_period"], adjust=False).mean()

    # RSI
    delta = df["close"].diff()
    gain  = delta.clip(lower=0).ewm(span=p["rsi_period"], adjust=False).mean()
    loss  = (-delta.clip(upper=0)).ewm(span=p["rsi_period"], adjust=False).mean()
    df["rsi"] = 100 - (100 / (1 + gain / loss.replace(0, 1e-9)))

    # EMAs
    df["ema_fast"] = df["close"].ewm(span=p["ema_fast"], adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=p["ema_slow"], adjust=False).mean()

    # Volume ratio
    df["vol_avg"] = df["volume"].rolling(p["volume_avg_period"]).mean()
    df["vol_ratio"] = df["volume"] / df["vol_avg"].replace(0, 1e-9)

    # ADX
    up_move   = df["high"].diff()
    down_move = -df["low"].diff()
    plus_dm   = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm  = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    plus_di   = 100 * plus_dm.ewm(span=p["adx_period"], adjust=False).mean() / df["atr"].replace(0, 1e-9)
    minus_di  = 100 * minus_dm.ewm(span=p["adx_period"], adjust=False).mean() / df["atr"].replace(0, 1e-9)
    dx        = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, 1)
    df["adx"] = dx.ewm(span=p["adx_period"], adjust=False).mean()
    df["plus_di"]  = plus_di
    df["minus_di"] = minus_di

    return df.dropna()


def backtest(df: pd.DataFrame, p: dict, initial_balance: float = 10000.0) -> dict:
    balance   = initial_balance
    positions = []  # list of open trades
    trades    = []  # closed trades

    fee_rate = 0.0004  # 0.04% per side (Binance futures taker)

    for i in range(50, len(df)):
        row  = df.iloc[i]
        price = float(row["close"])
        atr   = float(row["atr"])

        # Check existing positions for SL/TP
        still_open = []
        for pos in positions:
            closed = False
            direction = pos["direction"]
            entry  = pos["entry"]
            sl     = pos["sl"]
            qty    = pos["qty"]
            remaining = pos["remaining"]

            # SL hit
            if (direction == "LONG"  and price <= sl) or \
               (direction == "SHORT" and price >= sl):
                pnl = (price - entry) * remaining * (1 if direction == "LONG" else -1) * p["leverage"]
                pnl -= abs(remaining * price * fee_rate)
                balance += pnl
                trades.append({"pnl": pnl, "bars": i - pos["entry_bar"], "result": "SL"})
                closed = True

            if not closed:
                # Check TPs
                new_remaining = remaining
                tp_levels = [
                    (pos["tp1"], 0.35),
                    (pos["tp2"], 0.35),
                    (pos["tp3"], 1.0),
                ]
                for tp_price, close_pct in tp_levels:
                    if pos.get(f"tp_hit_{tp_price}"):
                        continue
                    hit = (direction == "LONG"  and price >= tp_price) or \
                          (direction == "SHORT" and price <= tp_price)
                    if hit:
                        close_qty = qty * close_pct
                        close_qty = min(close_qty, new_remaining)
                        pnl = (tp_price - entry) * close_qty * (1 if direction == "LONG" else -1) * p["leverage"]
                        pnl -= abs(close_qty * tp_price * fee_rate)
                        balance += pnl
                        new_remaining -= close_qty
                        pos[f"tp_hit_{tp_price}"] = True
                        trades.append({"pnl": pnl, "bars": i - pos["entry_bar"], "result": f"TP"})
                        # Move SL to breakeven after TP1
                        if close_pct == 0.35 and not pos.get("breakeven"):
                            pos["sl"] = entry
                            pos["breakeven"] = True

                pos["remaining"] = new_remaining
                if new_remaining > 0:
                    still_open.append(pos)
                else:
                    closed = True

        positions = still_open

        # Entry signal
        if len(positions) >= p["max_concurrent"]:
            continue
        if atr <= 0:
            continue

        adx      = float(row["adx"])
        rsi      = float(row["rsi"])
        vol_r    = float(row["vol_ratio"])
        ema_fast = float(row["ema_fast"])
        ema_slow = float(row["ema_slow"])

        # Trend filter
        if adx < p["min_adx"]:
            continue
        if vol_r < p["volume_spike_mult"]:
            continue

        # Determine direction
        direction = None
        if rsi < p["rsi_oversold"] and (not p["ema_trend_required"] or ema_fast > ema_slow):
            direction = "LONG"
        elif rsi > p["rsi_overbought"] and (not p["ema_trend_required"] or ema_fast < ema_slow):
            direction = "SHORT"

        if direction is None:
            continue

        # Size position
        risk_amt = balance * p["risk_pct"]
        sl_dist  = atr * p["sl_atr_mult"]
        if sl_dist <= 0:
            continue
        qty = (risk_amt / sl_dist)

        sl  = price - sl_dist if direction == "LONG" else price + sl_dist
        tp1 = price + atr * p["tp1_r"] if direction == "LONG" else price - atr * p["tp1_r"]
        tp2 = price + atr * p["tp2_r"] if direction == "LONG" else price - atr * p["tp2_r"]
        tp3 = price + atr * p["tp3_r"] if direction == "LONG" else price - atr * p["tp3_r"]

        fee = qty * price * fee_rate
        balance -= fee

        positions.append({
            "direction": direction, "entry": price, "sl": sl,
            "tp1": tp1, "tp2": tp2, "tp3": tp3,
            "qty": qty, "remaining": qty, "entry_bar": i,
        })

    # Score results
    if not trades:
        return {"sharpe": -99, "win_rate": 0, "total_pnl": 0, "trades": 0, "final_balance": balance}

    pnls    = [t["pnl"] for t in trades]
    wins    = sum(1 for p in pnls if p > 0)
    win_rate = wins / len(pnls)
    total_pnl = sum(pnls)

    # Sharpe ratio (annualised, using per-trade PnL)
    if len(pnls) > 1 and np.std(pnls) > 0:
        sharpe = (np.mean(pnls) / np.std(pnls)) * math.sqrt(len(pnls))
    else:
        sharpe = 0.0

    return {
        "sharpe":        round(sharpe, 4),
        "win_rate":      round(win_rate, 4),
        "total_pnl":     round(total_pnl, 2),
        "trades":        len(trades),
        "final_balance": round(balance, 2),
    }


def run(params: dict = None) -> dict:
    p = params or PARAMS
    results = {}
    for sym in ["BTCUSDT", "ETHUSDT", "SOLUSDT"]:
        try:
            df = load_data(sym)
            df = compute_indicators(df, p)
            # Use only VALIDATION data (2025+) to avoid lookahead bias
            val_df = df[df.index >= TRAIN_CUTOFF].copy()
            if len(val_df) < 1000:
                results[sym] = {"sharpe": -99, "win_rate": 0, "total_pnl": 0, "trades": 0}
                continue
            results[sym] = backtest(val_df, p)
        except Exception as e:
            results[sym] = {"sharpe": -99, "error": str(e)}

    # Combined Sharpe (average across symbols)
    sharpes = [v["sharpe"] for v in results.values() if "sharpe" in v]
    combined_sharpe = round(sum(sharpes) / len(sharpes), 4) if sharpes else -99

    return {"combined_sharpe": combined_sharpe, "symbols": results, "params": p}


if __name__ == "__main__":
    import json
    result = run()
    print(json.dumps(result, indent=2))
