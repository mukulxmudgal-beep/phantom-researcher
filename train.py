"""
train.py — Multi-strategy backtest engine.
Supports 4 strategy types via PARAMS["strategy_type"].

Strategy types:
  scalp_1m       — RSI+ADX scalping on 1m bars (original)
  trend_15m      — EMA crossover trend following on 15m bars
  breakout_1h    — Bollinger Band breakout on 1h bars
  mean_revert_15m — RSI+BB mean reversion on 15m bars

PARAMS is the only section the AI should edit.
"""
import os, math
import pandas as pd
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# PARAMS — edited by the auto-researcher each generation
# ─────────────────────────────────────────────────────────────────────────────
PARAMS = {
    # === STRATEGY SELECTOR ===
    "strategy_type": "trend_15m",   # scalp_1m | trend_15m | breakout_1h | mean_revert_15m

    # --- scalp_1m params ---
    "min_adx": 22.0,
    "rsi_oversold": 35.0,
    "rsi_overbought": 65.0,
    "volume_spike_mult": 2.5,

    # --- trend_15m params ---
    "ema_fast": 9,
    "ema_slow": 21,
    "adx_threshold": 20.0,         # ADX must exceed this for trend_15m entry
    "ema_trend_required": True,    # (also used by scalp_1m)

    # --- breakout_1h params ---
    "bb_period": 20,
    "bb_std": 2.0,
    "vol_spike_breakout": 2.0,     # volume must be Nx above avg for breakout_1h

    # --- mean_revert_15m params ---
    "mr_rsi_oversold": 30.0,       # RSI threshold for mean-revert long
    "mr_rsi_overbought": 70.0,     # RSI threshold for mean-revert short
    "mr_bb_std": 2.0,              # BB std for mean-revert band
    "mr_bb_period": 20,

    # --- Exit / risk (shared across strategies) ---
    "sl_atr_mult": 1.8,
    "tp1_r": 2.0,
    "tp2_r": 4.0,
    "tp3_r": 8.0,
    "risk_pct": 0.01,
    "max_concurrent": 3,
    "leverage": 5,

    # --- Lookback / indicator periods ---
    "atr_period": 14,
    "rsi_period": 9,
    "adx_period": 14,
    "volume_avg_period": 20,
}

# ─────────────────────────────────────────────────────────────────────────────
# Data + infrastructure
# ─────────────────────────────────────────────────────────────────────────────
DATA_DIR     = os.path.join(os.path.dirname(__file__), "data")
TRAIN_CUTOFF = pd.Timestamp("2025-01-01", tz="UTC")  # validation window = 2025+


def load_data(symbol: str) -> pd.DataFrame:
    path = os.path.join(DATA_DIR, f"{symbol}_1m.csv")
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df.set_index("timestamp", inplace=True)
    df = df.astype({"open": float, "high": float, "low": float,
                    "close": float, "volume": float})
    return df


def _atr(df: pd.DataFrame, period: int) -> pd.Series:
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift()).abs(),
        (df["low"]  - df["close"].shift()).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


def _rsi(close: pd.Series, period: int) -> pd.Series:
    delta = close.diff()
    gain  = delta.clip(lower=0).ewm(span=period, adjust=False).mean()
    loss  = (-delta.clip(upper=0)).ewm(span=period, adjust=False).mean()
    return 100 - (100 / (1 + gain / loss.replace(0, 1e-9)))


def _adx(df: pd.DataFrame, atr_s: pd.Series, period: int):
    up_move   = df["high"].diff()
    down_move = -df["low"].diff()
    plus_dm   = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm  = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    plus_di   = 100 * plus_dm.ewm(span=period, adjust=False).mean() / atr_s.replace(0, 1e-9)
    minus_di  = 100 * minus_dm.ewm(span=period, adjust=False).mean() / atr_s.replace(0, 1e-9)
    dx        = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, 1)
    adx_s     = dx.ewm(span=period, adjust=False).mean()
    return adx_s, plus_di, minus_di


def _bollinger(close: pd.Series, period: int, std_mult: float):
    mid   = close.rolling(period).mean()
    std   = close.rolling(period).std()
    upper = mid + std_mult * std
    lower = mid - std_mult * std
    return upper, mid, lower


# ─────────────────────────────────────────────────────────────────────────────
# Strategy: scalp_1m  (original RSI+ADX on 1m bars)
# ─────────────────────────────────────────────────────────────────────────────
def prepare_scalp_1m(df1m: pd.DataFrame, p: dict) -> pd.DataFrame:
    df = df1m.copy()
    df["atr"]      = _atr(df, p["atr_period"])
    df["rsi"]      = _rsi(df["close"], p["rsi_period"])
    df["ema_fast"] = df["close"].ewm(span=p["ema_fast"], adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=p["ema_slow"], adjust=False).mean()
    df["vol_avg"]  = df["volume"].rolling(p["volume_avg_period"]).mean()
    df["vol_ratio"]= df["volume"] / df["vol_avg"].replace(0, 1e-9)
    adx_s, pdi, mdi = _adx(df, df["atr"], p["adx_period"])
    df["adx"]      = adx_s
    df["plus_di"]  = pdi
    df["minus_di"] = mdi
    return df.dropna()


def signal_scalp_1m(row, p: dict):
    if row["adx"] < p["min_adx"]:
        return None
    if row["vol_ratio"] < p["volume_spike_mult"]:
        return None
    if row["rsi"] < p["rsi_oversold"]:
        if not p["ema_trend_required"] or row["ema_fast"] > row["ema_slow"]:
            return "LONG"
    elif row["rsi"] > p["rsi_overbought"]:
        if not p["ema_trend_required"] or row["ema_fast"] < row["ema_slow"]:
            return "SHORT"
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Strategy: trend_15m  (EMA crossover on 15m bars)
# ─────────────────────────────────────────────────────────────────────────────
def prepare_trend_15m(df1m: pd.DataFrame, p: dict) -> pd.DataFrame:
    df = df1m.resample("15min").agg({
        "open":   "first",
        "high":   "max",
        "low":    "min",
        "close":  "last",
        "volume": "sum",
    }).dropna()

    df["atr"]      = _atr(df, p["atr_period"])
    df["ema_fast"] = df["close"].ewm(span=p["ema_fast"], adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=p["ema_slow"], adjust=False).mean()
    adx_s, pdi, mdi = _adx(df, df["atr"], p["adx_period"])
    df["adx"]      = adx_s

    # Detect crossover: fast crosses above/below slow on this bar
    prev_fast = df["ema_fast"].shift(1)
    prev_slow = df["ema_slow"].shift(1)
    df["cross_up"]   = (prev_fast <= prev_slow) & (df["ema_fast"] > df["ema_slow"])
    df["cross_down"] = (prev_fast >= prev_slow) & (df["ema_fast"] < df["ema_slow"])

    return df.dropna()


def signal_trend_15m(row, p: dict):
    if row["adx"] < p["adx_threshold"]:
        return None
    if row["cross_up"]:
        return "LONG"
    if row["cross_down"]:
        return "SHORT"
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Strategy: breakout_1h  (Bollinger Band breakout on 1h bars)
# ─────────────────────────────────────────────────────────────────────────────
def prepare_breakout_1h(df1m: pd.DataFrame, p: dict) -> pd.DataFrame:
    df = df1m.resample("1h").agg({
        "open":   "first",
        "high":   "max",
        "low":    "min",
        "close":  "last",
        "volume": "sum",
    }).dropna()

    df["atr"]     = _atr(df, p["atr_period"])
    upper, mid, lower = _bollinger(df["close"], p["bb_period"], p["bb_std"])
    df["bb_upper"] = upper
    df["bb_lower"] = lower
    df["vol_avg"]  = df["volume"].rolling(p["volume_avg_period"]).mean()
    df["vol_ratio"]= df["volume"] / df["vol_avg"].replace(0, 1e-9)
    adx_s, pdi, mdi = _adx(df, df["atr"], p["adx_period"])
    df["adx"]      = adx_s
    df["rsi"]      = _rsi(df["close"], p["rsi_period"])

    # Breakout: price crosses above/below band from previous bar
    df["broke_up"]   = (df["close"].shift(1) <= df["bb_upper"].shift(1)) & (df["close"] > df["bb_upper"])
    df["broke_down"] = (df["close"].shift(1) >= df["bb_lower"].shift(1)) & (df["close"] < df["bb_lower"])

    return df.dropna()


def signal_breakout_1h(row, p: dict):
    if row["vol_ratio"] < p["vol_spike_breakout"]:
        return None
    if row["adx"] < p["adx_threshold"]:
        return None
    if row["broke_up"] and row["rsi"] < p["rsi_overbought"]:
        return "LONG"
    if row["broke_down"] and row["rsi"] > p["rsi_oversold"]:
        return "SHORT"
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Strategy: breakout_15m  (Bollinger Band breakout on 15m bars + ADX + RSI)
# ─────────────────────────────────────────────────────────────────────────────
def prepare_breakout_15m(df1m: pd.DataFrame, p: dict) -> pd.DataFrame:
    df = df1m.resample("15min").agg({
        "open":   "first",
        "high":   "max",
        "low":    "min",
        "close":  "last",
        "volume": "sum",
    }).dropna()

    df["atr"]      = _atr(df, p["atr_period"])
    upper, mid, lower = _bollinger(df["close"], p["bb_period"], p["bb_std"])
    df["bb_upper"] = upper
    df["bb_lower"] = lower
    df["vol_avg"]  = df["volume"].rolling(p["volume_avg_period"]).mean()
    df["vol_ratio"]= df["volume"] / df["vol_avg"].replace(0, 1e-9)
    adx_s, pdi, mdi = _adx(df, df["atr"], p["adx_period"])
    df["adx"]      = adx_s
    df["rsi"]      = _rsi(df["close"], p["rsi_period"])
    df["ema_fast"] = df["close"].ewm(span=p["ema_fast"], adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=p["ema_slow"], adjust=False).mean()

    # Breakout: price crosses above/below band from previous bar
    df["broke_up"]   = (df["close"].shift(1) <= df["bb_upper"].shift(1)) & (df["close"] > df["bb_upper"])
    df["broke_down"] = (df["close"].shift(1) >= df["bb_lower"].shift(1)) & (df["close"] < df["bb_lower"])

    return df.dropna()


def signal_breakout_15m(row, p: dict):
    # Volume confirmation
    if row["vol_ratio"] < p["vol_spike_breakout"]:
        return None
    # ADX: only trade trending markets, not choppy ones
    if row["adx"] < p["adx_threshold"]:
        return None
    # EMA trend alignment: only trade in direction of macro trend
    trend_up   = row["ema_fast"] > row["ema_slow"]
    trend_down = row["ema_fast"] < row["ema_slow"]
    # LONG: broke upper BB, RSI not overbought, trend is up
    if row["broke_up"] and row["rsi"] < p["rsi_overbought"] and trend_up:
        return "LONG"
    # SHORT: broke lower BB, RSI not oversold, trend is down
    if row["broke_down"] and row["rsi"] > p["rsi_oversold"] and trend_down:
        return "SHORT"
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Strategy: mean_revert_15m  (RSI+BB mean reversion on 15m bars)
# ─────────────────────────────────────────────────────────────────────────────
def prepare_mean_revert_15m(df1m: pd.DataFrame, p: dict) -> pd.DataFrame:
    df = df1m.resample("15min").agg({
        "open":   "first",
        "high":   "max",
        "low":    "min",
        "close":  "last",
        "volume": "sum",
    }).dropna()

    df["atr"] = _atr(df, p["atr_period"])
    df["rsi"] = _rsi(df["close"], p["rsi_period"])
    upper, mid, lower = _bollinger(df["close"], p["mr_bb_period"], p["mr_bb_std"])
    df["bb_upper"] = upper
    df["bb_lower"] = lower

    return df.dropna()


def signal_mean_revert_15m(row, p: dict):
    # LONG: oversold RSI + price below lower BB (bounce expected)
    if row["rsi"] < p["mr_rsi_oversold"] and row["close"] < row["bb_lower"]:
        return "LONG"
    # SHORT: overbought RSI + price above upper BB
    if row["rsi"] > p["mr_rsi_overbought"] and row["close"] > row["bb_upper"]:
        return "SHORT"
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Generic backtest engine (reused across all strategies)
# ─────────────────────────────────────────────────────────────────────────────
def backtest(df: pd.DataFrame, signal_fn, p: dict, initial_balance: float = 10000.0) -> dict:
    balance   = initial_balance
    positions = []
    completed = []   # one entry per POSITION (not per partial TP/SL hit)
    fee_rate  = 0.0004  # 0.04% per side

    for i in range(50, len(df)):
        row   = df.iloc[i]
        price = float(row["close"])
        atr   = float(row["atr"])

        # Check existing positions for SL/TP
        still_open = []
        for pos in positions:
            closed    = False
            direction = pos["direction"]
            entry     = pos["entry"]
            sl        = pos["sl"]
            qty       = pos["qty"]
            remaining = pos["remaining"]

            pos_pnl = pos.get("pos_pnl", 0.0)

            # SL hit — close remainder, record full position result
            if (direction == "LONG"  and price <= sl) or \
               (direction == "SHORT" and price >= sl):
                pnl = (price - entry) * remaining * (1 if direction == "LONG" else -1) * p["leverage"]
                pnl -= abs(remaining * price * fee_rate)
                balance  += pnl
                pos_pnl  += pnl
                completed.append({"pnl": pos_pnl, "bars": i - pos["entry_bar"], "result": "SL"})
                closed = True

            if not closed:
                new_remaining = remaining
                tp_levels = [(pos["tp1"], 0.35), (pos["tp2"], 0.35), (pos["tp3"], 1.0)]
                for tp_price, close_pct in tp_levels:
                    if pos.get(f"tp_hit_{tp_price}"):
                        continue
                    hit = (direction == "LONG"  and price >= tp_price) or \
                          (direction == "SHORT" and price <= tp_price)
                    if hit:
                        close_qty = min(qty * close_pct, new_remaining)
                        pnl = (tp_price - entry) * close_qty * (1 if direction == "LONG" else -1) * p["leverage"]
                        pnl -= abs(close_qty * tp_price * fee_rate)
                        balance       += pnl
                        pos_pnl       += pnl
                        new_remaining -= close_qty
                        pos[f"tp_hit_{tp_price}"] = True
                        if close_pct == 0.35 and not pos.get("breakeven"):
                            pos["sl"] = entry
                            pos["breakeven"] = True

                pos["pos_pnl"]   = pos_pnl
                pos["remaining"] = new_remaining
                if new_remaining > 0:
                    still_open.append(pos)
                else:
                    # All 3 TPs hit — position fully closed as winner
                    completed.append({"pnl": pos_pnl, "bars": i - pos["entry_bar"], "result": "TP"})

        positions = still_open

        # Entry signal
        if len(positions) >= p["max_concurrent"]:
            continue
        if atr <= 0:
            continue

        direction = signal_fn(row, p)
        if direction is None:
            continue

        risk_amt = balance * p["risk_pct"]
        sl_dist  = atr * p["sl_atr_mult"]
        if sl_dist <= 0:
            continue
        qty = risk_amt / sl_dist

        sl  = price - sl_dist if direction == "LONG" else price + sl_dist
        tp1 = price + atr * p["tp1_r"] if direction == "LONG" else price - atr * p["tp1_r"]
        tp2 = price + atr * p["tp2_r"] if direction == "LONG" else price - atr * p["tp2_r"]
        tp3 = price + atr * p["tp3_r"] if direction == "LONG" else price - atr * p["tp3_r"]

        balance -= qty * price * fee_rate
        positions.append({
            "direction": direction, "entry": price, "sl": sl,
            "tp1": tp1, "tp2": tp2, "tp3": tp3,
            "qty": qty, "remaining": qty, "entry_bar": i,
            "pos_pnl": 0.0,
        })

    if not completed:
        return {"sharpe": -99, "win_rate": 0, "total_pnl": 0, "trades": 0, "final_balance": balance}

    # Win rate per position: win = net PnL of the entire position > 0
    pnls      = [t["pnl"] for t in completed]
    wins      = sum(1 for x in pnls if x > 0)
    win_rate  = wins / len(pnls)
    total_pnl = sum(pnls)

    if len(pnls) > 1 and np.std(pnls) > 0:
        sharpe = (np.mean(pnls) / np.std(pnls)) * math.sqrt(len(pnls))
    else:
        sharpe = 0.0

    return {
        "sharpe":        round(sharpe, 4),
        "win_rate":      round(win_rate, 4),
        "total_pnl":     round(total_pnl, 2),
        "trades":        len(completed),
        "final_balance": round(balance, 2),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Indicator helpers for new strategies
# ─────────────────────────────────────────────────────────────────────────────

def _supertrend(df: pd.DataFrame, period: int, multiplier: float) -> pd.Series:
    """Returns a Series of direction: +1 = bullish, -1 = bearish."""
    atr = _atr(df, period)
    hl2 = (df["high"] + df["low"]) / 2
    upper_basic = hl2 + multiplier * atr
    lower_basic = hl2 - multiplier * atr

    upper = upper_basic.copy()
    lower = lower_basic.copy()
    direction = pd.Series(1, index=df.index)

    for i in range(1, len(df)):
        # Upper band: only tighten, never widen when price above
        if upper_basic.iloc[i] < upper.iloc[i - 1] or df["close"].iloc[i - 1] > upper.iloc[i - 1]:
            upper.iloc[i] = upper_basic.iloc[i]
        else:
            upper.iloc[i] = upper.iloc[i - 1]
        # Lower band: only raise, never drop when price below
        if lower_basic.iloc[i] > lower.iloc[i - 1] or df["close"].iloc[i - 1] < lower.iloc[i - 1]:
            lower.iloc[i] = lower_basic.iloc[i]
        else:
            lower.iloc[i] = lower.iloc[i - 1]
        # Direction flip
        if direction.iloc[i - 1] == -1 and df["close"].iloc[i] > upper.iloc[i]:
            direction.iloc[i] = 1
        elif direction.iloc[i - 1] == 1 and df["close"].iloc[i] < lower.iloc[i]:
            direction.iloc[i] = -1
        else:
            direction.iloc[i] = direction.iloc[i - 1]

    return direction


def _keltner_channel(df: pd.DataFrame, period: int, atr_mult: float, atr_period: int = 14):
    """Returns (upper, basis, lower) Keltner Channel."""
    basis = df["close"].ewm(span=period, adjust=False).mean()
    atr   = _atr(df, atr_period)
    return basis + atr_mult * atr, basis, basis - atr_mult * atr


def _wavetrend(df: pd.DataFrame, n1: int, n2: int):
    """Returns (wt1, wt2) WaveTrend oscillator."""
    ap  = (df["high"] + df["low"] + df["close"]) / 3
    esa = ap.ewm(span=n1, adjust=False).mean()
    d   = (ap - esa).abs().ewm(span=n1, adjust=False).mean()
    ci  = (ap - esa) / (0.015 * d.replace(0, 1e-9))
    tci = ci.ewm(span=n2, adjust=False).mean()
    wt1 = tci
    wt2 = wt1.rolling(4).mean()
    return wt1, wt2


def _vwap_daily(df: pd.DataFrame) -> pd.Series:
    """Daily-anchored VWAP, resets at midnight UTC."""
    tp  = (df["high"] + df["low"] + df["close"]) / 3
    tpv = tp * df["volume"]
    dates = df.index.date
    cum_tpv = tpv.groupby(dates).cumsum()
    cum_vol = df["volume"].groupby(dates).cumsum()
    return cum_tpv / cum_vol.replace(0, 1e-9)


# ─────────────────────────────────────────────────────────────────────────────
# Strategy: supertrend_15m  (Supertrend direction + RSI pullback entry)
# Documented 67-70% win rate on crypto 15M
# ─────────────────────────────────────────────────────────────────────────────
def prepare_supertrend_15m(df1m: pd.DataFrame, p: dict) -> pd.DataFrame:
    df = df1m.resample("15min").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()
    df["atr"]       = _atr(df, p["atr_period"])
    df["st_dir"]    = _supertrend(df, p["st_period"], p["st_multiplier"])
    df["rsi"]       = _rsi(df["close"], p["rsi_period"])
    df["prev_rsi"]  = df["rsi"].shift(1)
    adx_s, _, _     = _adx(df, df["atr"], p.get("adx_period", 14))
    df["adx"]       = adx_s
    return df.dropna()


def signal_supertrend_15m(row, p: dict):
    adx_ok = row["adx"] >= p.get("adx_min", 18)
    # LONG: supertrend bullish + trend strong + RSI completed pullback (crossed back above low threshold)
    if adx_ok and row["st_dir"] == 1 and row["prev_rsi"] < p["rsi_pullback_low"] and row["rsi"] >= p["rsi_pullback_low"]:
        return "LONG"
    # SHORT: supertrend bearish + trend strong + RSI completed bounce (crossed back below high threshold)
    if adx_ok and row["st_dir"] == -1 and row["prev_rsi"] > p["rsi_pullback_high"] and row["rsi"] <= p["rsi_pullback_high"]:
        return "SHORT"
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Strategy: ema_pullback_15m  (Triple EMA 9/21/50 pullback to mid EMA)
# Documented 70-85% win rate in strong trending markets
# ─────────────────────────────────────────────────────────────────────────────
def prepare_ema_pullback_15m(df1m: pd.DataFrame, p: dict) -> pd.DataFrame:
    df = df1m.resample("15min").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()
    df["atr"]      = _atr(df, p["atr_period"])
    df["ema_fast"] = df["close"].ewm(span=p["ema_fast"], adjust=False).mean()
    df["ema_mid"]  = df["close"].ewm(span=p["ema_mid"],  adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=p["ema_slow"], adjust=False).mean()
    df["rsi"]      = _rsi(df["close"], p["rsi_period"])
    return df.dropna()


def signal_ema_pullback_15m(row, p: dict):
    touch = p.get("touch_pct", 0.003)
    spread_min = p.get("spread_min", 0.005)  # ema_mid must be >0.5% above ema_slow (real trend)
    # LONG: stacked bullish + EMAs properly spread (not choppy) + low touched ema_mid + close above + RSI neutral
    ema_spread_ok_long = (row["ema_mid"] - row["ema_slow"]) / row["ema_slow"] >= spread_min
    if (row["ema_fast"] > row["ema_mid"] > row["ema_slow"] and
            ema_spread_ok_long and
            row["low"] <= row["ema_mid"] * (1 + touch) and
            row["close"] >= row["ema_mid"] * (1 - touch) and
            p["rsi_pullback_low"] <= row["rsi"] <= p["rsi_pullback_high"]):
        return "LONG"
    # SHORT: stacked bearish + spread ok + high touched ema_mid + close below + RSI neutral
    ema_spread_ok_short = (row["ema_slow"] - row["ema_mid"]) / row["ema_slow"] >= spread_min
    if (row["ema_fast"] < row["ema_mid"] < row["ema_slow"] and
            ema_spread_ok_short and
            row["high"] >= row["ema_mid"] * (1 - touch) and
            row["close"] <= row["ema_mid"] * (1 + touch) and
            p["rsi_pullback_low"] <= row["rsi"] <= p["rsi_pullback_high"]):
        return "SHORT"
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Strategy: keltner_squeeze_15m  (BB-KC squeeze breakout)
# Documented 77% win rate, Sharpe 1.031 from optimization study
# ─────────────────────────────────────────────────────────────────────────────
def prepare_keltner_squeeze_15m(df1m: pd.DataFrame, p: dict) -> pd.DataFrame:
    df = df1m.resample("15min").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()
    df["atr"]      = _atr(df, p["atr_period"])
    bb_upper, bb_mid, bb_lower = _bollinger(df["close"], p["bb_period"], p["bb_std"])
    kc_upper, kc_basis, kc_lower = _keltner_channel(df, p["kc_period"], p["kc_atr_mult"], p["atr_period"])
    df["bb_upper"] = bb_upper
    df["bb_lower"] = bb_lower
    df["kc_upper"] = kc_upper
    df["kc_lower"] = kc_lower
    # Squeeze: BB inside KC (compression)
    df["squeeze"]     = (df["bb_upper"] < df["kc_upper"]) & (df["bb_lower"] > df["kc_lower"])
    df["prev_squeeze"]= df["squeeze"].shift(1).fillna(False)
    mp = (df["high"].rolling(p["mom_period"]).max() + df["low"].rolling(p["mom_period"]).min()) / 2
    df["momentum"]    = df["close"] - mp
    return df.dropna()


def signal_keltner_squeeze_15m(row, p: dict):
    # Only trade when squeeze just released (was compressed, now exploding)
    if not row.get("prev_squeeze", False) or row["squeeze"]:
        return None
    if row["momentum"] > 0:
        return "LONG"
    if row["momentum"] < 0:
        return "SHORT"
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Strategy: wavetrend_15m  (WaveTrend oscillator crossover from extremes)
# Documented 70% win rate on BTC, Profit Factor 2.2 on ETH 15M
# ─────────────────────────────────────────────────────────────────────────────
def prepare_wavetrend_15m(df1m: pd.DataFrame, p: dict) -> pd.DataFrame:
    df = df1m.resample("15min").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()
    df["atr"]       = _atr(df, p["atr_period"])
    wt1, wt2        = _wavetrend(df, p["wt_n1"], p["wt_n2"])
    df["wt1"]       = wt1
    df["wt2"]       = wt2
    df["prev_wt1"]  = wt1.shift(1)
    df["prev_wt2"]  = wt2.shift(1)
    return df.dropna()


def signal_wavetrend_15m(row, p: dict):
    bullish_cross = row["prev_wt1"] <= row["prev_wt2"] and row["wt1"] > row["wt2"]
    bearish_cross = row["prev_wt1"] >= row["prev_wt2"] and row["wt1"] < row["wt2"]
    # LONG: cross up FROM oversold zone (prev WT1 was below wt_oversold) — high-probability reversal
    if bullish_cross and row["prev_wt1"] < p["wt_oversold"] and row["wt1"] < p["wt_entry_max"]:
        return "LONG"
    # SHORT: cross down FROM overbought zone — high-probability reversal
    if bearish_cross and row["prev_wt1"] > p["wt_overbought"] and row["wt1"] > -p["wt_entry_max"]:
        return "SHORT"
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Strategy: vwap_revert_5m  (Daily VWAP mean reversion on 5M bars)
# Documented 77% win rate with RSI(2) confirmation
# ─────────────────────────────────────────────────────────────────────────────
def prepare_vwap_revert_5m(df1m: pd.DataFrame, p: dict) -> pd.DataFrame:
    df = df1m.resample("5min").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()
    df["atr"]        = _atr(df, p["atr_period"])
    df["vwap"]       = _vwap_daily(df)
    df["rsi"]        = _rsi(df["close"], p["rsi_period"])
    dev              = (df["close"] - df["vwap"]) ** 2
    vwap_std         = dev.rolling(p["vwap_std_period"]).mean() ** 0.5
    df["vwap_upper"] = df["vwap"] + p["vwap_dev_mult"] * vwap_std
    df["vwap_lower"] = df["vwap"] - p["vwap_dev_mult"] * vwap_std
    return df.dropna()


def signal_vwap_revert_5m(row, p: dict):
    # LONG: price below lower VWAP band + RSI oversold → expect bounce to VWAP
    if row["close"] < row["vwap_lower"] and row["rsi"] < p["rsi_oversold"]:
        return "LONG"
    # SHORT: price above upper VWAP band + RSI overbought → expect revert to VWAP
    if row["close"] > row["vwap_upper"] and row["rsi"] > p["rsi_overbought"]:
        return "SHORT"
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Strategy: scalp_5m  (RSI(3) extremes + volume spike on 5M — ultra-fast)
# Best for volatile meme/alt tokens at high leverage
# ─────────────────────────────────────────────────────────────────────────────
def prepare_scalp_5m(df1m: pd.DataFrame, p: dict) -> pd.DataFrame:
    df = df1m.resample("5min").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()
    df["atr"]      = _atr(df, p["atr_period"])
    df["rsi"]      = _rsi(df["close"], p["rsi_period"])
    df["ema_fast"] = df["close"].ewm(span=p["ema_fast"], adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=p["ema_slow"], adjust=False).mean()
    df["vol_avg"]  = df["volume"].rolling(p["volume_avg_period"]).mean()
    df["vol_ratio"]= df["volume"] / df["vol_avg"].replace(0, 1e-9)
    adx_s, _, _    = _adx(df, df["atr"], p["adx_period"])
    df["adx"]      = adx_s
    return df.dropna()


def signal_scalp_5m(row, p: dict):
    if row["vol_ratio"] < p["volume_spike_mult"]:
        return None
    # LONG: RSI oversold + EMA trend up + ADX ok
    if (row["rsi"] < p["rsi_oversold"] and
            row["ema_fast"] > row["ema_slow"] and
            row["adx"] >= p.get("min_adx", 15)):
        return "LONG"
    # SHORT: RSI overbought + EMA trend down + ADX ok
    if (row["rsi"] > p["rsi_overbought"] and
            row["ema_fast"] < row["ema_slow"] and
            row["adx"] >= p.get("min_adx", 15)):
        return "SHORT"
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Strategy: momentum_5m  (EMA(3/8) crossover + ADX + vol surge on 5M)
# Catches explosive momentum bursts — ideal for meme tokens
# ─────────────────────────────────────────────────────────────────────────────
def prepare_momentum_5m(df1m: pd.DataFrame, p: dict) -> pd.DataFrame:
    df = df1m.resample("5min").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()
    df["atr"]        = _atr(df, p["atr_period"])
    df["ema_fast"]   = df["close"].ewm(span=p["ema_fast"],  adjust=False).mean()
    df["ema_slow"]   = df["close"].ewm(span=p["ema_slow"],  adjust=False).mean()
    df["ema_trend"]  = df["close"].ewm(span=p.get("ema_trend", 50), adjust=False).mean()
    df["vol_avg"]    = df["volume"].rolling(p["volume_avg_period"]).mean()
    df["vol_ratio"]  = df["volume"] / df["vol_avg"].replace(0, 1e-9)
    adx_s, _, _      = _adx(df, df["atr"], p["adx_period"])
    df["adx"]        = adx_s
    prev_fast        = df["ema_fast"].shift(1)
    prev_slow        = df["ema_slow"].shift(1)
    df["cross_up"]   = (prev_fast <= prev_slow) & (df["ema_fast"] > df["ema_slow"])
    df["cross_down"] = (prev_fast >= prev_slow) & (df["ema_fast"] < df["ema_slow"])
    return df.dropna()


def signal_momentum_5m(row, p: dict):
    if row["adx"] < p["adx_threshold"]:
        return None
    if row["vol_ratio"] < p["volume_spike_mult"]:
        return None
    if row["cross_up"]   and row["close"] > row["ema_trend"]:
        return "LONG"
    if row["cross_down"] and row["close"] < row["ema_trend"]:
        return "SHORT"
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Strategy: breakout_5m  (tight BB breakout + vol on 5M)
# Tighter bands than 15m — catches quick explosive moves
# ─────────────────────────────────────────────────────────────────────────────
def prepare_breakout_5m(df1m: pd.DataFrame, p: dict) -> pd.DataFrame:
    df = df1m.resample("5min").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()
    df["atr"]      = _atr(df, p["atr_period"])
    upper, mid, lower = _bollinger(df["close"], p["bb_period"], p["bb_std"])
    df["bb_upper"] = upper
    df["bb_lower"] = lower
    df["vol_avg"]  = df["volume"].rolling(p["volume_avg_period"]).mean()
    df["vol_ratio"]= df["volume"] / df["vol_avg"].replace(0, 1e-9)
    adx_s, _, _    = _adx(df, df["atr"], p["adx_period"])
    df["adx"]      = adx_s
    df["rsi"]      = _rsi(df["close"], p["rsi_period"])
    df["ema_fast"] = df["close"].ewm(span=p["ema_fast"], adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=p["ema_slow"], adjust=False).mean()
    df["broke_up"]   = (df["close"].shift(1) <= df["bb_upper"].shift(1)) & (df["close"] > df["bb_upper"])
    df["broke_down"] = (df["close"].shift(1) >= df["bb_lower"].shift(1)) & (df["close"] < df["bb_lower"])
    return df.dropna()


def signal_breakout_5m(row, p: dict):
    if row["vol_ratio"] < p["vol_spike_breakout"]:
        return None
    if row["adx"] < p["adx_threshold"]:
        return None
    trend_up   = row["ema_fast"] > row["ema_slow"]
    trend_down = row["ema_fast"] < row["ema_slow"]
    if row["broke_up"]   and row["rsi"] < p["rsi_overbought"] and trend_up:
        return "LONG"
    if row["broke_down"] and row["rsi"] > p["rsi_oversold"]   and trend_down:
        return "SHORT"
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Strategy: microtrend_5m  (Supertrend on 5M + RSI pullback entry)
# Faster supertrend — rides short-term momentum waves
# ─────────────────────────────────────────────────────────────────────────────
def prepare_microtrend_5m(df1m: pd.DataFrame, p: dict) -> pd.DataFrame:
    df = df1m.resample("5min").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()
    df["atr"]      = _atr(df, p["atr_period"])
    df["st_dir"]   = _supertrend(df, p["st_period"], p["st_multiplier"])
    df["rsi"]      = _rsi(df["close"], p["rsi_period"])
    df["prev_rsi"] = df["rsi"].shift(1)
    df["vol_avg"]  = df["volume"].rolling(p.get("volume_avg_period", 20)).mean()
    df["vol_ratio"]= df["volume"] / df["vol_avg"].replace(0, 1e-9)
    return df.dropna()


def signal_microtrend_5m(row, p: dict):
    # Optional volume filter
    if row["vol_ratio"] < p.get("vol_min", 0.8):
        return None
    if row["st_dir"] == 1 and row["prev_rsi"] < p["rsi_pullback_low"] and row["rsi"] >= p["rsi_pullback_low"]:
        return "LONG"
    if row["st_dir"] == -1 and row["prev_rsi"] > p["rsi_pullback_high"] and row["rsi"] <= p["rsi_pullback_high"]:
        return "SHORT"
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Strategy dispatch
# ─────────────────────────────────────────────────────────────────────────────
STRATEGY_REGISTRY = {
    "scalp_1m":              (prepare_scalp_1m,              signal_scalp_1m),
    "trend_15m":             (prepare_trend_15m,             signal_trend_15m),
    "breakout_1h":           (prepare_breakout_1h,           signal_breakout_1h),
    "breakout_15m":          (prepare_breakout_15m,          signal_breakout_15m),
    "mean_revert_15m":       (prepare_mean_revert_15m,       signal_mean_revert_15m),
    "supertrend_15m":        (prepare_supertrend_15m,        signal_supertrend_15m),
    "ema_pullback_15m":      (prepare_ema_pullback_15m,      signal_ema_pullback_15m),
    "keltner_squeeze_15m":   (prepare_keltner_squeeze_15m,   signal_keltner_squeeze_15m),
    "wavetrend_15m":         (prepare_wavetrend_15m,         signal_wavetrend_15m),
    "vwap_revert_5m":        (prepare_vwap_revert_5m,        signal_vwap_revert_5m),
    # ── 5M scalp strategies ──────────────────────────────────────────────────
    "scalp_5m":              (prepare_scalp_5m,              signal_scalp_5m),
    "momentum_5m":           (prepare_momentum_5m,           signal_momentum_5m),
    "breakout_5m":           (prepare_breakout_5m,           signal_breakout_5m),
    "microtrend_5m":         (prepare_microtrend_5m,         signal_microtrend_5m),
}


MIN_TRADES_REQUIRED = 30   # penalise params that produce fewer than this

def run_single(params: dict, symbol: str) -> dict:
    """Backtest params on ONE symbol only. Used by per-symbol researcher."""
    p = params
    strategy = p.get("strategy_type", "breakout_15m")
    if strategy not in STRATEGY_REGISTRY:
        raise ValueError(f"Unknown strategy_type: {strategy}")
    prepare_fn, signal_fn = STRATEGY_REGISTRY[strategy]
    try:
        df1m   = load_data(symbol)
        df     = prepare_fn(df1m, p)
        val_df = df[df.index >= TRAIN_CUTOFF].copy()
        if len(val_df) < 100:
            return {"sharpe": -99, "win_rate": 0, "total_pnl": 0, "trades": 0}
        r = backtest(val_df, signal_fn, p)
        if r["trades"] < MIN_TRADES_REQUIRED:
            penalty = (MIN_TRADES_REQUIRED - r["trades"]) / MIN_TRADES_REQUIRED
            r["sharpe"] = round(r["sharpe"] - 2.0 * penalty, 4)
            r["trade_penalty"] = True
        return r
    except Exception as e:
        return {"sharpe": -99, "win_rate": 0, "total_pnl": 0, "trades": 0, "error": str(e)}


def run(params: dict = None) -> dict:
    """Backtest params across all available symbols (legacy multi-symbol mode)."""
    p = params or PARAMS
    strategy = p.get("strategy_type", "trend_15m")
    if strategy not in STRATEGY_REGISTRY:
        raise ValueError(f"Unknown strategy_type: {strategy}")

    prepare_fn, signal_fn = STRATEGY_REGISTRY[strategy]
    results = {}
    all_syms = ["BTCUSDT","ETHUSDT","SOLUSDT","BNBUSDT","XRPUSDT","ADAUSDT","DOGEUSDT",
                "AVAXUSDT","LINKUSDT","DOTUSDT","MATICUSDT","LTCUSDT","NEARUSDT","ATOMUSDT","UNIUSDT"]
    available = [s for s in all_syms if os.path.exists(os.path.join(DATA_DIR, f"{s}_1m.csv"))]

    for sym in available:
        results[sym] = run_single(p, sym)

    sharpes = [v["sharpe"] for v in results.values() if "sharpe" in v and v["sharpe"] > -90]
    combined_sharpe = round(sum(sharpes) / len(sharpes), 4) if sharpes else -99
    total_trades    = sum(v.get("trades", 0) for v in results.values())
    qualified_wrs   = [v["win_rate"] for v in results.values() if v.get("trades", 0) >= MIN_TRADES_REQUIRED]
    avg_win_rate    = round(sum(qualified_wrs) / len(qualified_wrs), 4) if qualified_wrs else 0

    return {
        "combined_sharpe": combined_sharpe,
        "avg_win_rate":    avg_win_rate,
        "total_trades":    total_trades,
        "strategy_type":   strategy,
        "symbols":         results,
        "params":          p,
    }


if __name__ == "__main__":
    import json
    result = run()
    print(json.dumps(result, indent=2))
