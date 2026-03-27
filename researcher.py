"""
researcher.py — Multi-strategy per-symbol optimizer.

Phase 1 (scan): Runs baselines of ALL strategies on each symbol → picks best.
Phase 2 (optimize): DeepSeek tunes params for the winning strategy per symbol.
Target: 60%+ win rate, 30+ trades, positive Sharpe.
"""
import os, json, time, copy, requests, importlib.util, math
from datetime import datetime

BASE_DIR  = os.path.dirname(__file__)
DATA_DIR  = os.path.join(BASE_DIR, "data")
LOG_FILE  = os.path.join(BASE_DIR, "research_log.jsonl")
BEST_FILE = os.path.join(BASE_DIR, "best_params.json")

DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
if not DEEPSEEK_API_KEY:
    raise RuntimeError("DEEPSEEK_API_KEY environment variable is required. Set it in your .env file or export it.")
DEEPSEEK_BASE    = "https://api.deepseek.com/v1"
DEEPSEEK_MODEL   = "deepseek-chat"

MAX_GENS         = 100              # more gens — 5m has more combos to explore
RESTART_GENS     = 40               # restart from defaults if stuck this long
MIN_TRADES       = 50               # 5M generates more signals — require more
WIN_RATE_TARGET  = 0.55             # 55%+ win rate target for scalps at high leverage

# Strategy scan order: 5M scalp strategies first, then fallback 15M
ALL_STRATEGIES = [
    "scalp_5m",
    "momentum_5m",
    "breakout_5m",
    "microtrend_5m",
    "vwap_revert_5m",
    "breakout_15m",
    "supertrend_15m",
]

# Default params per strategy — all 5M strategies default to 12x leverage
STRATEGY_DEFAULTS = {
    "scalp_5m": {
        "strategy_type": "scalp_5m",
        "rsi_period": 3, "rsi_oversold": 15.0, "rsi_overbought": 85.0,
        "ema_fast": 8, "ema_slow": 21,
        "volume_spike_mult": 1.8, "volume_avg_period": 20,
        "adx_period": 14, "min_adx": 15.0,
        "sl_atr_mult": 1.0, "tp1_r": 0.8, "tp2_r": 1.8, "tp3_r": 3.0,
        "risk_pct": 0.01, "max_concurrent": 3, "leverage": 12, "atr_period": 14,
    },
    "momentum_5m": {
        "strategy_type": "momentum_5m",
        "ema_fast": 3, "ema_slow": 8, "ema_trend": 50,
        "adx_threshold": 20.0, "adx_period": 14,
        "volume_spike_mult": 1.8, "volume_avg_period": 20,
        "sl_atr_mult": 1.0, "tp1_r": 0.8, "tp2_r": 2.0, "tp3_r": 3.5,
        "risk_pct": 0.01, "max_concurrent": 3, "leverage": 12, "atr_period": 14,
    },
    "breakout_5m": {
        "strategy_type": "breakout_5m",
        "bb_period": 14, "bb_std": 1.8,
        "vol_spike_breakout": 2.0, "volume_avg_period": 20,
        "adx_threshold": 18.0, "adx_period": 14,
        "rsi_period": 14, "rsi_oversold": 35.0, "rsi_overbought": 65.0,
        "ema_fast": 8, "ema_slow": 21,
        "sl_atr_mult": 1.0, "tp1_r": 0.8, "tp2_r": 2.0, "tp3_r": 3.5,
        "risk_pct": 0.01, "max_concurrent": 3, "leverage": 12, "atr_period": 14,
    },
    "microtrend_5m": {
        "strategy_type": "microtrend_5m",
        "st_period": 7, "st_multiplier": 2.0,
        "rsi_period": 14, "rsi_pullback_low": 40.0, "rsi_pullback_high": 60.0,
        "vol_min": 0.8, "volume_avg_period": 20,
        "sl_atr_mult": 1.0, "tp1_r": 0.8, "tp2_r": 2.0, "tp3_r": 3.5,
        "risk_pct": 0.01, "max_concurrent": 3, "leverage": 12, "atr_period": 14,
    },
    "vwap_revert_5m": {
        "strategy_type": "vwap_revert_5m",
        "rsi_period": 2, "rsi_oversold": 8.0, "rsi_overbought": 92.0,
        "vwap_dev_mult": 2.0, "vwap_std_period": 20,
        "sl_atr_mult": 1.0, "tp1_r": 0.8, "tp2_r": 1.8, "tp3_r": 3.0,
        "risk_pct": 0.01, "max_concurrent": 3, "leverage": 12, "atr_period": 14,
    },
    "breakout_15m": {
        "strategy_type": "breakout_15m",
        "bb_period": 20, "bb_std": 2.2, "vol_spike_breakout": 1.8,
        "adx_threshold": 18.0, "adx_period": 14,
        "rsi_period": 14, "rsi_oversold": 30.0, "rsi_overbought": 70.0,
        "ema_fast": 8, "ema_slow": 21,
        "sl_atr_mult": 1.2, "tp1_r": 1.0, "tp2_r": 2.0, "tp3_r": 4.0,
        "risk_pct": 0.01, "max_concurrent": 3, "leverage": 12, "atr_period": 14,
        "volume_avg_period": 20, "volume_spike_mult": 1.8, "ema_trend_required": True,
        "mr_rsi_oversold": 30.0, "mr_rsi_overbought": 70.0, "mr_bb_std": 2.0,
        "mr_bb_period": 20, "min_adx": 18.0,
    },
    "supertrend_15m": {
        "strategy_type": "supertrend_15m",
        "st_period": 10, "st_multiplier": 2.5,
        "rsi_period": 14, "rsi_pullback_low": 38.0, "rsi_pullback_high": 62.0,
        "adx_min": 18.0, "adx_period": 14,
        "sl_atr_mult": 1.2, "tp1_r": 1.0, "tp2_r": 2.5, "tp3_r": 5.0,
        "risk_pct": 0.01, "max_concurrent": 3, "leverage": 12, "atr_period": 14,
    },
    # ── Legacy (kept for compatibility) ──────────────────────────────────────
    "ema_pullback_15m": {
        "strategy_type": "ema_pullback_15m",
        "ema_fast": 9, "ema_mid": 21, "ema_slow": 50,
        "rsi_period": 14, "rsi_pullback_low": 38.0, "rsi_pullback_high": 60.0,
        "touch_pct": 0.003, "spread_min": 0.005,
        "sl_atr_mult": 1.5, "tp1_r": 1.8, "tp2_r": 3.5, "tp3_r": 6.0,
        "risk_pct": 0.01, "max_concurrent": 3, "leverage": 3, "atr_period": 14,
    },
    "wavetrend_15m": {
        "strategy_type": "wavetrend_15m",
        "wt_n1": 10, "wt_n2": 21,
        "wt_oversold": -60.0, "wt_overbought": 60.0,
        "wt_entry_max": 15.0,
        "sl_atr_mult": 1.5, "tp1_r": 1.5, "tp2_r": 2.5, "tp3_r": 4.5,
        "risk_pct": 0.01, "max_concurrent": 3, "leverage": 3, "atr_period": 14,
    },
    "keltner_squeeze_15m": {
        "strategy_type": "keltner_squeeze_15m",
        "bb_period": 20, "bb_std": 2.0,
        "kc_period": 20, "kc_atr_mult": 1.5,
        "mom_period": 12,
        "sl_atr_mult": 1.5, "tp1_r": 1.8, "tp2_r": 3.5, "tp3_r": 6.0,
        "risk_pct": 0.01, "max_concurrent": 3, "leverage": 3, "atr_period": 14,
    },
    "vwap_revert_5m": {
        "strategy_type": "vwap_revert_5m",
        "rsi_period": 2, "rsi_oversold": 8.0, "rsi_overbought": 92.0,
        "vwap_dev_mult": 2.0, "vwap_std_period": 20,
        "sl_atr_mult": 1.2, "tp1_r": 1.0, "tp2_r": 2.0, "tp3_r": 3.5,
        "risk_pct": 0.01, "max_concurrent": 3, "leverage": 3, "atr_period": 14,
    },
    "breakout_15m": {
        "strategy_type": "breakout_15m",
        "bb_period": 20, "bb_std": 2.2, "vol_spike_breakout": 1.8,
        "adx_threshold": 18.0, "adx_period": 14,
        "rsi_period": 14, "rsi_oversold": 30.0, "rsi_overbought": 70.0,
        "ema_fast": 8, "ema_slow": 21,
        "sl_atr_mult": 1.5, "tp1_r": 1.2, "tp2_r": 2.5, "tp3_r": 5.0,
        "risk_pct": 0.01, "max_concurrent": 3, "leverage": 3,
        "atr_period": 14, "volume_avg_period": 20,
        "volume_spike_mult": 1.8, "ema_trend_required": True,
        "mr_rsi_oversold": 30.0, "mr_rsi_overbought": 70.0,
        "mr_bb_std": 2.0, "mr_bb_period": 20, "min_adx": 18.0,
    },
    "mean_revert_15m": {
        "strategy_type": "mean_revert_15m",
        "mr_rsi_oversold": 28.0, "mr_rsi_overbought": 72.0,
        "mr_bb_std": 2.2, "mr_bb_period": 20,
        "rsi_period": 14, "atr_period": 14,
        "sl_atr_mult": 1.5, "tp1_r": 1.0, "tp2_r": 2.0, "tp3_r": 3.0,
        "risk_pct": 0.01, "max_concurrent": 3, "leverage": 3,
    },
}

# Strategy-specific tunable parameters and bounds for DeepSeek
STRATEGY_PARAM_BOUNDS = {
    "supertrend_15m": {
        "st_period":        (7, 20),
        "st_multiplier":    (1.5, 5.0),
        "rsi_pullback_low": (25.0, 50.0),
        "rsi_pullback_high":(52.0, 72.0),
        "adx_min":          (12.0, 28.0),
        "sl_atr_mult":      (0.8, 3.0),
        "tp1_r":            (1.0, 3.5),
        "tp2_r":            (2.0, 7.0),
        "tp3_r":            (4.0, 12.0),
    },
    "ema_pullback_15m": {
        "ema_fast":         (3, 15),
        "ema_mid":          (10, 35),
        "ema_slow":         (30, 100),
        "rsi_pullback_low": (25.0, 50.0),
        "rsi_pullback_high":(52.0, 70.0),
        "touch_pct":        (0.001, 0.010),
        "spread_min":       (0.002, 0.015),
        "sl_atr_mult":      (0.8, 3.0),
        "tp1_r":            (1.0, 3.5),
        "tp2_r":            (2.0, 6.0),
    },
    "wavetrend_15m": {
        "wt_n1":            (5, 20),
        "wt_n2":            (10, 35),
        "wt_entry_max":     (5.0, 40.0),
        "sl_atr_mult":      (0.8, 3.0),
        "tp1_r":            (0.6, 2.5),
        "tp2_r":            (1.2, 4.0),
        "tp3_r":            (2.0, 7.0),
    },
    "keltner_squeeze_15m": {
        "bb_period":        (5, 30),
        "bb_std":           (1.3, 3.0),
        "kc_period":        (10, 35),
        "kc_atr_mult":      (0.8, 2.5),
        "mom_period":       (5, 25),
        "sl_atr_mult":      (0.8, 3.0),
        "tp1_r":            (0.8, 3.0),
        "tp2_r":            (1.5, 6.0),
    },
    "vwap_revert_5m": {
        "rsi_period":       (1, 7),
        "rsi_oversold":     (5.0, 30.0),
        "rsi_overbought":   (70.0, 95.0),
        "vwap_dev_mult":    (0.8, 2.5),
        "vwap_std_period":  (10, 40),
        "sl_atr_mult":      (0.8, 2.5),
        "tp1_r":            (0.5, 2.0),
        "tp2_r":            (1.0, 3.5),
    },
    # ── 5M scalp strategy bounds (tight TP, tight SL for high leverage) ─────
    "scalp_5m": {
        "rsi_period":         (2, 6),
        "rsi_oversold":       (8.0, 25.0),
        "rsi_overbought":     (75.0, 92.0),
        "ema_fast":           (5, 15),
        "ema_slow":           (15, 40),
        "volume_spike_mult":  (1.2, 3.0),
        "min_adx":            (10.0, 25.0),
        "sl_atr_mult":        (0.6, 1.8),
        "tp1_r":              (0.5, 1.5),
        "tp2_r":              (1.0, 3.0),
        "tp3_r":              (2.0, 5.0),
    },
    "momentum_5m": {
        "ema_fast":           (2, 8),
        "ema_slow":           (6, 20),
        "ema_trend":          (30, 80),
        "adx_threshold":      (15.0, 30.0),
        "volume_spike_mult":  (1.3, 3.0),
        "sl_atr_mult":        (0.6, 1.8),
        "tp1_r":              (0.5, 1.5),
        "tp2_r":              (1.0, 3.0),
        "tp3_r":              (2.0, 5.0),
    },
    "breakout_5m": {
        "bb_period":          (8, 20),
        "bb_std":             (1.3, 2.5),
        "vol_spike_breakout": (1.5, 3.5),
        "adx_threshold":      (12.0, 28.0),
        "ema_fast":           (5, 15),
        "ema_slow":           (15, 40),
        "rsi_oversold":       (25.0, 45.0),
        "rsi_overbought":     (55.0, 75.0),
        "sl_atr_mult":        (0.6, 1.8),
        "tp1_r":              (0.5, 1.5),
        "tp2_r":              (1.0, 3.0),
        "tp3_r":              (2.0, 5.0),
    },
    "microtrend_5m": {
        "st_period":          (5, 14),
        "st_multiplier":      (1.2, 3.5),
        "rsi_pullback_low":   (30.0, 50.0),
        "rsi_pullback_high":  (50.0, 70.0),
        "vol_min":            (0.5, 2.0),
        "sl_atr_mult":        (0.6, 1.8),
        "tp1_r":              (0.5, 1.5),
        "tp2_r":              (1.0, 3.0),
        "tp3_r":              (2.0, 5.0),
    },
    "vwap_revert_5m": {
        "rsi_period":         (1, 7),
        "rsi_oversold":       (5.0, 30.0),
        "rsi_overbought":     (70.0, 95.0),
        "vwap_dev_mult":      (0.8, 2.5),
        "vwap_std_period":    (10, 40),
        "sl_atr_mult":        (0.6, 1.8),
        "tp1_r":              (0.5, 1.5),
        "tp2_r":              (1.0, 3.0),
    },
    "breakout_15m": {
        "bb_std":             (1.5, 3.0),
        "bb_period":          (10, 30),
        "vol_spike_breakout": (1.2, 3.5),
        "adx_threshold":      (10.0, 30.0),
        "sl_atr_mult":        (0.8, 2.0),
        "tp1_r":              (0.6, 2.0),
        "tp2_r":              (1.2, 4.0),
        "ema_fast":           (3, 20),
        "ema_slow":           (10, 50),
        "rsi_oversold":       (20.0, 45.0),
        "rsi_overbought":     (55.0, 80.0),
    },
    "supertrend_15m": {
        "st_period":          (6, 18),
        "st_multiplier":      (1.5, 4.0),
        "rsi_pullback_low":   (25.0, 50.0),
        "rsi_pullback_high":  (52.0, 72.0),
        "adx_min":            (12.0, 28.0),
        "sl_atr_mult":        (0.8, 2.0),
        "tp1_r":              (0.6, 2.0),
        "tp2_r":              (1.2, 4.0),
        "tp3_r":              (2.5, 8.0),
    },
    # ── Legacy bounds (kept for compatibility) ────────────────────────────────
    "mean_revert_15m": {
        "mr_rsi_oversold":  (15.0, 40.0),
        "mr_rsi_overbought":(60.0, 85.0),
        "mr_bb_std":        (1.5, 3.0),
        "mr_bb_period":     (10, 30),
        "sl_atr_mult":      (0.8, 3.0),
        "tp1_r":            (0.6, 2.5),
        "tp2_r":            (1.2, 4.0),
    },
}

# Per-symbol hints for DeepSeek
SYMBOL_HINTS = {
    "BTCUSDT":      "BTC moves slowly but cleanly. On 5M use tight SL (0.8-1.2×ATR), quick tp1 (0.6-1.0R). Low noise but low frequency.",
    "ETHUSDT":      "ETH is BTC with extra beta. 5M momentum and breakouts work well. Moderate vol spikes.",
    "SOLUSDT":      "SOL is very volatile on 5M — sharp explosive moves. Tight SL (0.7-1.0×ATR), quick tp1 (0.5-0.8R).",
    "XRPUSDT":      "XRP has sudden explosive pumps. High vol_spike filter needed. momentum_5m or breakout_5m best.",
    "DOGEUSDT":     "DOGE is meme-driven, noisy on 5M. Needs very high volume confirmation (2.0-3.0x). Wide SL.",
    "TRXUSDT":      "TRX trends cleanly and steadily on 5M too. scalp_5m and microtrend_5m work well.",
    "FETUSDT":      "FET is AI narrative token — explosive momentum bursts. momentum_5m/breakout_5m with high vol filter.",
    "TAOUSDT":      "TAO is high volatility AI token. Sharp moves up and down. Tight SL, quick tp1.",
    "AXSUSDT":      "AXS is gaming/metaverse token — moderate volatility, follows gaming sentiment. EMA-based entries best.",
    "FARTCOINUSDT": "FARTCOIN is extreme meme coin — very spiky, low liquidity. Only very high vol spikes (2.5-3.5x). Wide SL.",
    "PEPEUSDT":     "PEPE is meme coin — needs very high volume/momentum confirmation (2.0-3.0x). Quick TP1.",
    "SHIBUSDT":     "SHIB is mostly flat with occasional explosive pumps. High vol filter, quick exit.",
    "WIFUSDT":      "WIF is meme coin — only catches large explosive moves. Strict vol filter, wide SL.",
    "RENDERUSDT":   "RENDER is AI narrative, volatile. Momentum-driven. breakout_5m and momentum_5m suit it.",
    "SOLUSDT":      "SOL volatile with sharp 5M moves. scalp_5m with tight SL works best.",
}

# Focus symbols: user-specified + additional volatile tokens
TARGET_SYMBOLS = [
    "SOLUSDT",
    "PEPEUSDT",
    "DOGEUSDT",
    "BTCUSDT",
    "ETHUSDT",
    "TRXUSDT",
    "FETUSDT",
    "TAOUSDT",
    "AXSUSDT",
    "FARTCOINUSDT",
    "WIFUSDT",
    "SHIBUSDT",
    "RENDERUSDT",
    "XRPUSDT",
]


# ── Core helpers ───────────────────────────────────────────────────────────
def load_train():
    spec = importlib.util.spec_from_file_location("train", os.path.join(BASE_DIR, "train.py"))
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_backtest(params: dict, symbol: str) -> dict:
    return load_train().run_single(params, symbol)


def log(entry: dict):
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")


def available_symbols():
    return [s for s in TARGET_SYMBOLS if os.path.exists(os.path.join(DATA_DIR, f"{s}_1m.csv"))]


def load_state() -> dict:
    if os.path.exists(BEST_FILE):
        try:
            with open(BEST_FILE) as f:
                data = json.load(f)
            if data.get("format") == "per_symbol_v2":
                return data
        except Exception:
            pass
    return {"format": "per_symbol_v2", "symbols": {}, "saved_at": None}


def save_state(state: dict):
    state["saved_at"] = datetime.utcnow().isoformat()
    with open(BEST_FILE, "w") as f:
        json.dump(state, f, indent=2)


def fresh_symbol_state():
    return {
        "best_strategy":    None,
        "scan_done":        False,
        "scan_results":     {},      # strategy -> result
        "params":           None,
        "result":           None,
        "generations":      0,
        "status":           "pending",
        "last_improvement_gen": 0,
        "rejected_history": [],
        "target_hit":       False,
    }


def pick_next_symbol(state: dict, syms: list, generation: int) -> str:
    # Priority 1: symbols that haven't finished strategy scan
    scanning = [s for s in syms
                if not state["symbols"].get(s, {}).get("scan_done")]
    if scanning:
        return scanning[generation % len(scanning)]
    # Priority 2: active symbols below MAX_GENS without target
    active = [s for s in syms
              if state["symbols"].get(s, {}).get("scan_done") and
              not state["symbols"][s].get("target_hit") and
              state["symbols"][s].get("generations", 0) < MAX_GENS and
              state["symbols"][s].get("status") not in ("done", "struggling")]
    if active:
        return active[generation % len(active)]
    # Priority 3: any non-target symbol
    non_target = [s for s in syms if not state["symbols"].get(s, {}).get("target_hit")]
    if non_target:
        return non_target[generation % len(non_target)]
    # All hit target — improve best
    best_sym, best_sharpe = syms[0], -999
    for s in syms:
        sh = (state["symbols"].get(s, {}).get("result") or {}).get("sharpe", -999)
        if sh > best_sharpe:
            best_sharpe, best_sym = sh, s
    return best_sym


def ask_deepseek(symbol: str, strategy: str, current_params: dict,
                 current_result: dict, rejected_history: list) -> dict | None:
    hint   = SYMBOL_HINTS.get(symbol, "Standard altcoin.")
    bounds = STRATEGY_PARAM_BOUNDS.get(strategy, {})
    sharpe   = (current_result or {}).get("sharpe", -99)
    win_rate = (current_result or {}).get("win_rate", 0)
    trades   = (current_result or {}).get("trades", 0)

    bounds_str = "\n".join(f"  {k}: {lo} – {hi}" for k, (lo, hi) in bounds.items())

    rejected_section = ""
    if rejected_history:
        lines = []
        for h in rejected_history[-6:]:
            kp = {k: h["params"].get(k) for k in bounds if k in h["params"]}
            lines.append(f"  Sharpe={h['sharpe']:.3f} Win={h['win_rate']:.1%} "
                         f"Trades={h['trades']} | {kp}")
        rejected_section = "\n## Already REJECTED — do NOT repeat:\n" + "\n".join(lines)

    diag = []
    if win_rate < WIN_RATE_TARGET: diag.append("Win rate too low — tighten entry filters (RSI thresholds, vol spike, ADX)")
    if trades < MIN_TRADES: diag.append("Too few trades — loosen entry filters (lower vol_spike, wider RSI range, lower ADX)")
    if sharpe < 0: diag.append("Negative Sharpe — ensure tp1_r > sl_atr_mult so each winner covers the loser")

    is_5m = "_5m" in strategy
    timeframe_note = (
        "This is a 5M SCALP strategy at 12x leverage. Trades should be quick (5-30 bars max). "
        "tp1 should be tight (0.5-1.2R) for quick partial exits. sl_atr_mult should be tight (0.6-1.2) to cut losses fast. "
        "High win rate (55%+) is more important than large TP ratios — we scalp frequently, not swing."
    ) if is_5m else (
        "This is a 15M strategy at 12x leverage. Moderate holding time. "
        "tp1 can be 0.8-1.5R. sl_atr_mult 0.8-1.5."
    )

    prompt = f"""Optimize the '{strategy}' crypto strategy for {symbol}.

## Trading context:
{timeframe_note}

## Coin behaviour:
{hint}

## Hard targets:
1. win_rate >= {WIN_RATE_TARGET:.0%}
2. trades >= {MIN_TRADES}  (fewer trades → -2 Sharpe penalty)
3. sharpe > 0

## Current best for {symbol}:
Sharpe: {sharpe:.4f} | Win: {win_rate:.1%} | Trades: {trades}

## Diagnosis:
{chr(10).join(diag) if diag else "Getting close — fine tune for final push."}
{rejected_section}

## Tunable parameters and bounds:
{bounds_str}

## Current params:
{json.dumps({k: current_params.get(k) for k in bounds}, indent=2)}

## Rules:
- Change 1-3 parameters per generation
- Ensure tp1_r > sl_atr_mult for positive expectancy
- Output ONLY JSON, no markdown

Respond: {{"reason": "one sentence", "params": {{...all params including unchanged ones...}}}}
"""
    try:
        r = requests.post(
            f"{DEEPSEEK_BASE}/chat/completions",
            headers={"Authorization": f"Bearer {DEEPSEEK_API_KEY}",
                     "Content-Type": "application/json"},
            json={"model": DEEPSEEK_MODEL,
                  "messages": [{"role": "user", "content": prompt}],
                  "temperature": 0.85, "max_tokens": 700},
            timeout=40,
        )
        content = r.json()["choices"][0]["message"]["content"].strip()
        if "```" in content:
            for part in content.split("```"):
                p = part.strip().lstrip("json").strip()
                try:
                    return json.loads(p)
                except Exception:
                    continue
        return json.loads(content)
    except Exception as e:
        print(f"  DeepSeek error: {e}")
        return None


# ── Main loop ─────────────────────────────────────────────────────────────
def main():
    print("=" * 70)
    print("OracleHawk Researcher — 5M Scalp Edition (12x leverage)")
    print(f"Symbols: {', '.join(TARGET_SYMBOLS)}")
    print(f"Strategies: {', '.join(ALL_STRATEGIES)}")
    print(f"Target: {WIN_RATE_TARGET:.0%} win | {MIN_TRADES}+ trades | Sharpe > 0")
    print("=" * 70)

    # Always start fresh — new symbol set and strategies
    if os.path.exists(BEST_FILE):
        os.rename(BEST_FILE, BEST_FILE + ".bak")
        print("  Fresh run — backed up old state → best_params.json.bak")

    state      = load_state()
    generation = 0

    while True:
        generation += 1
        syms = available_symbols()
        if not syms:
            print("No data files found — waiting...")
            time.sleep(10)
            continue

        # Register new symbols
        for s in syms:
            if s not in state["symbols"]:
                state["symbols"][s] = fresh_symbol_state()
                print(f"  📥 New symbol: {s}")

        symbol = pick_next_symbol(state, syms, generation)
        info   = state["symbols"][symbol]

        # ── PHASE 1: Strategy scan ─────────────────────────────────────────
        if not info["scan_done"]:
            remaining = [st for st in ALL_STRATEGIES if st not in info["scan_results"]]
            if remaining:
                strategy = remaining[0]
                params   = copy.deepcopy(STRATEGY_DEFAULTS[strategy])
                print(f"\n[GEN {generation}] {symbol} | SCAN {strategy}")
                try:
                    result = run_backtest(params, symbol)
                except Exception as e:
                    print(f"  Error: {e}")
                    time.sleep(5)
                    continue

                sharpe   = result.get("sharpe", -99)
                win_rate = result.get("win_rate", 0)
                trades   = result.get("trades", 0)
                tgt      = sharpe > 0 and win_rate >= WIN_RATE_TARGET and trades >= MIN_TRADES
                print(f"  {strategy}: Sharpe={sharpe:.4f} Win={win_rate:.1%} Trades={trades}"
                      + (" 🎯" if tgt else ""))
                info["scan_results"][strategy] = result

                log({"gen": generation, "symbol": symbol, "phase": "scan",
                     "strategy": strategy, "sharpe": sharpe,
                     "win_rate": win_rate, "trades": trades})
                save_state(state)
                continue

            # All strategies scanned — pick the best
            best_st  = max(info["scan_results"],
                           key=lambda s: info["scan_results"][s].get("sharpe", -99))
            best_res = info["scan_results"][best_st]
            info["best_strategy"]        = best_st
            info["params"]               = copy.deepcopy(STRATEGY_DEFAULTS[best_st])
            info["result"]               = best_res
            info["scan_done"]            = True
            info["status"]               = "active"
            info["generations"]          = 1
            info["last_improvement_gen"] = generation

            sh = best_res.get("sharpe", -99)
            wr = best_res.get("win_rate", 0)
            tr = best_res.get("trades", 0)
            tgt = sh > 0 and wr >= WIN_RATE_TARGET and tr >= MIN_TRADES
            if tgt:
                info["target_hit"] = True

            print(f"\n  ✅ {symbol} best strategy: {best_st} "
                  f"(Sharpe={sh:.4f} Win={wr:.1%} Trades={tr})"
                  + (" 🎯 TARGET HIT!" if tgt else ""))

            # Print full scan table
            print(f"  {'Strategy':<24} {'Sharpe':>8}  {'Win':>6}  {'Trades':>7}")
            for st, r in sorted(info["scan_results"].items(),
                                 key=lambda x: x[1].get("sharpe", -99), reverse=True):
                marker = " ←" if st == best_st else ""
                print(f"  {st:<24} {r.get('sharpe',-99):>8.4f}  "
                      f"{r.get('win_rate',0):>6.1%}  {r.get('trades',0):>7}{marker}")

            log({"gen": generation, "symbol": symbol, "phase": "scan_complete",
                 "best_strategy": best_st, "sharpe": sh, "win_rate": wr, "trades": tr})
            save_state(state)
            continue

        # ── PHASE 2: Optimization ─────────────────────────────────────────
        strategy = info["best_strategy"]
        print(f"\n[GEN {generation}] {symbol} [{strategy}] | "
              f"opt_gen#{info['generations']} | Sharpe={info['result'].get('sharpe',-99):.4f} "
              f"Win={info['result'].get('win_rate',0):.1%}")

        if info.get("target_hit"):
            print(f"  🎯 Already at target — skipping")
            time.sleep(1)
            continue

        suggestion = ask_deepseek(symbol, strategy, info["params"],
                                  info["result"], info.get("rejected_history", []))
        if suggestion is None:
            print("  No suggestion — retrying in 15s...")
            time.sleep(15)
            continue

        reason    = suggestion.get("reason", "")
        suggested = suggestion.get("params", {})
        if not suggested:
            time.sleep(5)
            continue

        # Merge onto current params so no fields go missing
        new_params = {**copy.deepcopy(info["params"]), **suggested}
        new_params["strategy_type"] = strategy
        print(f"  Reason: {reason}")

        try:
            new_result = run_backtest(new_params, symbol)
        except Exception as e:
            print(f"  Backtest error: {e}")
            time.sleep(5)
            continue

        new_sharpe   = new_result.get("sharpe", -99)
        best_sharpe  = info["result"].get("sharpe", -99)
        new_win_rate = new_result.get("win_rate", 0)
        new_trades   = new_result.get("trades", 0)
        target_hit   = new_sharpe > 0 and new_win_rate >= WIN_RATE_TARGET and new_trades >= MIN_TRADES

        print(f"  Result → Sharpe={new_sharpe:.4f} | Win={new_win_rate:.1%} | Trades={new_trades}"
              + (" 🎯 TARGET HIT!" if target_hit else ""))

        if new_sharpe > best_sharpe:
            print(f"  ✅ IMPROVED: {best_sharpe:.4f} → {new_sharpe:.4f}")
            info["params"]               = new_params
            info["result"]               = new_result
            info["last_improvement_gen"] = generation
            if target_hit:
                info["target_hit"] = True
                print(f"  🎯🎯🎯 {symbol} HIT TARGET: {new_win_rate:.1%} win, "
                      f"{new_trades} trades, Sharpe {new_sharpe:.4f}")
            log({"gen": generation, "symbol": symbol, "type": "improvement",
                 "strategy": strategy, "sharpe": new_sharpe,
                 "win_rate": new_win_rate, "trades": new_trades,
                 "reason": reason, "params": new_params})
        else:
            print(f"  ❌ No improvement ({new_sharpe:.4f} ≤ {best_sharpe:.4f})")
            info.setdefault("rejected_history", []).append({
                "sharpe": new_sharpe, "win_rate": new_win_rate,
                "trades": new_trades, "params": new_params,
            })
            info["rejected_history"] = info["rejected_history"][-10:]
            log({"gen": generation, "symbol": symbol, "type": "rejected",
                 "strategy": strategy, "sharpe": new_sharpe, "params": new_params})

        info["generations"] += 1

        # Random restart if stuck
        gens_stuck = generation - info.get("last_improvement_gen", 0)
        if gens_stuck >= RESTART_GENS:
            print(f"  ♻️  {symbol} stuck {gens_stuck} gens — restarting from defaults")
            info["params"]               = copy.deepcopy(STRATEGY_DEFAULTS[strategy])
            info["rejected_history"]     = []
            info["last_improvement_gen"] = generation

        if info["generations"] >= MAX_GENS and not info.get("target_hit"):
            info["status"] = "done"

        # Leaderboard every 15 gens
        if generation % 15 == 0:
            print("\n  ── LEADERBOARD ───────────────────────────────────────────")
            hits = 0
            for s in syms:
                si = state["symbols"].get(s)
                if not si or not si.get("result"):
                    continue
                r    = si["result"]
                ok   = "🎯" if si.get("target_hit") else ("✅" if r.get("sharpe", 0) > 0 else "  ")
                scan = "scan" if not si.get("scan_done") else si.get("best_strategy", "?")
                print(f"  {ok} {s:12s} [{scan:22s}] "
                      f"Sharpe={r.get('sharpe',0):>8.4f} "
                      f"Win={r.get('win_rate',0):.0%} "
                      f"Trades={r.get('trades',0):>4}")
                if si.get("target_hit"):
                    hits += 1
            print(f"  ── {hits}/{len(syms)} symbols at target ──────────────")

        save_state(state)


if __name__ == "__main__":
    main()
