"""
researcher.py — The autonomous research loop.
Each cycle:
1. Runs backtest with current best params (train.py)
2. Asks Kimi to propose better params
3. Backtests new params
4. Keeps if better Sharpe, discards if worse
5. Logs everything, loops forever
"""
import os, json, time, copy, requests, importlib.util, sys
from datetime import datetime

BASE_DIR    = os.path.dirname(__file__)
LOG_FILE    = os.path.join(BASE_DIR, "research_log.jsonl")
BEST_FILE   = os.path.join(BASE_DIR, "best_params.json")
PROGRAM_MD  = os.path.join(BASE_DIR, "program.md")

KIMI_API_KEY = "sk-GgGcWbpmumiCuOfS5zz7389rJlDFO9aIMQQT3tpgm7LXNMpB"
KIMI_BASE    = "https://api.moonshot.ai/v1"
KIMI_MODEL   = "moonshot-v1-8k"  # cheap + fast for parameter suggestions


def load_train():
    """Dynamically import train.py so we can call run() with custom params."""
    spec = importlib.util.spec_from_file_location("train", os.path.join(BASE_DIR, "train.py"))
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_backtest(params: dict) -> dict:
    mod = load_train()
    return mod.run(params)


def ask_kimi(program: str, current_params: dict, current_result: dict, best_result: dict) -> dict | None:
    """Call Kimi to propose new params."""
    prompt = f"""
{program}

## Current best result
Sharpe: {best_result.get('combined_sharpe')}
Win rate (BTC): {best_result.get('symbols', {}).get('BTCUSDT', {}).get('win_rate')}
Total PnL (BTC): {best_result.get('symbols', {}).get('BTCUSDT', {}).get('total_pnl')}
Trades (BTC): {best_result.get('symbols', {}).get('BTCUSDT', {}).get('trades')}

## Last tested result
Sharpe: {current_result.get('combined_sharpe')}

## Current PARAMS
{json.dumps(current_params, indent=2)}

Propose your next change:
"""
    try:
        r = requests.post(
            f"{KIMI_BASE}/chat/completions",
            headers={"Authorization": f"Bearer {KIMI_API_KEY}", "Content-Type": "application/json"},
            json={
                "model": KIMI_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.7,
                "max_tokens": 800,
            },
            timeout=30,
        )
        content = r.json()["choices"][0]["message"]["content"].strip()
        # Strip markdown if present
        if "```" in content:
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        return json.loads(content)
    except Exception as e:
        print(f"  Kimi error: {e}")
        return None


def log(entry: dict):
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")


def load_best() -> tuple[dict, dict]:
    """Load best params and result from file, or use defaults."""
    if os.path.exists(BEST_FILE):
        with open(BEST_FILE) as f:
            data = json.load(f)
        return data["params"], data["result"]
    mod = load_train()
    return copy.deepcopy(mod.PARAMS), {"combined_sharpe": -99, "symbols": {}}


def save_best(params: dict, result: dict):
    with open(BEST_FILE, "w") as f:
        json.dump({"params": params, "result": result, "saved_at": datetime.utcnow().isoformat()}, f, indent=2)


def main():
    print("=" * 60)
    print("PhantomScalper Auto-Researcher")
    print("Using Kimi (moonshot-v1-8k) for strategy optimization")
    print("=" * 60)

    with open(PROGRAM_MD) as f:
        program = f.read()

    best_params, best_result = load_best()
    generation = 0

    # Run baseline if no best yet
    if best_result.get("combined_sharpe", -99) == -99:
        print("\n[GEN 0] Running baseline backtest...")
        best_result = run_backtest(best_params)
        save_best(best_params, best_result)
        print(f"  Baseline Sharpe: {best_result['combined_sharpe']}")
        log({"gen": 0, "type": "baseline", "result": best_result, "params": best_params})

    current_params = copy.deepcopy(best_params)
    current_result = best_result

    while True:
        generation += 1
        print(f"\n[GEN {generation}] Best Sharpe so far: {best_result['combined_sharpe']}")

        # Ask Kimi for new params
        print("  Asking Kimi for parameter suggestions...")
        suggestion = ask_kimi(program, current_params, current_result, best_result)
        if suggestion is None:
            print("  No suggestion received, retrying in 30s...")
            time.sleep(30)
            continue

        reason     = suggestion.get("reason", "")
        new_params = suggestion.get("params", {})

        if not new_params:
            print("  Invalid suggestion format, skipping...")
            continue

        print(f"  Reason: {reason}")
        print(f"  Testing new params...")

        # Backtest new params
        try:
            new_result = run_backtest(new_params)
        except Exception as e:
            print(f"  Backtest error: {e}")
            log({"gen": generation, "type": "error", "error": str(e), "params": new_params})
            time.sleep(5)
            continue

        new_sharpe  = new_result.get("combined_sharpe", -99)
        best_sharpe = best_result.get("combined_sharpe", -99)

        btc = new_result.get("symbols", {}).get("BTCUSDT", {})
        print(f"  Result → Sharpe: {new_sharpe} | Win: {btc.get('win_rate',0):.1%} | PnL: ${btc.get('total_pnl',0):,.0f} | Trades: {btc.get('trades',0)}")

        if new_sharpe > best_sharpe:
            print(f"  ✅ IMPROVEMENT! {best_sharpe} → {new_sharpe} — keeping")
            best_params = new_params
            best_result = new_result
            save_best(best_params, best_result)
            log({"gen": generation, "type": "improvement", "sharpe": new_sharpe,
                 "reason": reason, "result": new_result, "params": new_params})
        else:
            print(f"  ❌ No improvement ({new_sharpe} ≤ {best_sharpe}) — discarding")
            log({"gen": generation, "type": "rejected", "sharpe": new_sharpe,
                 "reason": reason, "result": new_result, "params": new_params})

        current_params = new_params
        current_result = new_result

        # Small delay between cycles
        time.sleep(5)


if __name__ == "__main__":
    main()
