# PhantomScalper Auto-Researcher

Autonomous trading strategy optimizer inspired by Karpathy's AutoResearch.

Uses Kimi (Moonshot AI) to propose parameter changes, backtests them against
2 years of real BTC/ETH/SOL data, and keeps only improvements.

## How it works

1. `prepare.py` — downloads 2 years of 1m OHLCV data from Binance (run once)
2. `train.py` — backtest engine + PARAMS dict (edited by the AI each cycle)
3. `program.md` — instructions for the AI researcher agent
4. `researcher.py` — autonomous loop: propose → backtest → keep/discard → repeat

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Download data (run once, takes ~10 min)
python prepare.py

# Run the researcher overnight
nohup python researcher.py >> research.log 2>&1 &
```

## Results

Best params saved to `best_params.json`. Full history in `research_log.jsonl`.

## Apply best params to PhantomScalper

After overnight run, copy values from `best_params.json` into
`../crypto_trading_bot/config/config.yaml`.
