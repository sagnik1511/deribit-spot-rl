# DSRL — Deribit Spot RL

DSRL studies portfolio construction and rebalancing on Deribit spot markets. It uses public historical and live market data. Orders, fills, and portfolio balances are simulated locally.

## Portfolio and signals

Track a universe of spot pairs and maintain balances in their underlying currencies, including the cash allocation. Use price and order-book features to decide which assets to hold, how much to hold, and when to rebalance. The first policy proposes target weights. The execution simulator translates the difference between current and target holdings into buy and sell orders, subject to available balances, minimum sizes, fees, and liquidity.

## Research plan

1. Discover instruments through Deribit's spot reference data and record timestamped metadata, order-book snapshots and deltas, and trades for replay and OHLCV aggregation.
2. Run a rule-based portfolio and RL policies in the same chronological replay. Compare out-of-sample net portfolio return, drawdown, turnover, and execution costs under the same fill assumptions.
3. Use the policy's recorded decisions to extract plain rules. Replay the rules independently to measure how much of the learned policy's performance they retain.
4. Run the verified rules in C++ against the live public feed with local simulated fills. Measure simulated portfolio performance and receive-to-decision latency.

[Deribit instrument reference](https://docs.deribit.com/api-reference/market-data/public-get_instruments)

## Run the first version

The full plan is in [plan.md](plan.md). Use Python 3.11 or later. The PPO extra installs Gymnasium, PyTorch, and Stable-Baselines3.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[ppo]'
```

### Verify the pipeline on synthetic data

```sh
python -m unittest discover -s tests -v
python -m tests.fixture --dataset data/demo --config data/demo.toml
dsrl backtest --dataset data/demo --config data/demo.toml --split test --policy equal-weight --output runs/demo-equal
dsrl train --dataset data/demo --config data/demo.toml --timesteps 256 --model runs/demo-model
dsrl backtest --dataset data/demo --config data/demo.toml --split validation --policy ppo --model runs/demo-model --output runs/demo-validation
dsrl backtest --dataset data/demo --config data/demo.toml --split test --policy ppo --model runs/demo-model --output runs/demo-test
```

The fixture is for checking mechanics. For a research run, use your actual recording, select chronological splits, and inspect validation results before opening the final test window. Run the test again with `--policy momentum` for the second baseline. Use the same PPO checkpoint with `--fee-multiplier` and `--latency-multiplier` for sensitivity runs. Use a new output directory for each command.

### Record public data

```sh
mkdir -p data
dsrl refdata BTC_USDT ETH_USDT --output data/spot-universe.json
dsrl capture --refdata data/spot-universe.json --dataset data/spot-capture --seconds 3600
dsrl candles --dataset data/spot-capture --output data/spot-candles.parquet --minutes 1
```

Run `dsrl reference --output data/deribit-spots.json` to discover available instrument names. The `refdata` command resolves the requested tickers against Deribit, validates that they are open native spot pairs with a common quote currency, and saves their metadata in the order you provide. Capture reads that file and archives it as `instruments.json` next to the Zstd-compressed `events.parquet`. Candle export uses captured trade prints and emits bars only where trades were recorded. Each capture is a separate dataset. Historical files from an existing recorder need to be converted to this event schema before replay.

Copy `config.example.toml` and set UTC boundaries to match the recording. Replay and PPO use the ticker universe archived with that dataset. Each split starts with fresh books for all selected symbols and must fit inside the capture. The model directory contains one `ppo.zip` and its training metadata. Evaluation writes `summary.json`, `decisions.jsonl`, and `orders.csv`. The summary lists tickers in portfolio order. Target weights follow that order and append cash as the last entry. Older captures with a full instrument catalog still use `[universe].symbols` in the replay config.

The fill model uses delayed, immediate price-capped orders against displayed depth. Fees are a configurable flat rate charged in the quote currency. Buys reserve existing cash at submission, and inventory is valued at the latest usable midpoint. Review the execution settings before interpreting a backtest. Rule extraction, resting-order queue modeling, and the C++ live paper simulator are later milestones.
