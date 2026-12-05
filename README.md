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
demo_symbols=(--symbol AAA_USDC --symbol BBB_USDC)
dsrl backtest "${demo_symbols[@]}" --dataset data/demo --config data/demo.toml --split test --policy equal-weight --output runs/demo-equal
dsrl train "${demo_symbols[@]}" --dataset data/demo --config data/demo.toml --timesteps 256 --model runs/demo-model
dsrl backtest "${demo_symbols[@]}" --dataset data/demo --config data/demo.toml --split validation --policy ppo --model runs/demo-model --output runs/demo-validation
dsrl backtest "${demo_symbols[@]}" --dataset data/demo --config data/demo.toml --split test --policy ppo --model runs/demo-model --output runs/demo-test
```

The fixture is for checking mechanics. For a research run, use your actual recording, select chronological splits, and inspect validation results before opening the final test window. Run the test again with `--policy momentum` for the second baseline. Use the same PPO checkpoint with `--fee-multiplier` and `--latency-multiplier` for sensitivity runs. Use a new output directory for each command.

### Reference data and public capture

Run a MongoDB server on loopback. DSRL defaults to `mongodb://127.0.0.1:27017` and the `dsrl` database. Use `DSRL_MONGO_URI` and `DSRL_MONGO_DATABASE` for a different instance.

If using the project-local MongoDB install, restart it from the project directory with:

```sh
data/mongodb/mongod --bind_ip 127.0.0.1 --port 27017 --dbpath data/mongodb/db \
  --logpath data/mongodb/mongod.log --logappend --wiredTigerCacheSizeGB 0.25 --fork
```

```sh
mkdir -p data
dsrl refdata
capture_dir="data/spot-capture-$(date -u +%Y%m%dT%H%M%SZ)"
dsrl capture --symbol BTC_USDT --symbol ETH_USDT \
  --dataset "$capture_dir" --continuous
dsrl candles --dataset "$capture_dir" --output "$capture_dir/candles.parquet" --minutes 1
```

Use Ctrl-C to finish a continuous capture, or replace `--continuous` with `--seconds 3600` for a one-hour run. The recorder groups all selected tickers into this layout:

```text
<capture>/
  instruments.json
  date=2026-12-05/
    hour=05/
      instruments.json
      quotes.parquet
      trades.parquet
```

Hours follow local receipt timestamps on the UTC clock. The quote file holds L2 order-book snapshots, updates, and feed resets. The trade file holds trade prints. Both use Zstd-compressed Parquet and are published together at rollover. Ctrl-C or a completed timed run finalizes the current partial hour. A rollover carries the latest book state and its original update time into the next hour so it remains independently replayable.

MongoDB stores one document per ticker in `dsrl.refdata`. The ticker is `_id`, the first complete snapshot is `init`, and later observations append only changed fields under UTC timestamp keys such as `2026-12-05T03:00:00_123456Z`. A revision has `set` for new or changed values and `unset` for removed fields. `checked_at` tracks the latest observation even when no revision is added.

`dsrl refdata` refreshes the full catalog once from Deribit and assembles it from MongoDB. Add `--output <file>` to export that snapshot. For a historical observation, use `dsrl refdata --as-of <UTC-timestamp> --output <file>`. This reads MongoDB without refreshing, skips symbols first observed after the cutoff, and applies only revisions at or before it. History starts with the first stored observation for each ticker.

Capture refreshes MongoDB refdata at startup and at each UTC hour boundary while the recorder runs. The hourly refresh runs alongside the market feed. Each hour archives the selected metadata known when that hour opened. An explicit `--refdata <file>` uses that fixed snapshot for the run. Coinbase-routed instruments use the public Deribit book feed, with trade prints available for native books.

Pass the capture root to replay and candle export to read all finalized hours, or pass an individual finalized hour. Replay reads quotes, and OHLCV export reads trades. Existing datasets with a single `events.parquet` still work. For an experiment on an ongoing capture, set its end time within a finalized hour.

Copy `config.example.toml` and set UTC boundaries to match the recording. Pass each portfolio ticker with `--symbol` to both training and backtesting. You can select a subset of the captured tickers, using distinct base currencies and a common quote currency. Each split starts with fresh books for all selected symbols and must fit inside the capture. The model directory contains one `ppo.zip` and its training metadata. PPO backtests require the same tickers in the same order as training. Evaluation writes `summary.json`, `decisions.jsonl`, and `orders.csv`. Target weights follow the ticker order and append cash as the last entry.

The fill model uses delayed, immediate price-capped orders against displayed depth. Fees are a configurable flat rate charged in the quote currency. Buys reserve existing cash at submission, and inventory is valued at the latest usable midpoint. Review the execution settings before interpreting a backtest. Rule extraction, resting-order queue modeling, and the C++ live paper simulator are later milestones. The live simulator will require the same explicit ticker order as the backtested strategy.
