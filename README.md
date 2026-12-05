# DSRL — Deribit Spot RL

[Documentation](docs/index.md) · [Running guide](docs/running.md) · [Command reference](docs/command-reference.md)

DSRL studies portfolio construction and rebalancing on Deribit spot markets. It uses public historical and live market data. Orders, fills, and portfolio balances are simulated locally.

## Portfolio and signals

Track a universe of spot pairs and maintain balances in their underlying currencies, including the cash allocation. Use price and order-book features to decide which assets to hold, how much to hold, and when to rebalance. The first policy proposes target weights. The execution simulator translates the difference between current and target holdings into buy and sell orders, subject to available balances, minimum sizes, fees, and liquidity.

## Research plan

1. Keep Deribit spot instrument history in MongoDB. Capture order-book snapshots, deltas, and trades for replay and OHLCV aggregation.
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
dsrl capture --symbol BTC_USDT --symbol ETH_USDT --continuous
```

Use Ctrl-C to finish a continuous capture, or replace `--continuous` with `--seconds 3600` for a one-hour run. The recorder groups all selected tickers into this layout:

```text
data/captures/20261205-05-43/<run-id>/
  symbols.json
  quote.parquet
  trade.parquet
  hour=20261205-06/
    quote.parquet
    trade.parquet
```

The run folder uses the UTC start minute and the Unix start timestamp in nanoseconds. Capture prints the generated path at startup. The first hour's `quote.parquet` and `trade.parquet` sit directly under the run ID. Each later hour stores the same filenames inside a UTC `hour=YYYYMMDD-HH` folder. Quote files hold L2 snapshots, updates, and feed resets. Trade files hold trade prints. Both use Zstd-compressed Parquet. Readers use finalized quote/trade pairs. Ctrl-C or a completed timed run finalizes the current partial hour. Each rollover carries the latest order book and its original update time into the next quote file.

MongoDB stores one document per ticker in `dsrl.refdata`. The ticker is `_id`, the first complete snapshot is `init`, and later observations append only changed fields under UTC timestamp keys such as `2026-12-05T03:00:00_123456Z`. A revision has `set` for new or changed values and `unset` for removed fields. `checked_at` tracks the latest observation even when no revision is added.

`dsrl refdata` refreshes the full catalog once from Deribit and assembles it from MongoDB. Add `--output <file>` to export that snapshot. For a historical observation, use `dsrl refdata --as-of <UTC-timestamp> --output <file>`. This reads MongoDB without refreshing, skips symbols first observed after the cutoff, and applies only revisions at or before it. History starts with the first stored observation for each ticker.

Capture refreshes MongoDB refdata at startup and at each UTC hour boundary while the recorder runs. Each run keeps the market files and a `symbols.json` array of ticker names in capture order. Replay checks the requested tickers against that list when present and uses the run ID to fetch instrument metadata from MongoDB as of capture start. The backtest fingerprints the resolved metadata with the input files and configuration. Coinbase-routed instruments use the public Deribit book feed, with trade prints available for native books.

Pass the individual run directory as `--dataset` to training, backtesting, and candle export. Replay reads quotes, while OHLCV export reads trades. Older `date=/hour=` and single-file `events.parquet` datasets remain readable, and replay uses their saved `instruments.json` when available. For an experiment on an ongoing capture, set its end time within a finalized hour.

Copy `config.example.toml` and set UTC boundaries to match the recording. Pass each portfolio ticker with `--symbol` to both training and backtesting. You can select a subset of the captured tickers, using distinct base currencies and a common quote currency. Each split starts with fresh books for all selected symbols and must fit inside the capture. The model directory contains one `ppo.zip` and its training metadata. PPO backtests require the same tickers in the same order as training. Evaluation writes `summary.json`, `decisions.jsonl`, and `orders.csv`. Target weights follow the ticker order and append cash as the last entry.

The fill model uses delayed, immediate price-capped orders against displayed depth. Fees are a configurable flat rate charged in the quote currency. Buys reserve existing cash at submission, and inventory is valued at the latest usable midpoint. Review the execution settings before interpreting a backtest. Rule extraction, resting-order queue modeling, and the C++ live paper simulator are later milestones. The live simulator will require the same explicit ticker order as the backtested strategy.
