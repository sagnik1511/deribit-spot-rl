# DSRL v1 plan

DSRL studies portfolio construction and rebalancing on Deribit spot markets. It uses the public feed and local paper portfolios. Every order, fill and balance is simulated.

## 1. Instrument universe and capture

- Audit the existing history by instrument, date, timestamp type, feed resolution and gaps before selecting the research window.
- Fetch the full spot catalog with `public/get_instruments` using `currency=any` and `kind=spot`. Store one MongoDB document per ticker with the initial metadata and subsequent field changes keyed by UTC observation time. Refresh at recorder warm-up and each UTC hour boundary while recording. As-of reads reconstruct only revisions at or before their cutoff.
- Require explicit tickers at capture time and record their names in `symbols.json`. Use the run's nanosecond start timestamp to read their point-in-time metadata from MongoDB during replay.
- Capture initial snapshots, incremental book changes and trades. Retain exchange and receive timestamps, book sequence numbers and reconnect markers. Suppress fills on books with gaps until a new snapshot restores them.
- Store each capture under `data/captures/YYYYMMDD-HH-MM/<run-id>/` in UTC. Store the first hour as `quote.parquet` and `trade.parquet` and repeat those filenames in a UTC hour folder at each rollover. Compress both files with Zstd. Seed each new quote file with the latest book state and preserve its original update time. Keep trades available for OHLCV aggregation. Benchmark any alternative on the same recording using bytes per event, write throughput and replay speed.

## 2. Deterministic portfolio replay

- Replay only information available by each decision time. Maintain cash and individual currency balances. Calculate the orders needed to move toward target weights.
- Simulate immediate marketable limit orders with a configurable delay and price cap. Walk available depth, apply fees and lot sizes, and record partial fills, rejections and cash constraints. Add resting orders after developing a queue and fill model.
- Run equal-weight buy-and-hold and a momentum allocation against the same feed, fill model and starting cash. Check hand-calculated balances and verify that repeated replay produces the same order, fill and equity logs.
- Use one-minute portfolio decisions as a starting assumption. The replay still applies market events between decisions for execution and valuation.

## 3. One PPO model

- Define a chronological training, validation and test split before fitting. PPO interacts with the training replay. Select settings on validation and freeze one checkpoint and its feature definitions for the test period.
- Require an explicit ordered ticker list for training and backtesting. Choose from the capture and use a common quote currency for the portfolio. Store the order with the checkpoint and check it on every evaluation.
- Use trailing returns, volatility, spread, book depth or imbalance, current weights and cash. PPO outputs target allocations, including cash, with long-only balance and concentration constraints.
- Reward the change in log portfolio value after fees and execution costs. Evaluate the frozen checkpoint and the two baselines on the same held-out window. Reuse the checkpoint for latency and fee sensitivity scenarios.
- Save the resolved settings, dataset fingerprint, decisions, order and fill logs, and net return, maximum drawdown, turnover and fill statistics.

## 4. Explainability and C++ live paper simulation

- Record inputs, target weights and market outcomes. Extract a shallow tree or explicit rules from training and validation decisions. Freeze the rules before testing and compare both policy agreement and economic performance.
- Port the rules to C++ and check decision and fill parity on a shared recording. Require an explicit symbol list for the live simulator and check it against the backtested strategy's ticker order before subscribing to live public data. Measure p50 and p99 receive-to-decision latency separately from the arrival cadence of the feed.
- Keep a paper P&L and exposure report. Track stale books, skipped decisions and the gap between the quoted and simulated execution prices.

## First implementation milestone

Demonstrate the complete Python path from recorded book events to reproducible balances and a baseline report. Use the same replay for training and evaluating one PPO checkpoint. Validate on controlled data, then repeat with the selected real research history before interpreting performance.

[Deribit spot reference](https://docs.deribit.com/api-reference/market-data/public-get_instruments) · [Deribit order-book feed](https://docs.deribit.com/subscriptions/orderbook/bookinstrument_nameinterval) · [PPO paper](https://arxiv.org/abs/1707.06347)
