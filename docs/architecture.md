# Architecture and package layout

[Documentation](index.md) · [Running guide](running.md) · [Stored artifacts](data-formats.md)

## Runtime boundaries

```mermaid
flowchart TD
    R["Deribit spot instrument endpoint"] --> M["MongoDB ticker history"]
    W["Deribit public WebSocket"] --> C["Recorder"]
    M -->|Current metadata at warm-up| C
    C --> Q["Hourly quote Parquet"]
    C --> T["Hourly trade Parquet"]
    T --> O["OHLCV export"]
    Q --> B["Chronological order-book replay"]
    M -->|As of the capture run ID| B
    B --> E["Decision, order arrival, and closing snapshots"]
    E --> L["Portfolio and fill simulator"]
    L -->|Market features and current weights| P["Learned or rule-based policy"]
    P -->|Target portfolio weights| L
    L --> A["Decision log, order log, metrics"]
```

A capture accepts an explicit ticker list and gets current metadata from MongoDB before opening the feed. The capture folder holds market events and the selected ticker names. MongoDB holds instrument history. Replay checks its requested tickers against the saved list when available, resolves the metadata as of the run's start timestamp, and reads finalized quote files. Candle export uses the recorded trades and works without MongoDB.

During training, `PortfolioEnv` feeds replay observations and rewards to Stable-Baselines3. During evaluation, the CLI applies deterministic predictions from the frozen checkpoint or calls a baseline. Both paths use the same order sizing, fill, fee, and balance logic in `Portfolio`.

## Source map

| Module | Owns |
| --- | --- |
| [`dsrl/cli.py`](../dsrl/cli.py) | Command parsing, experiment signatures, training and evaluation orchestration, and report files. |
| [`dsrl/refdata.py`](../dsrl/refdata.py) | Public Deribit instrument discovery, ticker normalization, capture selection, and portfolio pair constraints. |
| [`dsrl/refdata_store.py`](../dsrl/refdata_store.py) | MongoDB connection, field-level revisions, and point-in-time reconstruction. |
| [`dsrl/data.py`](../dsrl/data.py) | Feed subscriptions, normalization, reconnects, hourly rollover, Parquet schemas and readers, and capture paths. |
| [`dsrl/orderbook.py`](../dsrl/orderbook.py) | Shared sequence-aware book reconstruction, price levels, freshness checks, and rollover snapshots. |
| [`dsrl/candles.py`](../dsrl/candles.py) | Trade deduplication and exchange-clock OHLCV aggregation. |
| [`dsrl/replay.py`](../dsrl/replay.py) | TOML settings, instrument rules, chronological replay, snapshots, and market features. |
| [`dsrl/portfolio.py`](../dsrl/portfolio.py) | Target weights, order sizing, simulated execution, ledger, reward, baselines, and metrics. |
| [`dsrl/learning.py`](../dsrl/learning.py) | Gymnasium environment and Stable-Baselines3 training entry points. |
| [`dsrl/__main__.py`](../dsrl/__main__.py) | Dispatches `python -m dsrl` to the same parser as the installed CLI. |

## Clock and symbol contracts

- `receive_ns` is the recorder's local Unix timestamp in nanoseconds. Capture partitions and replay ordering use this clock. Equal receive timestamps retain file order within each stream.
- `exchange_ms` is the exchange timestamp in Unix milliseconds. Candle windows use this clock.
- The UTC minute and run ID come from capture start. Replay reads MongoDB at that time, rounded down to MongoDB's refdata key precision of microseconds. The hourly refreshes preserve history for later queries.
- The requested symbol order sets the order of feature blocks and position weights. Model evaluation enforces the same order saved during training.
- Capture can record pairs across quote currencies. Portfolio replay requires distinct base currencies and a constant price tick per instrument. Mixed-quote portfolios require separate balances and fixed valuation rates in the experiment's `[cash]` table.

## Verification map

| Change | Relevant tests |
| --- | --- |
| Capture naming, rollover state, partial publication, or older formats | [Hourly capture tests](../tests/test_hourly_capture.py) |
| Catalog selection, routing, or replay symbol order | [Refdata tests](../tests/test_refdata.py) |
| MongoDB revision updates or as-of reads | [Refdata store tests](../tests/test_refdata_store.py) |
| Causal execution, stale books, accounting, or candle output | [Replay tests](../tests/test_replay.py) |

The test suite uses controlled recordings and mocked reference data. It can run without a public feed or a MongoDB process. The [synthetic smoke run](running.md#verify-the-pipeline-on-a-synthetic-recording) also trains and evaluates one checkpoint.
