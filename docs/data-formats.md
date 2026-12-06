# Data formats and stored artifacts

[Documentation](index.md) · [Architecture](architecture.md) · [Running guide](running.md)

## Capture layout

```text
data/captures/
└── YYYYMMDD-HH-MM/
    └── <run-id>/
        ├── symbols.json
        ├── quote.parquet
        ├── trade.parquet
        └── hour=YYYYMMDD-HH/
            ├── quote.parquet
            └── trade.parquet
```

The UTC minute and numeric Unix-nanosecond run ID are assigned at capture start. The root pair holds the first hour, which can be partial. Each later hour uses its own UTC hour folder within the same run. Pass the run ID directory as the dataset.

`symbols.json` contains a JSON array such as `["BTC_USDT", "ETH_USDT"]`. The recorder writes one list per run in capture order. Replay uses it to check the requested ticker names and still follows the order supplied in its command. MongoDB supplies instrument metadata. Recordings without a symbol list remain readable.

The writer uses Zstd-compressed Parquet and batches rows. It writes an active hour to `.partial` files, finalizes the trade file first, and then finalizes the quote file. Readers discover complete pairs. A completed timed capture or Ctrl-C finalizes the last partial hour. An abrupt exit can leave incomplete files on disk.

Existing capture formats remain readable. These include the older `quote/<hour>.parquet` and `trade/<hour>.parquet` directories, the former `date=…/hour=…` quote/trade pairs, and a single mixed `events.parquet`. For datasets with an archived `instruments.json`, replay uses that file for metadata.

## Quote stream

The v2 Parquet schema identifies this stream as `quotes`. A row represents an exchange snapshot, an incremental update, or a recorder marker.

| Field | Type | Meaning |
| --- | --- | --- |
| `kind` | String | `snapshot`, `change`, `reset`, or `end`. |
| `symbol` | String | Deribit instrument name for book data. |
| `receive_ns` | Int64 | Local Unix receive time in nanoseconds. |
| `exchange_ms` | Int64 | Deribit event time in Unix milliseconds when available. |
| `change_id`, `previous_id` | Int64 | Current sequence ID and predecessor for incremental updates. |
| `bids`, `asks` | List of structs | Each level has `action`, `price`, and `size` as strings. |
| `book_updated_ns` | Int64 | Original receive time for a book copied into a rollover snapshot. |

A snapshot replaces both sides of a book. A delta sets the size at a price level. A `delete` action or zero size removes the level. A reset invalidates books across the connection. An end marker records the close of a segment. Market-specific fields can be null on markers.

A rollover copies the latest sequenced book into the next hour as a snapshot. Its `receive_ns` places it at the boundary. Its `book_updated_ns` preserves the actual age so stale quotes stay stale.

## Trade stream and OHLCV

The v2 Parquet schema identifies this stream as `trades`. Each row holds one trade print.

| Field | Type | Meaning |
| --- | --- | --- |
| `kind`, `symbol` | String | `trade` and its Deribit instrument name. |
| `receive_ns`, `exchange_ms` | Int64 | Recorder receive time and exchange trade time, in their respective units above. |
| `price`, `size` | String | Exchange price and amount stored as decimal strings. |
| `direction` | String | Buy or sell direction from Deribit. |
| `trade_id` | String | Exchange trade ID. |
| `trade_sequence` | Int64 | Exchange trade sequence when supplied. |

Candle export groups printed trades by symbol and the exchange-clock window. It deduplicates `(symbol, trade_id)` and uses the trade sequence to order equal exchange timestamps when supplied. It emits `start_ms`, `symbol`, `trades`, and decimal strings for `open`, `high`, `low`, `close`, and `volume`. Output contains only windows with trades.

## MongoDB reference history

The default collection is `dsrl.refdata`. There is one document per ticker. The following shortened example illustrates the shape.

```json
{
  "_id": "BTC_USDT",
  "init_at": "2026-12-05T05:00:00_000000Z",
  "checked_at": "2026-12-05T06:00:00_000000Z",
  "init": {"instrument_name": "BTC_USDT", "kind": "spot", "tick_size": 1},
  "2026-12-05T06:00:00_000000Z": {"set": {"tick_size": 0.5}}
}
```

- `init` is the first complete catalog entry for that symbol. Times are UTC observations of Deribit's catalog. Revision keys use an underscore before the microseconds so the timestamp can be set as a MongoDB field path.
- A revision applies `set` for new or updated fields and `unset` for removed field names. The comparison operates on top-level instrument fields.
- An unchanged observation advances `checked_at` without creating a revision. The writer guards its update with the previous `checked_at` and retries on a concurrent change. Older observations are ignored.
- An as-of read selects symbols first seen at or before the cutoff and applies revisions in timestamp order up to that cutoff. Reads earlier than a symbol's first observation omit it.
- A current refresh assembles the symbols returned by the latest Deribit catalog fetch. MongoDB retains previously observed symbols and revisions for historical lookup.

For current capture runs, replay reconstructs only the requested tickers from MongoDB at the start time encoded by the run ID. That lookup uses the stored history. It can reproduce an older capture while the corresponding metadata observations remain available.

## Experiment outputs

| Artifact | Contents |
| --- | --- |
| `<model>/<algorithm>.zip` | The selected Stable-Baselines3 checkpoint. |
| `<model>/online.zip` | The last candidate checkpoint from episode-based training. |
| `<model>/selection.jsonl` | Validation comparisons and promotions from episode-based training. |
| `<model>/training.json` | Experiment signature, ordered tickers, seed, episode length, requested and completed episodes, and interruption status. |
| `<output>/decisions.jsonl` | One row per decision with `decision_ns`, `valuation_ns`, observation vector, target weights, holdings, cash, marked portfolio value, and reward. Target weights are null after equal-weight's single rebalance. |
| `<output>/orders.csv` | One row per simulated order with symbol, side, decision and arrival times, requested and filled quantities, limit, VWAP, notional, fee, and status. VWAP is empty when the order receives no fill. |
| `<output>/summary.json` | Policy, ticker order, split, signature, interval count, effective fees and latency, and performance and fill metrics. |

Join the decision and order logs by `decision_ns`. Several order rows can share one decision. A step can also have zero submitted orders.

The experiment signature combines SHA-256 digests of market data, reference metadata, and TOML bytes. For hourly captures, the market-data digest includes both finalized streams through the configured end hour. A new run hashes the selected MongoDB records in ticker order. Legacy datasets hash the original reference JSON bytes. Checkpoint evaluation checks this signature and the original ticker order before loading the model.

## Loading and memory

Parquet readers consume batches. Replay builds the selected split's decision intervals in memory before running the policy. Backtest reports are written at the end from the collected decisions and orders. Candle export tracks seen trade IDs and accumulates the bars before writing the output file.
