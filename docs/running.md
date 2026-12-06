# Running DSRL

[Documentation](index.md) · [Command reference](command-reference.md) · [Data formats](data-formats.md)

## Installation and reference data

From a fresh checkout, create the environment and install the Stable-Baselines3 training extra. Run the remaining commands from the project root.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[ppo]'
.venv/bin/dsrl --help
```

New market captures and MongoDB-backed replay use the reference store. Use an existing MongoDB server or, with `mongod` installed, start a local instance with the commands below. [MongoDB configuration](command-reference.md#refdata)

```sh
mkdir -p data/mongodb/db
mongod --bind_ip 127.0.0.1 --port 27017 --dbpath data/mongodb/db \
  --logpath data/mongodb/mongod.log --logappend --wiredTigerCacheSizeGB 0.25 --fork
.venv/bin/dsrl refdata
```

To inspect the data in Compass, connect to `mongodb://127.0.0.1:27017`, open `dsrl.refdata`, and filter on `{"_id": "BTC_USDT"}`. If a refresh reports all symbols as unchanged, inspect `checked_at` at the document's top level. That field advances even when Deribit returns identical metadata.

## Record and inspect a capture

```sh
.venv/bin/dsrl capture --symbol BTC_USDT --symbol ETH_USDT --seconds 60
```

For a longer recording, increase `--seconds` or use `--continuous` and finish with Ctrl-C. The command prints the generated run path before subscribing. The first finalized quote and trade files live directly under the run ID. Completed later hours go into UTC hour folders. Use the run path from the command's `dataset` field for subsequent commands.

To inspect the finalized row counts, replace the example run ID with your run's path.

```sh
capture_dir='data/captures/YYYYMMDD-HH-MM/<run-id>'

.venv/bin/python - "$capture_dir" <<'PY'
from pathlib import Path
import sys

from pyarrow.parquet import ParquetFile
from dsrl.data import stream_files

for quote, trade in stream_files(Path(sys.argv[1])):
    for path in (quote, trade):
        print(path, ParquetFile(path).metadata.num_rows)
PY

mkdir -p runs
.venv/bin/dsrl candles --dataset "$capture_dir" --output runs/candles.parquet --minutes 1
```

Create the output parent directory before export. Short recordings can have valid quote data and zero trades. A capture with no trade prints cannot produce OHLCV.

## Query capture history with chDB

Install the optional dependency once. The importer reads finalized quote/trade Parquet pairs directly, preserving the raw capture for replay. It stores history in `data/chdb/market` by default.

```sh
.venv/bin/python -m pip install -e '.[chdb]'
.venv/bin/dsrl db-ingest --dataset "$capture_dir"
.venv/bin/dsrl db-query "SELECT symbol, count(), min(receive_time), max(receive_time) FROM market_quotes WHERE symbol != '' GROUP BY symbol ORDER BY symbol"
```

For a running capture, start `db-ingest --follow` in another terminal. It imports new finalized hours, including the final partial hour after the recorder closes it, and waits until Ctrl-C. Queries can run between imports. Reimporting an unchanged run skips existing partitions. The two tables are `market_quotes` and `market_trades`. Quote markers without an instrument use an empty symbol. Decimal prices and sizes retain their original text representation.

## Verify the pipeline on a synthetic recording

The `experiments/portfolio.example.toml` trains one small checkpoint and compares it with both baselines. The fixture includes its own instrument metadata.

```sh
.venv/bin/python -m tests.fixture --dataset data/demo --config data/demo-replay.toml
.venv/bin/dsrl experiment --config experiments/portfolio.example.toml --check
.venv/bin/dsrl experiment --config experiments/portfolio.example.toml
```

The comparison is in `runs/portfolio-demo/comparison.json`. Use the [experiment outputs guide](data-formats.md#experiment-outputs) to inspect the underlying decisions and fills.

## Evaluate a real capture

1. Copy `experiments/portfolio.example.toml` within `experiments/` and set the dataset and ordered symbols.
2. Set chronological training, validation, and test boundaries in `[splits]`. Each split needs at least one decision interval and usable books for all selected symbols at its start. Set the test end within finalized data or use `capture_end`.
3. Set the model in `[model]`, the training budget in `[training]`, and the execution assumptions in `[execution]`. Set a new results directory in `[artifacts]`. All config paths are relative to the TOML.
4. Run `dsrl experiment --config <file> --check` to verify coverage. Use the same command without `--check` to train and evaluate. To run the stages individually, add `--stage train`, `--stage validation`, or `--stage test`.

Use validation to assess the setup before opening the final test window. For latency or fee sensitivity on a fixed checkpoint, use the [backtest multipliers](command-reference.md#train-and-backtest).

## Evaluate a saved model on a new capture

The `experiments/frozen.example.toml` replays the demo checkpoint after the training example completes. For a different recording, copy the file and set its dataset, model directory, original training TOML, ordered symbols, and evaluation window.

```sh
.venv/bin/dsrl experiment --config experiments/frozen.example.toml --check
.venv/bin/dsrl experiment --config experiments/frozen.example.toml
```

The check reports recording bounds and quote coverage. Use a new output directory for each run. See the [saved-policy options](command-reference.md#saved-policy-experiments).

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| `ECONNREFUSED 127.0.0.1:27017` or a MongoDB refdata request error | Check that MongoDB is running at the configured URI. See the start command above. |
| `checked_at` advances without a dated revision | Deribit returned the same metadata. The last check still advances. |
| A symbol is rejected at capture startup | Use the exact Deribit spot instrument name and confirm its state is open in the current catalog. |
| A symbol has books but few or no trades | Check `book_only_tickers` in the capture summary. Coinbase-routed instruments use the Deribit book feed only. Native markets can also be quiet during a short recording. |
| `No finalized market data hours` | Pass the run ID directory and wait for rollover or end the capture cleanly. The reader skips unfinished or unpaired files. |
| `No book snapshot captured` | The timed run ended before receiving a snapshot for every selected ticker. Check symbol selection and feed connectivity. |
| `Every selected symbol needs a fresh book` | Choose a split boundary where each symbol has a valid, two-sided book within the configured age. |
| `No complete market recording covers` the split | Check that the recording begins by the split start and reaches its final valuation. Shorten the analysis window or collect more data. |
| MongoDB refdata is missing at capture start | Use the database with the original history. A catalog seeded after capture start cannot supply an earlier observation. |
| Model ticker or experiment signature mismatch | Match the checkpoint's ticker order, dataset, and original TOML bytes. Fee and latency multipliers are the supported evaluation overrides. |

## Preview the documentation

```sh
.venv/bin/python -m pip install -e '.[docs]'
.venv/bin/zensical serve
```

Open [the local documentation site](http://127.0.0.1:8501/). The address is set in `zensical.toml`.

## Development checks

```sh
.venv/bin/python -m unittest discover -s tests -v
```

For changes to data and replay, check the [test ownership map](architecture.md#verification-map) and run the synthetic example when the change affects training or evaluation.
