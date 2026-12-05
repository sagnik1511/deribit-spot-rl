# Running DSRL

[Documentation](index.md) · [Command reference](command-reference.md) · [Data formats](data-formats.md)

## Installation and reference data

From a fresh checkout, create the environment and install the PPO extra. Run the remaining commands from the project root.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[ppo]'
.venv/bin/dsrl --help
```

New market captures and MongoDB-backed replay use the local reference store. Start the project's MongoDB installation if it is stopped, or point DSRL at an existing server with the documented environment variables. The local install keeps its database under `data/mongodb/db`. [MongoDB configuration](command-reference.md#refdata)

```sh
data/mongodb/mongod --bind_ip 127.0.0.1 --port 27017 --dbpath data/mongodb/db \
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
capture_dir='data/captures/20261205-05-43/1796449403599059000'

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

## Verify the pipeline on a synthetic recording

This example runs from a Bash or Zsh shell. It creates an isolated fixture and trains one small PPO checkpoint. The fixture includes its own metadata, so the example works offline.

```sh
mkdir -p runs
demo_dir=$(mktemp -d ./runs/docs-smoke.XXXXXX)
demo_symbols=(--symbol AAA_USDC --symbol BBB_USDC)

.venv/bin/python -m tests.fixture --dataset "$demo_dir/data" --config "$demo_dir/experiment.toml"

.venv/bin/dsrl train "${demo_symbols[@]}" --dataset "$demo_dir/data" \
  --config "$demo_dir/experiment.toml" --model "$demo_dir/model" --timesteps 256

.venv/bin/dsrl backtest "${demo_symbols[@]}" --dataset "$demo_dir/data" \
  --config "$demo_dir/experiment.toml" --policy ppo --model "$demo_dir/model" \
  --split validation --output "$demo_dir/validation-ppo"

.venv/bin/dsrl backtest "${demo_symbols[@]}" --dataset "$demo_dir/data" \
  --config "$demo_dir/experiment.toml" --policy ppo --model "$demo_dir/model" \
  --split test --output "$demo_dir/test-ppo"

for policy in equal-weight momentum; do
  .venv/bin/dsrl backtest "${demo_symbols[@]}" --dataset "$demo_dir/data" \
    --config "$demo_dir/experiment.toml" --policy "$policy" \
    --split test --output "$demo_dir/test-$policy"
done
```

Compare the three test `summary.json` files. To inspect an individual action, join the relevant `decisions.jsonl` row to `orders.csv` on `decision_ns`. [Experiment outputs](data-formats.md#experiment-outputs)

## Evaluate a real capture

1. Choose a capture that spans separate training, validation, and test windows. Each needs at least one full decision interval. Set the experiment end within finalized data.
2. Copy [config.example.toml](../config.example.toml) and replace the four boundaries with timezone-aware timestamps from the recording. Put the start of every split at a time with usable books for all selected tickers.
3. Set the execution assumptions, including starting cash, decision cadence, latency, order-book freshness, fee rate, and depth. Enter the same ordered list of tickers for training and evaluation.
4. Train one checkpoint. Use validation to assess the setup before viewing the held-out test. Evaluate PPO and both baselines with the same test window and fill assumptions.
5. Use a new output directory per evaluation. For cost or latency sensitivity, keep the checkpoint and base TOML fixed and pass the corresponding backtest multiplier.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| `ECONNREFUSED 127.0.0.1:27017` or a MongoDB refdata request error | Check that MongoDB is running at the configured URI. For the project-local installation, use the start command above. |
| `checked_at` advances without a dated revision | Deribit returned the same metadata. The last check still advances. |
| A symbol is rejected at capture startup | Use the exact Deribit spot instrument name and confirm its state is open in the current catalog. |
| A symbol has books but few or no trades | Check `book_only_tickers` in the capture summary. Coinbase-routed instruments use the Deribit book feed only. Native markets can also be quiet during a short recording. |
| `No finalized market data hours` | Pass the run ID directory and wait for rollover or end the capture cleanly. The reader skips unfinished or unpaired files. |
| `No book snapshot captured` | The timed run ended before receiving a snapshot for every selected ticker. Check symbol selection and feed connectivity. |
| `Every selected symbol needs a fresh book` | Choose a split boundary where each symbol has a valid, two-sided book within the configured age. |
| `No complete market recording covers` the split | Check that the recording begins by the split start and reaches its final valuation. Shorten the analysis window or collect more data. |
| MongoDB refdata is missing at capture start | Use the database with the original history. A catalog seeded after capture start cannot supply an earlier observation. |
| PPO ticker or experiment signature mismatch | Match the checkpoint's ticker order, dataset, and original TOML bytes. Fee and latency multipliers are the supported evaluation overrides. |

## Development checks

```sh
.venv/bin/python -m unittest discover -s tests -v
```

For changes to data and replay, check the [test ownership map](architecture.md#verification-map) and run the synthetic example when the change affects training or evaluation.
