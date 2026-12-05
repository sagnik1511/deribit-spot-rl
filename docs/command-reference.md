# Command and configuration reference

[Documentation](index.md) · [Running guide](running.md) · [Outputs](data-formats.md#experiment-outputs)

Run examples from the repository root with the project virtual environment installed. `dsrl` and `python -m dsrl` use the same parser. Add `--help` to a command to see its installed flags.

## Refdata

```sh
.venv/bin/dsrl refdata [--as-of ISO_TIMESTAMP] [--output FILE]
```

| Option | Behavior |
| --- | --- |
| `refdata`, alias `reference` | Refreshes the full Deribit spot catalog and writes field-level changes to MongoDB. Standard output reports observation time, instrument count, and update counts. |
| `--as-of ISO_TIMESTAMP` | Reads MongoDB at a timezone-aware timestamp. Uses stored observations and rejects future timestamps. |
| `--output FILE` | Exports the reconstructed catalog as JSON to a new file. |

| Environment variable | Default |
| --- | --- |
| `DSRL_MONGO_URI` | `mongodb://127.0.0.1:27017` |
| `DSRL_MONGO_DATABASE` | `dsrl` |

The collection is named `refdata` in the selected database.

## Capture

```sh
.venv/bin/dsrl capture --symbol BTC_USDT --symbol ETH_USDT --seconds 60
```

| Option | Behavior |
| --- | --- |
| `--symbol TICKER` | Required and repeatable. The recorder trims whitespace, uppercases names, and validates that each ticker is a unique, open Deribit spot instrument. |
| `--output-root DIR` | Parent for generated runs. Defaults to `data/captures`. For this command only, `--dataset` is an alias for the output root. |
| `--seconds N` | Positive duration in seconds. Defaults to 60. |
| `--continuous` | Records until Ctrl-C. Choose either this flag or an explicit `--seconds`. |

The recorder prints the run path at startup. At finish it reports the dataset path, run ID, tickers, book-only tickers, finalized hour count, rollover refresh results, event and sequence-gap counts, interruption status, and any symbols missing their initial snapshot.

## Candles

```sh
.venv/bin/dsrl candles --dataset RUN_DIRECTORY --output candles.parquet --minutes 1
```

`--dataset` points to a specific capture run. `--output` must be a new file and its parent directory must exist. `--minutes` is a positive integer and defaults to 1. Export requires captured trade prints.

## Train and backtest

| Option | Commands | Behavior |
| --- | --- | --- |
| `--dataset DIR` | Both | A capture run or a supported legacy dataset. |
| `--config FILE` | Both | TOML with chronological boundaries and execution settings. |
| `--symbol TICKER` | Both | Required and repeatable, in portfolio order. |
| `--model DIR` | Both | A new directory for training. For `--policy ppo`, the directory containing the saved checkpoint and training metadata. |
| `--timesteps N` | Train | Positive requested PPO timesteps, default 10,000. Training metadata reports the actual count, which can round up to a rollout boundary. |
| `--seed N` | Train | PPO seed, default 42. |
| `--policy NAME` | Backtest | Required. Choose `equal-weight`, `momentum`, or `ppo`. |
| `--split NAME` | Backtest | Required. Choose `train`, `validation`, or `test`. |
| `--output DIR` | Backtest | Required new directory for the reports. |
| `--latency-multiplier N` | Backtest | Positive multiplier, default 1. Effective latency is rounded to whole milliseconds and must remain below one decision interval. |
| `--fee-multiplier N` | Backtest | Positive multiplier, default 1. A base fee of zero stays zero when multiplied. |

## Experiment TOML

Set the boundaries to the timestamps in the actual recording. The values in [config.example.toml](../config.example.toml) are examples. All four boundaries and the execution fields below are required in current experiment configs.

| Field in `[splits]` | Meaning |
| --- | --- |
| `start` | Training window starts here. |
| `validation` | Training ends here and validation starts. |
| `test` | Validation ends here and the held-out test starts. |
| `end` | Exclusive test end. |

Use strictly increasing ISO timestamps with `Z` or an explicit offset. Each split runs whole decision intervals within its boundary.

| Field in `[execution]` | Example | Meaning |
| --- | ---: | --- |
| `initial_cash` | `"10000"` | Finite positive starting quote-currency balance for each evaluation or episode. |
| `decision_ms` | 60000 | Decision interval in milliseconds. |
| `latency_ms` | 100 | Simulated order delay. Must be at least zero and less than `decision_ms`. |
| `stale_ms` | 5000 | Positive maximum age of a usable quote. |
| `depth` | 20 | Positive count of levels retained per side for features and fills. |
| `max_weight` | 0.60 | Per-asset target cap in the interval `(0, 1]`. |
| `deadband` | 0.01 | Allocation changes at or below this fraction are skipped. Valid range is `[0, 1)`. |
| `limit_bps` | `"10"` | Allowed adverse price offset, from 0 to less than 10,000 bps. |
| `fee_bps` | `"10"` | Flat simulated rate charged on filled notional. The effective rate must be at least 0 and less than 100%. Set it for the experiment's execution assumptions. |

CLI symbols take precedence for a run. Keep the same base config file and symbol order when evaluating a PPO checkpoint. Apply fee and latency sensitivity through the CLI multipliers while keeping that config fixed.
