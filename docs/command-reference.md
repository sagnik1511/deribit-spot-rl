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
.venv/bin/dsrl capture --symbols BTC_USDT,ETH_USDT --seconds 60
```

| Option | Behavior |
| --- | --- |
| `--symbols TICKER,TICKER` | Comma-separated tickers in capture order. Use this flag or repeat `--symbol`. |
| `--symbol TICKER` | Repeat once per ticker when using separate flags. The recorder trims whitespace, uppercases names, and validates that each ticker is a unique, open Deribit spot instrument. |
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
| `--model DIR` | Both | A new directory for training. For a learned policy, the directory containing the saved checkpoint and training metadata. |
| `--timesteps N` | Train | Positive requested PPO timesteps, default 10,000. Training metadata reports the actual count, which can round up to a rollout boundary. |
| `--seed N` | Train | PPO seed, default 42. |
| `--policy NAME` | Backtest | Required. Choose `equal-weight`, `momentum`, `ppo`, `a2c`, `sac`, or `td3`. |
| `--split NAME` | Backtest | Required. Choose `train`, `validation`, or `test`. |
| `--output DIR` | Backtest | Required new directory for the reports. |
| `--latency-multiplier N` | Backtest | Positive multiplier, default 1. Effective latency is rounded to whole milliseconds and must remain below one decision interval. |
| `--fee-multiplier N` | Backtest | Positive multiplier, default 1. A base fee of zero stays zero when multiplied. |

## Model experiments

```sh
.venv/bin/dsrl experiment --config experiments/portfolio.example.toml --check
.venv/bin/dsrl experiment --config experiments/portfolio.example.toml
```

| Section | Settings |
| --- | --- |
| `[experiment]` | Finalized `dataset`, ordered `symbols`, and registered `alpha` key |
| `[splits]` | The four chronological boundaries in the recording |
| `[training]` | `episodes` or `timesteps`, plus `seed` |
| `[validation]`, `[test]` | The selected model and any baselines to run on each held-out split |
| `[model]` | Algorithm (`ppo`, `a2c`, `sac`, or `td3`), SB3 policy, device, and algorithm-specific options |
| `[execution]` | Portfolio and simulated execution parameters |
| `[artifacts]` | Output `directory`, `model_dir` within it, and checkpoint, metadata, decisions, and order formats |

Paths resolve relative to the TOML file. Current artifact formats are SB3 ZIP checkpoints, JSON metadata and summaries, JSONL decisions, and CSV orders.

Use `--stage train`, `--stage validation`, or `--stage test` with the same config to run one stage. The default `all` trains once and runs both holdouts. Standalone evaluation loads the saved checkpoint and checks the config, capture, reference data, ticker order, and alpha against its training metadata. Keep the same output directory when selecting a stage. Use `--output DIR` to start a separate run. Use `--seed N` to override `[training].seed` for a training run without editing the config. The effective seed is recorded in `model/training.json`.

`--check` validates split coverage without training or writing artifacts. Each holdout writes its own `comparison.json` and per-policy reports. An `all` run also writes a top-level `comparison.json`.

Training prints one line per completed episode with episode duration, total elapsed time, and net P&L. The training-only command ends with elapsed time, counts, and P&L from the final completed episode. The detailed episode summaries, including trades grouped by side and open positions, are saved in `model/episodes.jsonl`.

Individual training orders are streamed to `experiments/<exp_id>/logs/orders/train-<timestamp_ns>.jsonl` relative to the working directory. `<exp_id>` is the config filename stem by default and can be set with `[experiment].id`. Each row has the episode, step, fill quantity and status, prices, and fees in the native quote currency and converted with the configured rate. The converted price currency and P&L use USDT where a rate is available. `model/training.json` records the exact order log path.

Set `[training].episodes` instead of `timesteps` to train for an exact number of complete training-window replays. After each episode, the online candidate is evaluated deterministically on the validation window. The offline checkpoint is replaced only when the candidate produces strictly higher net validation P&L under the same simulation settings. The test window is evaluated separately with the selected offline checkpoint.

The best offline checkpoint is `model/<algorithm>.zip`, the latest candidate is `model/online.zip`, and `model/selection.jsonl` records every comparison and promotion. An optional `[training].offline_checkpoint` points to a previous model directory to seed both models. Otherwise the model starts with its initial weights. Warm starts require the same algorithm.

Set `[splits].end = "capture_end"` to value the held-out test through the last quote event in the finalized recording. The training and validation boundaries still come from their explicit timestamps.

The alpha key selects a model input and output format independently of the artifact files. `alpha-spot-portfolio-v1` specifies the current observation vector and portfolio-weight action. To add another format, register its Gymnasium spaces, observation encoder, and action-to-target conversion in `dsrl/alphas.py` under a new key.

Mixed-quote experiments can hold separate cash balances with the optional `[cash]` table. Set their initial shares in `[cash].allocations` and their fixed values in `[cash].rates`, expressed in `valuation_currency`. Fills and fees settle in each instrument's native quote currency. The rates value the portfolio and its aggregated performance, with no simulated conversion between balances. `alpha-spot-multi-quote-v1` adds the per-currency cash weights in alphabetical currency order to the observation.

To change algorithms, copy the [portfolio template](../experiments/portfolio.example.toml), set `[model].algorithm`, and use these options.

| Algorithm | Model options |
| --- | --- |
| PPO | `n_steps` and `batch_size` |
| A2C | `n_steps` for full-rollout updates |
| SAC or TD3 | `buffer_size`, `learning_starts`, and `batch_size` |

SAC and TD3 sample from their experience buffers after the warm-up threshold. TD3 adds Gaussian exploration noise during collection. Validation uses deterministic actions. Warm-start checkpoints restore model and optimizer state and start a fresh experience buffer.

## Saved-policy experiments

```sh
.venv/bin/dsrl experiment --config experiments/frozen.example.toml --check
.venv/bin/dsrl experiment --config experiments/frozen.example.toml
```

Paths in `[experiment]` resolve relative to the TOML file. Set `dataset` to a finalized recording, `model` to the directory with the algorithm checkpoint and `training.json`, `training_config` to the checkpoint's original TOML, and `output` to a new results directory. The `symbols` list must match the checkpoint's ticker order. The optional `policies` list defaults to the checkpoint's algorithm and can include `equal-weight` and `momentum`.

Set the timezone-aware inclusive `start` and exclusive `end` in `[window]`. The window must fit in the finalized data, contain a complete decision interval, and start when the selected books are usable. Optional `[execution]` keys use the same names and limits shown below. Omitted keys inherit the training configuration. Keep the original training TOML fixed and make evaluation changes in the experiment file.

`--check` shows finalized recording bounds, the proposed window, effective settings, and the number of decisions with usable quotes for each ticker. It writes no results. `--output DIR` can point a new run to a different directory. A completed run writes per-policy reports and a `comparison.json` with separate training and evaluation signatures.

## Training TOML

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

CLI symbols take precedence for a run using the direct train or backtest commands. Keep the same base config file and symbol order when evaluating a model checkpoint. Apply fee and latency sensitivity through the CLI multipliers while keeping that config fixed.
