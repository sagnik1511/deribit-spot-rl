# DSRL — Deribit Spot RL

DSRL studies portfolio construction and rebalancing on Deribit spot markets. It records the public feed, replays order books, and compares learned policies with equal-weight and momentum baselines. Orders, fills, and portfolio balances are simulated locally.

- **Market data** — Capture order-book updates and trade prints in separate hourly Parquet files. MongoDB stores point-in-time instrument metadata. Optional chDB ingestion supports historical SQL queries.
- **Simulation** — Replay recorded books in receive-time order with configurable latency, depth, fees, and settlement balances.
- **Experiments** — Select PPO, A2C, SAC, or TD3 and set training, validation, and test windows in one TOML file. Episode-based training keeps a frozen checkpoint and promotes the latest candidate when its validation P&L improves.

See the [paper-only execution rules](docs/paper-only.md).

## Quick start

Use Python 3.11 or later. The `ppo` extra installs Stable-Baselines3 and supports all four algorithms.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[ppo]'
```

Run this from the repository root on a fresh checkout. The synthetic fixture includes instrument metadata, so this example runs without MongoDB.

```sh
.venv/bin/python -m tests.fixture --dataset data/demo --config data/demo-replay.toml
.venv/bin/dsrl experiment --config experiments/portfolio.example.toml
```

The demo writes checkpoints and per-policy reports to `runs/portfolio-demo/`. The comparison is in `runs/portfolio-demo/comparison.json`.

## Record live public data

Start a local MongoDB instance and use the [running guide](docs/running.md#installation-and-reference-data) to configure the connection.

```sh
.venv/bin/dsrl capture --symbols BTC_USDT,ETH_USDT --seconds 3600
```

The recorder prints the capture directory and refreshes the Deribit spot catalog at startup and on UTC hour boundaries. Copy the [portfolio experiment example](experiments/portfolio.example.toml) to a local TOML file in `experiments/`, then set its dataset, ordered symbols, and split boundaries to match your capture. Use `dsrl experiment --check` with that config to verify data coverage.

## Documentation

- [Experiment parameters](docs/parameters.md), [running guide](docs/running.md), and [command reference](docs/command-reference.md)
- [Architecture](docs/architecture.md), [data formats](docs/data-formats.md), and [replay and policies](docs/replay-and-policy.md)
- [Research plan](plan.md) and [MIT license](LICENSE)

Run the test suite with `.venv/bin/python -m unittest discover -s tests -v`.
