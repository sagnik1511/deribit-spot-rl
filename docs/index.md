# DSRL documentation

DSRL records public Deribit spot market data, replays the order books, and evaluates a long-only portfolio. PPO, A2C, SAC, and TD3 share the simulator with two rule-based baselines. All orders, fills, currency balances, and P&L stay local.

## Start here

| If you want to… | Read |
| --- | --- |
| Check the order-routing boundary | [Paper-only execution](paper-only.md) |
| Record a market, use MongoDB, or run a first backtest | [Running DSRL](running.md) |
| Evaluate a saved checkpoint on a new recording | [Saved model experiments](running.md#evaluate-a-saved-model-on-a-new-capture) |
| Understand the current model, replay, and portfolio settings | [Experiment parameters](parameters.md) |
| Look up a command, flag, or TOML field | [Command and configuration reference](command-reference.md) |
| See where the code lives and how the modules fit | [Architecture and package layout](architecture.md) |
| Inspect Parquet, MongoDB revisions, or run outputs | [Data formats and stored artifacts](data-formats.md) |
| Follow a decision from book data through a model to a fill | [Replay, portfolio, and policy](replay-and-policy.md) |
| Diagnose a stopped feed, invalid split, or checkpoint mismatch | [Troubleshooting](running.md#troubleshooting) |

The current workflow covers reference data, recording, candle export, SQL history, and offline experiments. Policy explanation, resting-order queue simulation, and the C++ live paper simulator are planned in `plan.md`.
