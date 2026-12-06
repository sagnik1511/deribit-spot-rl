# Experiment parameters

Each training episode starts with the configured cash and replays the training window in chronological order. At the end of the episode, DSRL scores the candidate on validation. It replaces the offline checkpoint when validation P&L improves.

## Current BTC/AAVE/SOL experiments

These values describe the local December 5 experiments. The repository template uses a smaller synthetic recording.

| Setting | Current value | Effect |
| --- | --- | --- |
| `[experiment].symbols` | BTC_USDT, AAVE_USDC, SOL_USDC | Symbol order fixes the observation and allocation order. |
| `[experiment].alpha` | alpha-spot-multi-quote-v1 | Six order-book features per asset, three asset weights, and two cash weights. |
| `[splits].start` | 07:45 UTC | Start each training episode here. |
| `[splits].validation` | 07:55 UTC | End training episodes and start validation here. |
| `[splits].test` | 08:00 UTC | End validation and start the held-out test here. |
| `[splits].end` | capture_end in the online, A2C, SAC, and TD3 configs | Value the test through the last finalized quote. The fixed-end PPO variants use 08:05 UTC. |
| `[training].episodes` | 20 in the standard configs, 1,000 in the separate long-run PPO config | Number of full passes through training. The 10-minute window gives 600 decisions per episode. |
| `[training].seed` | 42 | Controls training randomness. Use `--seed` to override it for a run. |
| `[validation].policies` and `[test].policies` | Selected model, equal-weight, and momentum | Comparison policies for each held-out window. |

### Execution and balances

| Key | Current value | Effect |
| --- | --- | --- |
| `initial_cash` | 10,000 USDC equivalent | Starting value for every episode or held-out replay. |
| `decision_ms` | 1,000 | One allocation decision per second. |
| `latency_ms` | 100 | Delay from decision to simulated fill attempt. |
| `stale_ms` | 60,000 | Maximum age of a usable book. The same quote may span several decisions. |
| `depth` | 20 | Book levels retained per side for features and fills. |
| `max_weight` | 0.60 | Maximum target weight per asset. |
| `deadband` | 0.01 | Skip changes at or below one percentage point of portfolio equity. |
| `limit_bps` | 10 | Maximum adverse price movement from the quote used at decision time. |
| `fee_bps` | 0 | Flat simulated fee per fill in the current configs. |
| `[cash].valuation_currency` | USDC | Currency for combined portfolio valuation. |
| `[cash].rates` | USDC = 1, USDT = 1 | Fixed valuation assumption. Fills settle separately in their quoted currency. |
| `[cash].allocations` | USDC = 0.666667, USDT = 0.333333 | Initial share of equity assigned to each cash balance. |

### Model settings

All four algorithms use Stable-Baselines3 `MlpPolicy` on CPU. They emit an allocation score for each asset and cash. The alpha converts those scores into capped target weights.

| `[model].algorithm` | Current settings | Meaning |
| --- | --- | --- |
| `ppo` | `n_steps = 256` for the online and PPO256 configs, 128 for the original PPO variant. `batch_size = 64`. | Collects up to one rollout of decisions before an update and trains on minibatches of 64. Short final rollouts let training end at the episode boundary. |
| `a2c` | `n_steps = 256` | Uses the entire rollout for each update. |
| `sac` | `batch_size = 64`, `buffer_size = 100000`, `learning_starts = 256` | Samples transitions from an experience buffer after initial collection. |
| `td3` | Same buffer settings as SAC | Adds Gaussian action exploration during training. Evaluation uses deterministic actions. |

## Change a run

- **Change the number of repeats** through `[training].episodes`.
- **Shorten each episode** by moving `[splits].validation` earlier and keeping enough data in both held-out windows. Press **Ctrl-C** to stop a running experiment. DSRL retains the last saved checkpoints and any orders already logged.
- **Continue from selected weights** with `[training].offline_checkpoint`, pointing to a model directory with the same algorithm, alpha, symbol order, and cadence.
- **Select stages** with `--stage train`, `--stage validation`, or `--stage test`. Omit the flag to run all three. Add `--check` to review settings and quote coverage before running.
- **Place artifacts** with `[artifacts].directory`, `[artifacts].model_dir`, or `--output`. The offline checkpoint is `model/<algorithm>.zip`. The latest candidate is `model/online.zip`. Episode summaries and checkpoint comparisons are in `episodes.jsonl` and `selection.jsonl`. Individual training orders go under `experiments/<exp_id>/logs/orders/`. The experiment ID defaults to the TOML filename stem.

See the [command reference](command-reference.md#model-experiments) for the TOML layout and the [replay guide](replay-and-policy.md) for how observations, orders, and fills connect.
