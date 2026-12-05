# Replay, portfolio, and policy

[Documentation](index.md) · [Architecture](architecture.md) · [Experiment outputs](data-formats.md#experiment-outputs)

## One decision interval

`MarketStream` consumes market events in recorded receive order and reconstructs a book per selected ticker. Each `Interval` holds three snapshots.

| Snapshot | When | How it is used |
| --- | --- | --- |
| Decision | `t` | The policy sees features computed from data received by this time and the portfolio's current weights. The simulator sizes and prices the proposed orders. |
| Execution | `t + latency_ms` | Submitted orders are matched against displayed bids or asks available at simulated arrival. |
| Close | Next decision time, capped just before the split end | Revalues the updated portfolio and supplies the step reward. |

Each split runs from its configured start and begins with its own cash-only portfolio. Replay can use up to five pre-split snapshots for features, bounded by the experiment start. It requires a fresh book for every selected symbol at the split's first decision. It rejects a split without a complete interval or a recording that ends before its last required valuation.

### Book validity

Before the first snapshot or after a sequence gap, the book is unavailable for trading. A reconnect resets all books on that connection. A valid snapshot restores the symbol. An empty side, locked or crossed book, or quote older than `stale_ms` also leaves the symbol unavailable for the current snapshot. The ledger can still mark a held asset using the most recent midpoint computed from a valid two-sided book. The limits on quote age apply to trading, so retained marks can leave reported equity temporarily flat.

## Policy inputs and outputs

The observation contains six market features for each ticker, in the order passed with `--symbol`. Current weights for those tickers and cash follow the market features. With two tickers there are 15 inputs.

| Per-ticker feature order | Value |
| --- | --- |
| 1. Last return | Most recent midpoint log return, multiplied by 100. |
| 2. Trailing return | Sum of up to five midpoint log returns, multiplied by 100. |
| 3. Volatility | Population standard deviation of those returns, multiplied by 100. |
| 4. Spread | Bid–ask spread divided by midpoint, multiplied by 100. |
| 5. Depth imbalance | Bid depth minus ask depth, divided by their sum over the retained levels. |
| 6. Book usable | 1 if the book can be used and 0 otherwise. |

Market features use float32 and are clipped to `[-10, 10]`. Missing return inputs contribute zero. An unavailable book supplies zero spread, zero imbalance, and a zero usable indicator.

PPO emits one score for each ticker and one for cash. DSRL multiplies the scores by four, applies softmax, caps the asset weights at `max_weight`, and assigns the remainder to cash. The resulting action is a portfolio target. The simulator determines which orders follow from the difference between current and target holdings.

## Order sizing and fills

1. Compute the target value as current equity times target weight. Compare it with the current asset value at midpoint. Skip a change at or below the allocation deadband.
2. Convert the difference to a quantity and round down to the instrument's size increment. Discard quantities below the minimum trade size. Prevent a sell from exceeding holdings.
3. Set the buy limit from the best ask plus `limit_bps`, rounded down to a valid tick. Set the sell limit from the best bid minus the offset, rounded up to a valid tick.
4. Reserve existing cash for buy orders at their limit prices, including fees. If the total exceeds available cash, scale all buy quantities and round them down again. A sell in the same decision does not fund those buy orders.
5. At arrival, walk the displayed ask levels for buys or bid levels for sells. Fill only levels within the price limit and retained depth. The remainder expires at that decision.
6. Apply the filled quantity and the configured fee to balances. Buys pay notional plus fees. Sells credit notional less fees.

| Recorded order status | Meaning |
| --- | --- |
| `filled` | The full requested amount executed. |
| `partial` | Some amount executed before the price limit or retained depth was exhausted. |
| `no_cross` | The arrival book was usable, but no available price met the limit. |
| `stale_or_invalid_book` | There was no usable book at arrival. |

A symbol can also be skipped at decision time because of quote validity, the deadband, the minimum order size, or available cash. These skips occur before an order is submitted, so the order log contains only attempts. Fills use the recorded book as a fixed input and assume the simulated orders leave subsequent market depth unchanged.

## Equity, reward, and evaluation

`equity = quote cash + Σ(asset quantity × midpoint)`

`reward = log(closing equity / decision equity)`

The closing valuation includes simulated execution and fees. `net_return` compares ending marked equity with starting cash. `max_drawdown` uses the observed equity peaks from the initial and closing valuations. `turnover_vs_initial` divides filled notional by starting value. `any_fill_rate` includes partial fills and is null when no orders are submitted. Ending equity is marked to market.

| Policy | Behavior |
| --- | --- |
| Equal-weight | Targets equal allocations once at the start, subject to the max weight and fill limits. Any unfilled allocation remains in cash until the end. |
| Momentum | On each decision, targets equal capped weights across assets with positive trailing return. Residual weight goes to cash. |
| PPO | During training, Stable-Baselines3 uses the Gymnasium environment, `MlpPolicy`, CPU execution, 128-step rollouts, and 64-sample minibatches. During backtesting, the saved checkpoint produces deterministic actions without learning updates. |

The training environment resets to cash and replays the same training window at the start of each episode. Evaluation compares different policies against the same recorded market and fill assumptions.

## Worked fill from the BTC and ETH replay

In the saved December 1 archive replay, one decision began with 10,000 USDT cash. PPO targeted 60% ETH, which sized a buy for 3.5402 ETH at a limit of 1,719.0 USDT. The book at arrival offered 1.8921 ETH at 1,717.3, then 2.5 ETH at 2,000. The simulator filled the first level and let the remainder expire. The ledger held 1.8921 ETH and 6,750.69667 USDT after the fill.

The closing midpoint was 1,694.8 USDT. Marked equity was 9,957.42775 USDT. The gap between the ask paid and the closing midpoint accounts for the loss in this step. The next observation used the actual filled holdings and cash.
