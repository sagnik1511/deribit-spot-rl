"""A long-only portfolio and a price-capped immediate fill model."""

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import math

import numpy as np

from .replay import D, Instrument, Interval, Settings, Snapshot


@dataclass(frozen=True)
class Order:
    index: int
    side: str
    quantity: Decimal
    limit: Decimal


def round_to(value: Decimal, step: Decimal, rounding=ROUND_FLOOR) -> Decimal:
    return (value / step).to_integral_value(rounding=rounding) * step


def action_weights(action: np.ndarray, cap: float) -> np.ndarray:
    logits = 4 * np.asarray(action, dtype=np.float64)
    weights = np.exp(logits - logits.max())
    weights /= weights.sum()
    weights[:-1] = np.minimum(weights[:-1], cap)
    weights[-1] = 1 - weights[:-1].sum()
    return weights


class Portfolio:
    def __init__(self, instruments: tuple[Instrument, ...], settings: Settings):
        self.instruments = instruments
        self.settings = settings
        self.cash = settings.initial_cash
        self.holdings = [D(0) for _ in instruments]
        self.decisions = []
        self.orders = []

    def equity(self, market: Snapshot) -> Decimal:
        return self.cash + sum(qty * mark for qty, mark in zip(self.holdings, market.marks)
                               if mark is not None)

    def weights(self, market: Snapshot) -> np.ndarray:
        equity = self.equity(market)
        assets = [float(qty * mark / equity) if mark is not None else 0
                  for qty, mark in zip(self.holdings, market.marks)]
        return np.array([*assets, float(self.cash / equity)], dtype=np.float32)

    def observation(self, interval: Interval) -> np.ndarray:
        return np.concatenate([interval.features, self.weights(interval.decision)])

    def propose_orders(self, market: Snapshot, targets: np.ndarray) -> list[Order]:
        equity = self.equity(market)
        cap = self.settings.limit_bps / 10_000
        deadband = D(str(self.settings.deadband))
        asks, bids = [], []
        for index, instrument in enumerate(self.instruments):
            quote, mark = market.quotes[index], market.marks[index]
            if quote is None or mark is None:
                continue
            desired = equity * D(str(float(targets[index]))) - self.holdings[index] * mark
            if abs(desired / equity) <= deadband:
                continue
            size = round_to(abs(desired) / mark, instrument.size_step)
            if desired > 0:
                limit = round_to(quote.asks[0][0] * (1 + cap), instrument.price_tick)
                bids.append(Order(index, "buy", size, limit))
            else:
                limit = round_to(quote.bids[0][0] * (1 - cap), instrument.price_tick, ROUND_CEILING)
                asks.append(Order(index, "sell", min(size, self.holdings[index]), limit))

        # Buys reserve only cash available at submission, including estimated fees.
        requested = sum(order.quantity * order.limit for order in bids) * (1 + self.settings.fee_rate)
        multiplier = min(D(1), self.cash / requested) if requested else D(1)
        reserved_bids = [
            Order(order.index, order.side,
                  round_to(order.quantity * multiplier, self.instruments[order.index].size_step),
                  order.limit)
            for order in bids
        ]
        return [order for order in [*asks, *reserved_bids]
                if order.quantity >= self.instruments[order.index].minimum_size]

    def execute(self, order: Order, interval: Interval) -> None:
        market = interval.execution
        quote = market.quotes[order.index]
        bought = order.side == "buy"
        amount, notional = D(0), D(0)
        if quote is not None:
            levels = quote.asks if bought else quote.bids
            for price, size in levels:
                if amount == order.quantity or (price > order.limit if bought else price < order.limit):
                    break
                filled = min(order.quantity - amount, size)
                amount += filled
                notional += filled * price
        fee = notional * self.settings.fee_rate
        if bought:
            self.cash -= notional + fee
            self.holdings[order.index] += amount
        else:
            self.cash += notional - fee
            self.holdings[order.index] -= amount
        status = "stale_or_invalid_book"
        if quote is not None:
            status = "filled" if amount == order.quantity else "partial" if amount else "no_cross"
        self.orders.append({
            "decision_ns": interval.decision.at_ns,
            "arrival_ns": market.at_ns,
            "symbol": self.instruments[order.index].symbol,
            "side": order.side,
            "requested": str(order.quantity),
            "limit": str(order.limit),
            "filled": str(amount),
            "vwap": str(notional / amount) if amount else "",
            "notional": str(notional),
            "fee": str(fee),
            "status": status,
        })

    def step(self, interval: Interval, targets: np.ndarray | None, *, log: bool = True) -> float:
        before = self.equity(interval.decision)
        observation = self.observation(interval) if log else None
        if targets is not None:
            for order in self.propose_orders(interval.decision, targets):
                self.execute(order, interval)
        equity = self.equity(interval.close)
        reward = math.log(float(equity / before))
        if log:
            self.decisions.append({
                "decision_ns": interval.decision.at_ns,
                "valuation_ns": interval.close.at_ns,
                "observation": observation.tolist(),
                "target_weights": targets.tolist() if targets is not None else None,
                "holdings": {instrument.base: str(qty)
                             for instrument, qty in zip(self.instruments, self.holdings)},
                "cash": str(self.cash),
                "portfolio_value": str(equity),
                "reward": reward,
            })
        else:
            self.orders.clear()
        return reward

    def summary(self) -> dict:
        initial = float(self.settings.initial_cash)
        equity = np.array([initial, *[float(row["portfolio_value"]) for row in self.decisions]])
        peaks = np.maximum.accumulate(equity)
        orders = len(self.orders)
        filled = sum(D(row["filled"]) > 0 for row in self.orders)
        return {
            "quote_currency": self.instruments[0].quote,
            "initial_value": initial,
            "ending_value": float(equity[-1]),
            "net_return": float(equity[-1] / initial - 1),
            "max_drawdown": float((1 - equity / peaks).max()),
            "fees": sum(float(row["fee"]) for row in self.orders),
            "turnover_vs_initial": sum(float(row["notional"]) for row in self.orders) / initial,
            "orders": orders,
            "full_fills": sum(row["status"] == "filled" for row in self.orders),
            "partial_fills": sum(row["status"] == "partial" for row in self.orders),
            "any_fill_rate": filled / orders if orders else None,
        }


def baseline(name: str, interval: Interval, cap: float, index: int) -> np.ndarray | None:
    if name == "equal-weight" and index > 0:
        return None
    weights = np.zeros(len(interval.momentum) + 1, dtype=np.float64)
    selected = [position for position, value in enumerate(interval.momentum)
                if name == "equal-weight" or value > 0]
    if selected:
        weights[selected] = min(1 / len(selected), cap)
    weights[-1] = 1 - weights[:-1].sum()
    return weights
