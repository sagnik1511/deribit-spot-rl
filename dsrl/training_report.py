"""Log training orders and report completed episodes."""

import json
import sys
from time import perf_counter

from .replay import D


class EpisodeLogger:
    def __init__(self, stream, order_stream):
        self.stream = stream
        self.order_stream = order_stream
        self.started = perf_counter()
        self.completed = 0
        self.last_pnl = None
        self.last_currency = None

    def log_orders(self, portfolio, first_order, step):
        orders = portfolio.orders[first_order:]
        if not orders:
            return
        currency = reporting_currency(portfolio)
        quote_currencies = {instrument.symbol: instrument.quote for instrument in portfolio.instruments}
        for order in orders:
            symbol = order["symbol"]
            rate = portfolio.order_rates[symbol] / portfolio.rates[currency]
            converted = {f"{field}_converted": str(D(order[field]) * rate) if order[field] else None
                         for field in ("limit", "vwap", "notional", "fee")}
            row = {
                "episode": self.completed + 1, "step": step,
                "quote_currency": quote_currencies[symbol], "price_currency": currency,
                **order, **converted,
            }
            self.order_stream.write(json.dumps(row, allow_nan=False) + "\n")
        self.order_stream.flush()

    def __call__(self, portfolio, close, episode_started):
        now = perf_counter()
        self.completed += 1
        report = episode_report(portfolio, close)
        self.last_pnl = report["pnl"]
        self.last_currency = report["currency"]
        report.update(
            episode=self.completed,
            episode_seconds=round(now - episode_started, 3),
            elapsed_seconds=round(now - self.started, 3),
        )
        self.stream.write(json.dumps(report, allow_nan=False) + "\n")
        self.stream.flush()
        print(format_episode(report), file=sys.stderr, flush=True)


def reporting_currency(portfolio):
    return "USDT" if "USDT" in portfolio.rates else portfolio.valuation_currency


def episode_report(portfolio, close):
    currency = reporting_currency(portfolio)
    valuation_rate = portfolio.rates[currency]
    totals = {}
    entry_cost = dict.fromkeys(portfolio.order_rates, D(0))
    open_quantity = dict.fromkeys(portfolio.order_rates, D(0))
    for order in portfolio.orders:
        quantity = D(order["filled"])
        if not quantity:
            continue
        symbol, side = order["symbol"], order["side"]
        notional = D(order["notional"]) * portfolio.order_rates[symbol] / valuation_rate
        total_quantity, total_notional = totals.get((symbol, side), (D(0), D(0)))
        totals[symbol, side] = (total_quantity + quantity, total_notional + notional)
        if side == "buy":
            open_quantity[symbol] += quantity
            entry_cost[symbol] += notional
        else:
            remaining = open_quantity[symbol] - quantity
            entry_cost[symbol] *= remaining / open_quantity[symbol]
            open_quantity[symbol] = remaining

    open_positions = []
    for instrument, quantity, mark in zip(portfolio.instruments, portfolio.holdings, close.marks):
        if quantity:
            symbol = instrument.symbol
            open_positions.append({
                "symbol": symbol,
                "quantity": str(quantity),
                "entry_vwap": str(entry_cost[symbol] / quantity),
                "mark_price": str(mark * portfolio.order_rates[symbol] / valuation_rate)
                if mark is not None else None,
            })
    pnl = (portfolio.equity(close) - portfolio.settings.initial_cash) / valuation_rate
    return {
        "currency": currency,
        "pnl": str(pnl),
        "trades": [{"symbol": symbol, "side": side, "quantity": str(quantity),
                    "vwap": str(notional / quantity)}
                   for (symbol, side), (quantity, notional) in totals.items()],
        "open_positions": open_positions,
    }


def format_episode(report):
    return (
        f"Episode {report['episode']} | {report['episode_seconds']:.3f}s episode | "
        f"{report['elapsed_seconds']:.3f}s elapsed | Total P&L {D(report['pnl']):+.4f} {report['currency']}"
    )
