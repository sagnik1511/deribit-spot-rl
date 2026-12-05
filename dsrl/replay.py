"""Reconstruct books and create causal decision intervals for replay."""

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
import math
from pathlib import Path
import tomllib

import numpy as np

from .data import read_events
from .refdata import INSTRUMENTS_FILE, read_refdata, replay_symbols, validate_portfolio_pairs

MS = 1_000_000
D = Decimal
Level = tuple[Decimal, Decimal]


def utc_ns(timestamp: str | datetime) -> int:
    value = timestamp
    if isinstance(timestamp, str):
        value = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    if value.tzinfo is None:
        raise ValueError("Split timestamps must include a time zone.")
    delta = value - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return ((delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds) * 1000


@dataclass(frozen=True)
class Settings:
    symbols: tuple[str, ...]
    start: int
    validation: int
    test: int
    end: int
    initial_cash: Decimal
    decision_ms: int
    latency_ms: int
    stale_ms: int
    depth: int
    max_weight: float
    deadband: float
    limit_bps: Decimal
    fee_bps: Decimal
    fee_multiplier: Decimal = D(1)

    @classmethod
    def load(cls, filename: Path, dataset: Path, symbols: list[str] | tuple[str, ...] | None = None):
        with filename.open("rb") as handle:
            raw = tomllib.load(handle, parse_float=Decimal)
        dates = [utc_ns(raw["splits"][key]) for key in ("start", "validation", "test", "end")]
        execution = raw["execution"]
        configured = tuple(raw.get("universe", {}).get("symbols", ()))
        symbols = replay_symbols(dataset, symbols, configured)
        settings = cls(
            symbols, *dates, D(execution["initial_cash"]), execution["decision_ms"],
            execution["latency_ms"], execution["stale_ms"], execution["depth"],
            float(execution["max_weight"]), float(execution["deadband"]),
            D(execution["limit_bps"]), D(execution["fee_bps"]),
        )
        if not symbols or len(set(symbols)) != len(symbols):
            raise ValueError("Configure at least one unique symbol.")
        if any(a >= b for a, b in zip(dates, dates[1:])):
            raise ValueError("Split timestamps must be strictly increasing.")
        settings.validate_execution()
        return settings

    def validate_execution(self):
        if not 0 <= self.latency_ms < self.decision_ms or min(self.stale_ms, self.depth) <= 0:
            raise ValueError("Use positive staleness/depth and latency within one decision interval.")
        if (not 0 < self.max_weight <= 1 or not 0 <= self.deadband < 1
                or not 0 <= self.limit_bps < 10_000 or not 0 <= self.fee_rate < 1
                or not self.initial_cash.is_finite() or self.initial_cash <= 0):
            raise ValueError("Invalid cash, fee, price cap, allocation cap or deadband.")

    @property
    def fee_rate(self) -> Decimal:
        return self.fee_bps * self.fee_multiplier / 10_000

    def windows(self) -> dict:
        return {"train": (self.start, self.validation),
                "validation": (self.validation, self.test),
                "test": (self.test, self.end)}


@dataclass(frozen=True)
class Instrument:
    symbol: str
    base: str
    quote: str
    price_tick: Decimal
    size_step: Decimal
    minimum_size: Decimal


def load_instruments(dataset: Path, symbols: tuple[str, ...]) -> tuple[Instrument, ...]:
    source = read_refdata(dataset / INSTRUMENTS_FILE, parse_float=Decimal)
    metadata = {item["instrument_name"]: item for item in source["instruments"]}
    result = []
    for name in symbols:
        if name not in metadata:
            raise ValueError(f"Missing reference data for {name}.")
        item = metadata[name]
        if item["kind"] != "spot" or item.get("tick_size_steps"):
            raise ValueError(f"{name} needs spot metadata with a constant price tick.")
        price_tick = D(item["tick_size"])
        minimum_size = D(item["min_trade_amount"])
        size_step = D(item.get("quantity_step", minimum_size))
        if not all(value.is_finite() and value > 0 for value in (price_tick, size_step, minimum_size)):
            raise ValueError(f"Invalid increments for {name}.")
        result.append(Instrument(name, item["base_currency"], item["quote_currency"],
                                 price_tick, size_step, minimum_size))
    validate_portfolio_pairs([instrument.base for instrument in result],
                             [instrument.quote for instrument in result])
    return tuple(result)


@dataclass(frozen=True)
class Quote:
    bids: tuple[Level, ...]
    asks: tuple[Level, ...]


class Book:
    def __init__(self):
        self.bids = {}
        self.asks = {}
        self.sequence = None
        self.last_mid = None
        self.updated_ns = -1

    def invalidate(self):
        self.sequence = None
        self.bids.clear()
        self.asks.clear()
        self.updated_ns = -1

    def apply(self, event: dict):
        if event["kind"] == "snapshot":
            self.invalidate()
        elif self.sequence is None or event["previous_id"] != self.sequence:
            self.invalidate()
            return

        for levels, target in ((event["bids"], self.bids), (event["asks"], self.asks)):
            for level in levels:
                price, size = D(level["price"]), D(level["size"])
                action = level["action"]
                if (not price.is_finite() or price <= 0 or not size.is_finite()
                        or size < 0 or action not in {"new", "change", "delete"}):
                    raise ValueError("Invalid book level.")
                if action == "delete" or size == 0:
                    target.pop(price, None)
                else:
                    target[price] = size
        self.sequence = event["change_id"]
        self.updated_ns = event["receive_ns"]

    def view(self, now: int, stale_ns: int, depth: int) -> Quote | None:
        if not self.bids or not self.asks or self.sequence is None:
            return None
        bid, ask = max(self.bids), min(self.asks)
        if bid >= ask:
            return None
        self.last_mid = (bid + ask) / 2
        if now - self.updated_ns > stale_ns:
            return None
        return Quote(tuple(sorted(self.bids.items(), reverse=True)[:depth]),
                     tuple(sorted(self.asks.items())[:depth]))


@dataclass(frozen=True)
class Snapshot:
    at_ns: int
    quotes: tuple[Quote | None, ...]
    marks: tuple[Decimal | None, ...]


@dataclass(frozen=True)
class Interval:
    decision: Snapshot
    execution: Snapshot
    close: Snapshot
    features: np.ndarray
    momentum: tuple[float, ...]


class MarketStream:
    def __init__(self, dataset: Path, settings: Settings):
        self.events = iter(read_events(dataset))
        self.event = next(self.events, None)
        self.books = {symbol: Book() for symbol in settings.symbols}
        self.settings = settings
        self.last_received = None

    def at(self, timestamp: int) -> Snapshot:
        while self.event is not None and self.event["receive_ns"] <= timestamp:
            event = self.event
            self.last_received = event["receive_ns"]
            if event["kind"] == "reset":
                for book in self.books.values():
                    book.invalidate()
            elif event["kind"] in {"snapshot", "change"} and event["symbol"] in self.books:
                self.books[event["symbol"]].apply(event)
            self.event = next(self.events, None)
        quotes = tuple(book.view(timestamp, self.settings.stale_ms * MS, self.settings.depth)
                       for book in self.books.values())
        return Snapshot(timestamp, quotes, tuple(book.last_mid for book in self.books.values()))


def observation_features(history: list[Snapshot], decision: Snapshot) -> tuple[np.ndarray, tuple]:
    features, momentum = [], []
    for index, quote in enumerate(decision.quotes):
        observed = [snapshot.marks[index] for snapshot in history[-5:]] + [decision.marks[index]]
        returns = [math.log(float(b / a)) if a is not None and b is not None else 0.0
                   for a, b in zip(observed, observed[1:])]
        trend = sum(returns)
        spread, imbalance = 0.0, 0.0
        if quote is not None:
            bid, ask = quote.bids[0][0], quote.asks[0][0]
            spread = float(2 * (ask - bid) / (ask + bid))
            bid_depth = sum(size for _, size in quote.bids)
            ask_depth = sum(size for _, size in quote.asks)
            imbalance = float((bid_depth - ask_depth) / (bid_depth + ask_depth))
        features.extend([
            100 * (returns[-1] if returns else 0), 100 * trend,
            100 * float(np.std(returns)) if returns else 0, 100 * spread,
            imbalance, float(quote is not None),
        ])
        momentum.append(trend)
    return np.clip(np.array(features, dtype=np.float32), -10, 10), tuple(momentum)


def replay_window(dataset: Path, settings: Settings, split: str) -> list[Interval]:
    start, end = settings.windows()[split]
    stride = settings.decision_ms * MS
    stream = MarketStream(dataset, settings)
    if stream.event is None or stream.event["receive_ns"] > start:
        raise ValueError(f"The recording must start by the start of the {split} window.")
    warmup_start = max(settings.start, start - 5 * stride)
    history = [stream.at(timestamp) for timestamp in range(warmup_start, start, stride)]
    result = []
    decision = stream.at(start)
    if any(quote is None for quote in decision.quotes):
        raise ValueError(f"Every selected symbol needs a fresh book at the start of {split}.")
    for timestamp in range(start, end - stride + 1, stride):
        features, momentum = observation_features(history, decision)
        execution = stream.at(timestamp + settings.latency_ms * MS)
        # The next split owns any events received exactly at its starting timestamp.
        close = stream.at(min(timestamp + stride, end - 1))
        result.append(Interval(decision, execution, close, features, momentum))
        history = history[-4:] + [decision]
        decision = close
    if not result or (stream.event is None and stream.last_received < decision.at_ns):
        raise ValueError(f"No complete market recording covers the requested {split} window.")
    return result
