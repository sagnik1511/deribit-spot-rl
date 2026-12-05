"""Reconstruct books and create causal decision intervals for replay."""

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
from pathlib import Path
import tomllib

import numpy as np

from .data import capture_started_at, quote_time_bounds, read_events
from .orderbook import Book, Quote
from .refdata import INSTRUMENTS_FILE, replay_symbols, select_instruments, validate_portfolio_pairs
from .refdata_store import query_refdata

MS = 1_000_000
D = Decimal


def utc_ns(timestamp: str | datetime) -> int:
    value = timestamp
    if isinstance(timestamp, str):
        value = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError("Split timestamps must include a time zone.")
    delta = value - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return ((delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds) * 1000


@dataclass(frozen=True)
class CashSettings:
    valuation_currency: str
    rates: dict[str, Decimal]
    allocations: dict[str, Decimal]

    @classmethod
    def load(cls, table):
        if not isinstance(table, dict) or table.keys() != {"valuation_currency", "rates", "allocations"}:
            raise ValueError("[cash] requires valuation_currency, rates, and allocations.")
        valuation = table["valuation_currency"]
        rates = cls.amounts(table["rates"], "rates")
        allocations = cls.amounts(table["allocations"], "allocations")
        if (not isinstance(valuation, str) or rates.get(valuation) != 1
                or rates.keys() != allocations.keys() or sum(allocations.values()) != 1):
            raise ValueError("[cash] needs rate 1 for the valuation currency, matching currency keys, "
                             "and allocations that sum to 1.")
        return cls(valuation, rates, allocations)

    @staticmethod
    def amounts(values, key):
        if not isinstance(values, dict):
            raise ValueError(f"[cash].{key} must be a table keyed by currency.")
        result = {}
        for currency, value in values.items():
            try:
                if isinstance(value, bool):
                    raise InvalidOperation
                amount = D(value)
            except (TypeError, InvalidOperation) as exc:
                raise ValueError(f"[cash].{key}.{currency} needs a positive decimal.") from exc
            if not amount.is_finite() or amount <= 0:
                raise ValueError(f"[cash].{key}.{currency} needs a positive decimal.")
            result[currency] = amount
        return result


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
    cash: CashSettings | None = None
    capture_end: bool = False

    @classmethod
    def load(cls, filename: Path, dataset: Path, symbols: list[str] | tuple[str, ...] | None = None):
        with filename.open("rb") as handle:
            raw = tomllib.load(handle, parse_float=Decimal)
        splits = raw["splits"]
        capture_end = splits["end"] == "capture_end"
        dates = [utc_ns(splits[key]) for key in ("start", "validation", "test")]
        dates.append(quote_time_bounds(dataset)[1] + 1 if capture_end else utc_ns(splits["end"]))
        execution = raw["execution"]
        configured = tuple(raw.get("universe", {}).get("symbols", ()))
        symbols = replay_symbols(dataset, symbols, configured)
        settings = cls(
            symbols, *dates, D(execution["initial_cash"]), execution["decision_ms"],
            execution["latency_ms"], execution["stale_ms"], execution["depth"],
            float(execution["max_weight"]), float(execution["deadband"]),
            D(execution["limit_bps"]), D(execution["fee_bps"]),
            cash=CashSettings.load(raw["cash"]) if "cash" in raw else None,
            capture_end=capture_end,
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


def replay_reference(dataset: Path, symbols: tuple[str, ...]) -> tuple[list[dict], str]:
    archive = dataset / INSTRUMENTS_FILE
    if archive.is_file():
        raw = archive.read_bytes()
        source = json.loads(raw, parse_float=Decimal)
        return select_instruments(source, symbols), hashlib.sha256(raw).hexdigest()

    started = capture_started_at(dataset)
    source, _ = query_refdata(started)
    try:
        selected = select_instruments(source, symbols)
    except ValueError as exc:
        raise ValueError(f"MongoDB refdata at capture start {started.isoformat()}: {exc}") from exc
    raw = json.dumps(selected, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return selected, hashlib.sha256(raw).hexdigest()


def instrument_specs(metadata: list[dict], cash: CashSettings | None = None) -> tuple[Instrument, ...]:
    result = []
    for item in metadata:
        name = item["instrument_name"]
        if item["kind"] != "spot" or item.get("tick_size_steps"):
            raise ValueError(f"{name} needs spot metadata with a constant price tick.")
        price_tick = D(str(item["tick_size"]))
        minimum_size = D(str(item["min_trade_amount"]))
        size_step = D(str(item.get("quantity_step", minimum_size)))
        if not all(value.is_finite() and value > 0 for value in (price_tick, size_step, minimum_size)):
            raise ValueError(f"Invalid increments for {name}.")
        result.append(Instrument(name, item["base_currency"], item["quote_currency"],
                                 price_tick, size_step, minimum_size))
    quotes = [instrument.quote for instrument in result]
    validate_portfolio_pairs([instrument.base for instrument in result], quotes, mixed=cash is not None)
    if cash is not None and set(quotes) != cash.rates.keys():
        raise ValueError("[cash] currency keys must match the portfolio's quote currencies.")
    return tuple(result)


def load_instruments(dataset: Path, symbols: tuple[str, ...],
                     cash: CashSettings | None = None) -> tuple[Instrument, ...]:
    metadata, _ = replay_reference(dataset, symbols)
    return instrument_specs(metadata, cash)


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
        self.events = iter(read_events(dataset, stream="quotes", end_ns=settings.end))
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
    return replay_period(dataset, settings, start, end, label=split,
                         include_tail=settings.capture_end and split == "test")


def replay_period(dataset: Path, settings: Settings, start: int, end: int, *,
                  label: str = "evaluation", include_tail: bool = False) -> list[Interval]:
    stride = settings.decision_ms * MS
    stream = MarketStream(dataset, settings)
    if stream.event is None or stream.event["receive_ns"] > start:
        raise ValueError(f"The recording must start by the start of the {label} window.")
    warmup_start = max(settings.start, start - 5 * stride)
    history = [stream.at(timestamp) for timestamp in range(warmup_start, start, stride)]
    result = []
    decision = stream.at(start)
    if any(quote is None for quote in decision.quotes):
        raise ValueError(f"Every selected symbol needs a fresh book at the start of {label}.")
    latency = settings.latency_ms * MS
    stop = end - latency if include_tail else end - stride + 1
    for timestamp in range(start, stop, stride):
        features, momentum = observation_features(history, decision)
        execution = stream.at(timestamp + latency)
        # The next split owns any events received exactly at its starting timestamp.
        close = stream.at(min(timestamp + stride, end - 1))
        result.append(Interval(decision, execution, close, features, momentum))
        history = history[-4:] + [decision]
        decision = close
    if result and include_tail and decision.at_ns < end - 1:
        decision = stream.at(end - 1)
        result[-1] = replace(result[-1], close=decision)
    if not result or (stream.event is None and stream.last_received < decision.at_ns):
        raise ValueError(f"No complete market recording covers the requested {label} window.")
    return result
