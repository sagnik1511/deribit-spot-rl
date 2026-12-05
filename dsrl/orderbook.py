"""Sequence-aware order books shared by capture and replay."""

from dataclasses import dataclass
from decimal import Decimal

Level = tuple[Decimal, Decimal]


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
        self.exchange_ms = None

    def invalidate(self):
        self.sequence = None
        self.bids.clear()
        self.asks.clear()
        self.updated_ns = -1
        self.exchange_ms = None

    def apply(self, event: dict):
        if event["kind"] == "snapshot":
            self.invalidate()
        elif self.sequence is None or event["previous_id"] != self.sequence:
            self.invalidate()
            return

        for levels, target in ((event["bids"], self.bids), (event["asks"], self.asks)):
            for level in levels:
                price, size = Decimal(level["price"]), Decimal(level["size"])
                action = level["action"]
                if (not price.is_finite() or price <= 0 or not size.is_finite()
                        or size < 0 or action not in {"new", "change", "delete"}):
                    raise ValueError("Invalid book level.")
                if action == "delete" or size == 0:
                    target.pop(price, None)
                else:
                    target[price] = size
        self.sequence = event["change_id"]
        original_ns = event.get("book_updated_ns")
        self.updated_ns = event["receive_ns"] if original_ns is None else original_ns
        self.exchange_ms = event.get("exchange_ms")

    def checkpoint(self, symbol: str, boundary: int) -> dict:
        return {
            "kind": "snapshot",
            "symbol": symbol,
            "receive_ns": boundary,
            "book_updated_ns": self.updated_ns,
            "exchange_ms": self.exchange_ms,
            "change_id": self.sequence,
            "bids": [{"action": "new", "price": str(price), "size": str(size)}
                     for price, size in self.bids.items()],
            "asks": [{"action": "new", "price": str(price), "size": str(size)}
                     for price, size in self.asks.items()],
        }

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
