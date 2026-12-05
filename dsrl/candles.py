"""Aggregate recorded Deribit trades into exchange-clock OHLCV bars."""

from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .data import read_events


def export_candles(dataset: Path, output: Path, minutes: int) -> int:
    if minutes < 1:
        raise ValueError("The candle interval must be positive.")
    if output.exists():
        raise ValueError("Choose a new candle output path.")
    width_ms = minutes * 60_000
    seen = set()
    bars = {}
    for index, event in enumerate(read_events(dataset, stream="trades")):
        if event["kind"] != "trade":
            continue
        symbol = event["symbol"]
        identity = (symbol, event["trade_id"])
        if identity in seen:
            continue
        seen.add(identity)
        timestamp = event["exchange_ms"]
        sequence = event.get("trade_sequence")
        ordering = (timestamp, sequence if sequence is not None else index)
        key = (timestamp // width_ms * width_ms, symbol)
        price, size = Decimal(event["price"]), Decimal(event["size"])
        if key not in bars:
            bars[key] = {"open": price, "high": price, "low": price, "close": price,
                         "first": ordering, "last": ordering, "volume": size, "trades": 1}
            continue
        bar = bars[key]
        if ordering < bar["first"]:
            bar["first"], bar["open"] = ordering, price
        if ordering >= bar["last"]:
            bar["last"], bar["close"] = ordering, price
        bar["high"], bar["low"] = max(bar["high"], price), min(bar["low"], price)
        bar["volume"] += size
        bar["trades"] += 1

    if not bars:
        raise ValueError("The capture contains no trade prints.")
    rows = []
    for (start_ms, symbol), bar in sorted(bars.items()):
        rows.append({
            "start_ms": start_ms, "symbol": symbol, "trades": bar["trades"],
            **{name: str(bar[name]) for name in ("open", "high", "low", "close", "volume")},
        })
    pq.write_table(pa.Table.from_pylist(rows), output, compression="zstd")
    return len(rows)
