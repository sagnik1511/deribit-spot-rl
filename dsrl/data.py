"""Public market capture and the portable event format."""

import asyncio
from datetime import datetime, timezone
from decimal import Decimal
import json
import math
from pathlib import Path
import time
from urllib.request import urlopen

import pyarrow as pa
import pyarrow.parquet as pq
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

REFERENCE_URL = "https://www.deribit.com/api/v2/public/get_instruments"
WEBSOCKET_URL = "wss://www.deribit.com/ws/api/v2"
LEVEL = pa.struct([("action", pa.string()), ("price", pa.string()), ("size", pa.string())])
EVENT_SCHEMA = pa.schema(
    [
        ("kind", pa.string()),
        ("symbol", pa.string()),
        ("receive_ns", pa.int64()),
        ("exchange_ms", pa.int64()),
        ("change_id", pa.int64()),
        ("previous_id", pa.int64()),
        ("bids", pa.list_(LEVEL)),
        ("asks", pa.list_(LEVEL)),
        ("price", pa.string()),
        ("size", pa.string()),
        ("direction", pa.string()),
        ("trade_id", pa.string()),
        ("trade_sequence", pa.int64()),
    ],
    metadata={b"dsrl_event_format": b"1"},
)


def reference_data() -> dict:
    url = f"{REFERENCE_URL}?currency=any&kind=spot&expired=false"
    with urlopen(url, timeout=15) as response:
        payload = json.load(response)
    if "result" not in payload:
        raise ValueError(f"Deribit instrument request failed: {payload}")
    instruments = [item for item in payload["result"] if item["kind"] == "spot"]
    return {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "instruments": instruments,
    }


def write_json(path: Path, value: object) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


class EventWriter:
    def __init__(self, path: Path, batch_size: int = 8192):
        self.path = path
        self.batch_size = batch_size
        self.rows = []
        self.previous_ns = -1

    def __enter__(self):
        self.incomplete = self.path.with_suffix(".partial")
        self.writer = pq.ParquetWriter(self.incomplete, EVENT_SCHEMA, compression="zstd")
        return self

    def append(self, row: dict) -> None:
        if row["receive_ns"] < self.previous_ns:
            raise ValueError("Events must be written in receive order.")
        self.previous_ns = row["receive_ns"]
        self.rows.append(row)
        if len(self.rows) >= self.batch_size:
            self.flush()

    def flush(self) -> None:
        if self.rows:
            self.writer.write_table(pa.Table.from_pylist(self.rows, schema=EVENT_SCHEMA))
            self.rows.clear()

    def __exit__(self, error_type, error, trace):
        try:
            if error_type is None:
                self.flush()
        finally:
            self.writer.close()
        if error_type is None:
            self.incomplete.replace(self.path)


def read_events(dataset: Path):
    file = pq.ParquetFile(dataset / "events.parquet")
    if (file.schema_arrow.metadata or {}).get(b"dsrl_event_format") != b"1":
        raise ValueError("Unsupported DSRL event format.")
    previous_ns = -1
    for batch in file.iter_batches(batch_size=8192):
        for row in batch.to_pylist():
            if row["receive_ns"] < previous_ns:
                raise ValueError("Events are out of receive order.")
            previous_ns = row["receive_ns"]
            yield row


def normalize_message(message: dict, receive_ns: int):
    params = message.get("params", {})
    channel = params.get("channel", "")
    data = params.get("data")
    if channel.startswith("book."):
        yield {
            "kind": data["type"],
            "symbol": data["instrument_name"],
            "receive_ns": receive_ns,
            "exchange_ms": data["timestamp"],
            "change_id": data["change_id"],
            "previous_id": data.get("prev_change_id"),
            "bids": [
                {"action": action, "price": str(price), "size": str(size)}
                for action, price, size in data["bids"]
            ],
            "asks": [
                {"action": action, "price": str(price), "size": str(size)}
                for action, price, size in data["asks"]
            ],
        }
    elif channel.startswith("trades."):
        for trade in data:
            yield {
                "kind": "trade",
                "symbol": trade["instrument_name"],
                "receive_ns": receive_ns,
                "exchange_ms": trade["timestamp"],
                "price": str(trade["price"]),
                "size": str(trade["amount"]),
                "direction": trade["direction"],
                "trade_id": str(trade["trade_id"]),
                "trade_sequence": trade.get("trade_seq"),
            }


async def capture_events(writer: EventWriter, symbols: list[str], seconds: float) -> dict:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + seconds
    book_channels = [f"book.{symbol}.100ms" for symbol in symbols]
    trade_channels = [f"trades.{symbol}.100ms" for symbol in symbols]
    channels = book_channels + trade_channels
    counts = {"snapshot": 0, "change": 0, "trade": 0, "reset": 0, "sequence_gaps": 0}
    snapshots = set()
    writer.append({"kind": "reset", "receive_ns": time.time_ns()})
    counts["reset"] += 1
    while loop.time() < deadline:
        sequences = {}
        try:
            async with asyncio.timeout_at(deadline):
                async with connect(WEBSOCKET_URL, max_size=16 * 1024**2, close_timeout=1) as socket:
                    await socket.send(json.dumps({
                        "jsonrpc": "2.0", "id": 1, "method": "public/subscribe",
                        "params": {"channels": channels},
                    }))
                    async for wire_message in socket:
                        receive_ns = max(time.time_ns(), writer.previous_ns)
                        message = json.loads(wire_message, parse_float=Decimal)
                        if message.get("id") == 1:
                            missing = set(channels) - set(message.get("result", []))
                            if "error" in message or missing:
                                raise ValueError(f"Subscription rejected or incomplete: {message}")
                        gap = False
                        for row in normalize_message(message, receive_ns):
                            writer.append(row)
                            counts[row["kind"]] += 1
                            if row["kind"] == "snapshot":
                                snapshots.add(row["symbol"])
                                sequences[row["symbol"]] = row["change_id"]
                            elif row["kind"] == "change":
                                previous = sequences.get(row["symbol"])
                                if previous is None or previous != row["previous_id"]:
                                    counts["sequence_gaps"] += 1
                                    gap = True
                                sequences[row["symbol"]] = row["change_id"]
                        if gap:
                            break
        except TimeoutError:
            if loop.time() >= deadline:
                break
        except (ConnectionClosed, OSError):
            pass
        if loop.time() < deadline:
            writer.append({"kind": "reset", "receive_ns": max(time.time_ns(), writer.previous_ns)})
            counts["reset"] += 1
            await asyncio.sleep(min(1, max(0, deadline - loop.time())))
    missing = set(symbols) - snapshots
    if missing:
        raise ValueError(f"No book snapshot captured for {', '.join(sorted(missing))}.")
    writer.append({"kind": "end", "receive_ns": max(time.time_ns(), writer.previous_ns)})
    return counts


def capture(dataset: Path, symbols: list[str], seconds: float) -> dict:
    if not math.isfinite(seconds) or seconds <= 0 or len(symbols) != len(set(symbols)):
        raise ValueError("Use a positive capture duration and unique symbols.")
    metadata = reference_data()
    open_symbols = {
        item["instrument_name"] for item in metadata["instruments"]
        if item.get("state") == "open" and not (item.get("is_cbe_routed") or item.get("is_csr"))
    }
    missing = set(symbols) - open_symbols
    if missing:
        raise ValueError(f"Select open, Deribit-native spots: {', '.join(sorted(missing))}.")
    dataset.mkdir(parents=True)
    write_json(dataset / "instruments.json", metadata)
    with EventWriter(dataset / "events.parquet") as writer:
        return asyncio.run(capture_events(writer, symbols, seconds))
