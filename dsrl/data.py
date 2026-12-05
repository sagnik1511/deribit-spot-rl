"""Public market capture and the portable event format."""

import asyncio
from contextlib import ExitStack
from datetime import datetime, timezone
from decimal import Decimal
import heapq
import json
import logging
import math
from pathlib import Path
import time

import pyarrow as pa
import pyarrow.parquet as pq
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from .orderbook import Book
from .refdata import INSTRUMENTS_FILE, capture_refdata, universe_symbols

WEBSOCKET_URL = "wss://www.deribit.com/ws/api/v2"
SECOND_NS = 1_000_000_000
HOUR_NS = 3600 * SECOND_NS
LOGGER = logging.getLogger(__name__)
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
QUOTE_SCHEMA = pa.schema(
    [EVENT_SCHEMA.field(name) for name in (
        "kind", "symbol", "receive_ns", "exchange_ms", "change_id", "previous_id", "bids", "asks",
    )] + [pa.field("book_updated_ns", pa.int64())],
    metadata={b"dsrl_event_format": b"2", b"dsrl_stream": b"quotes"},
)
TRADE_SCHEMA = pa.schema(
    [EVENT_SCHEMA.field(name) for name in (
        "kind", "symbol", "receive_ns", "exchange_ms", "price", "size", "direction",
        "trade_id", "trade_sequence",
    )],
    metadata={b"dsrl_event_format": b"2", b"dsrl_stream": b"trades"},
)


def write_json(path: Path, value: object) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


class EventWriter:
    def __init__(self, path: Path, batch_size: int = 8192, *, schema=EVENT_SCHEMA):
        self.path = path
        self.batch_size = batch_size
        self.schema = schema
        self.rows = []
        self.previous_ns = -1

    def __enter__(self):
        self.incomplete = self.path.with_suffix(".partial")
        self.writer = pq.ParquetWriter(self.incomplete, self.schema, compression="zstd")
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
            self.writer.write_table(pa.Table.from_pylist(self.rows, schema=self.schema))
            self.rows.clear()

    def __exit__(self, error_type, error, trace):
        try:
            if error_type is None:
                self.flush()
        finally:
            self.writer.close()
        if error_type is None:
            self.incomplete.replace(self.path)


def hour_folder(timestamp: int) -> Path:
    hour = datetime.fromtimestamp(timestamp // SECOND_NS, timezone.utc)
    return Path(f"date={hour:%Y-%m-%d}") / f"hour={hour:%H}"


class HourlyWriter:
    """Publish both streams together and carry book state across UTC hours."""

    def __init__(self, root: Path, metadata: dict, refresh_refdata=None):
        self.root = root
        self.metadata = metadata
        self.refresh_refdata = refresh_refdata
        self.books = {symbol: Book() for symbol in universe_symbols(metadata)}
        self.previous_ns = -1
        self.partition_end = None
        self.partitions = 0
        self.refdata_refreshes = 0
        self.refdata_errors = 0

    def __enter__(self):
        return self

    def start_hour(self, timestamp: int):
        with ExitStack() as opening:
            self.final = self.root / hour_folder(timestamp)
            if self.final.exists():
                raise FileExistsError(self.final)
            self.staged = self.final.with_suffix(".partial")
            self.staged.mkdir(parents=True)
            write_json(self.staged / INSTRUMENTS_FILE, self.metadata)
            self.quotes = opening.enter_context(
                EventWriter(self.staged / "quotes.parquet", schema=QUOTE_SCHEMA),
            )
            self.trades = opening.enter_context(
                EventWriter(self.staged / "trades.parquet", schema=TRADE_SCHEMA),
            )
            self.writers = opening.pop_all()
        self.partition_end = (timestamp // HOUR_NS + 1) * HOUR_NS

    def finish_hour(self):
        self.writers.close()
        self.staged.rename(self.final)
        self.partitions += 1
        self.partition_end = None

    def advance(self, receive_ns: int):
        if self.partition_end is None:
            self.start_hour(receive_ns)
        while receive_ns >= self.partition_end:
            boundary = self.partition_end
            self.quotes.append({"kind": "end", "receive_ns": boundary - 1})
            self.finish_hour()
            self.start_hour(boundary)
            for symbol, book in self.books.items():
                if book.sequence is not None:
                    self.quotes.append(book.checkpoint(symbol, boundary))
            self.previous_ns = boundary

    def append(self, row: dict):
        timestamp = row["receive_ns"]
        if timestamp < self.previous_ns:
            raise ValueError("Events must be written in receive order.")
        self.advance(timestamp)
        kind = row["kind"]
        if kind == "trade":
            self.trades.append(row)
        else:
            if kind == "reset":
                for book in self.books.values():
                    book.invalidate()
            elif kind in {"snapshot", "change"}:
                self.books[row["symbol"]].apply(row)
            self.quotes.append(row)
        self.previous_ns = timestamp

    def __exit__(self, error_type, error, trace):
        if self.partition_end is not None:
            if error_type is None:
                self.finish_hour()
            else:
                self.writers.__exit__(error_type, error, trace)


def hour_partitions(dataset: Path, end_ns: int | None = None) -> tuple[Path, ...]:
    if (dataset / "quotes.parquet").is_file() and (dataset / "trades.parquet").is_file():
        return (dataset,)
    last_hour = hour_folder(end_ns - 1) if end_ns is not None else None
    return tuple(
        part for part in sorted(dataset.glob("date=????-??-??/hour=[0-2][0-9]"))
        if (last_hour is None or part.relative_to(dataset) <= last_hour)
        and (part / "quotes.parquet").is_file() and (part / "trades.parquet").is_file()
    )


def read_parquet_events(paths: tuple[Path, ...], stream: str | None = None):
    previous_ns = -1
    for path in paths:
        with pq.ParquetFile(path) as file:
            metadata = file.schema_arrow.metadata or {}
            valid = (metadata.get(b"dsrl_event_format") == b"1" if stream is None
                     else metadata.get(b"dsrl_event_format") == b"2"
                     and metadata.get(b"dsrl_stream") == stream.encode())
            if not valid:
                raise ValueError(f"Unsupported DSRL event format in {path}.")
            for batch in file.iter_batches(batch_size=8192):
                for row in batch.to_pylist():
                    if row["receive_ns"] < previous_ns:
                        raise ValueError("Events are out of receive order.")
                    previous_ns = row["receive_ns"]
                    yield row


def read_events(dataset: Path, *, stream: str | None = None, end_ns: int | None = None):
    legacy = dataset / "events.parquet"
    if legacy.is_file():
        yield from read_parquet_events((legacy,))
        return
    hours = hour_partitions(dataset, end_ns)
    if not hours:
        raise ValueError(f"No finalized market data hours in {dataset}.")
    if stream is not None:
        yield from read_parquet_events(tuple(hour / f"{stream}.parquet" for hour in hours), stream)
        return
    quotes = read_parquet_events(tuple(hour / "quotes.parquet" for hour in hours), "quotes")
    trades = read_parquet_events(tuple(hour / "trades.parquet" for hour in hours), "trades")
    yield from heapq.merge(quotes, trades, key=lambda event: event["receive_ns"])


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


async def maintain_hours(writer: HourlyWriter):
    boundary = writer.partition_end
    while True:
        now = time.time_ns()
        if now < boundary:
            await asyncio.sleep((boundary - now) / SECOND_NS)
            continue
        writer.advance(max(now, writer.previous_ns))
        boundary = writer.partition_end
        if writer.refresh_refdata is not None:
            try:
                writer.metadata = await asyncio.to_thread(writer.refresh_refdata)
            except (KeyError, OSError, ValueError) as exc:
                writer.refdata_errors += 1
                LOGGER.warning("Hourly refdata refresh failed: %s", exc)
            else:
                writer.refdata_refreshes += 1


async def receive_market(writer: HourlyWriter, channels: list[str], counts: dict, snapshots: set[str]):
    while True:
        try:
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
                        elif row["kind"] == "change" and writer.books[row["symbol"]].sequence is None:
                            counts["sequence_gaps"] += 1
                            gap = True
                    if gap:
                        break
        except (ConnectionClosed, OSError, TimeoutError):
            pass
        writer.append({"kind": "reset", "receive_ns": max(time.time_ns(), writer.previous_ns)})
        counts["reset"] += 1
        await asyncio.sleep(1)


async def capture_events(writer: HourlyWriter, symbols: tuple[str, ...],
                         trade_symbols: tuple[str, ...], seconds: float | None) -> dict:
    book_channels = [f"book.{symbol}.100ms" for symbol in symbols]
    trade_channels = [f"trades.{symbol}.100ms" for symbol in trade_symbols]
    counts = {"snapshot": 0, "change": 0, "trade": 0, "reset": 1, "sequence_gaps": 0}
    snapshots = set()
    writer.append({"kind": "reset", "receive_ns": time.time_ns()})
    market = asyncio.create_task(receive_market(writer, book_channels + trade_channels, counts, snapshots))
    maintenance = asyncio.create_task(maintain_hours(writer))
    interrupted = False
    try:
        async with asyncio.timeout(seconds):
            done, _ = await asyncio.wait((market, maintenance), return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
    except TimeoutError:
        pass
    except asyncio.CancelledError:
        interrupted = True
    finally:
        for task in (market, maintenance):
            if not task.done():
                task.cancel()
        await asyncio.gather(market, maintenance, return_exceptions=True)
    missing = set(symbols) - snapshots
    if missing and not interrupted:
        raise ValueError(f"No book snapshot captured for {', '.join(sorted(missing))}.")
    writer.append({"kind": "end", "receive_ns": max(time.time_ns(), writer.previous_ns)})
    return {**counts, "interrupted": interrupted, "missing_snapshots": sorted(missing)}


def capture(dataset: Path, metadata: dict, seconds: float | None, *, refresh_catalog=None) -> dict:
    if seconds is not None and (not math.isfinite(seconds) or seconds <= 0):
        raise ValueError("Use a positive capture duration.")
    symbols = universe_symbols(metadata)
    book_only = tuple(item["instrument_name"] for item in metadata["instruments"]
                      if item.get("is_cbe_routed") or item.get("is_csr"))
    trade_symbols = tuple(symbol for symbol in symbols if symbol not in book_only)
    dataset.mkdir(parents=True)
    write_json(dataset / INSTRUMENTS_FILE, metadata)
    refresher = None
    if refresh_catalog is not None:
        def refresh_selection():
            return capture_refdata(refresh_catalog(), list(symbols))

        refresher = refresh_selection
    with HourlyWriter(dataset, metadata, refresher) as writer:
        counts = asyncio.run(capture_events(writer, symbols, trade_symbols, seconds))
    return {
        "tickers": symbols, "book_only_tickers": book_only, "hours_written": writer.partitions,
        "hourly_refdata_refreshes": writer.refdata_refreshes, "refdata_errors": writer.refdata_errors,
        **counts,
    }
