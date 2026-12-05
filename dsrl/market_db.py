"""Import finalized market data into a local chDB database."""

from contextlib import contextmanager
import json
from pathlib import Path
from time import sleep

import pyarrow.parquet as pq

from .data import HOUR_NS, capture_started_at, stream_files

DEFAULT_MARKET_DB = Path("data/chdb/market")
LEVELS = "Array(Tuple(action Nullable(String), price Nullable(String), size Nullable(String)))"
SCHEMAS = {
    "quotes": {
        "change_id": "Nullable(Int64)",
        "previous_id": "Nullable(Int64)",
        "bids": LEVELS,
        "asks": LEVELS,
        "book_updated_ns": "Nullable(Int64)",
    },
    "trades": {
        "price": "Nullable(String)",
        "size": "Nullable(String)",
        "direction": "Nullable(String)",
        "trade_id": "Nullable(String)",
        "trade_sequence": "Nullable(Int64)",
    },
}


@contextmanager
def database(path: Path, *, readonly=False):
    import fcntl

    try:
        from chdb import session
    except ImportError as exc:
        raise ImportError("Install the optional chDB support with pip install -e '.[chdb]'.") from exc

    path = path.resolve()
    if readonly and not path.is_dir():
        raise ValueError(f"No chDB database at {path}. Import a recording first.")
    path.parent.mkdir(parents=True, exist_ok=True)
    # The engine takes an exclusive process lock even for a read-only session.
    with path.with_name(f".{path.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        connection = str(path) + ("?mode=ro" if readonly else "")
        try:
            with session.Session(connection) as db:
                yield db
        except RuntimeError as exc:
            raise ValueError(f"chDB: {exc}") from exc


def create_tables(db):
    for stream, fields in SCHEMAS.items():
        columns = ", ".join(f"{name} {kind}" for name, kind in fields.items())
        db.query(f"""
            CREATE TABLE IF NOT EXISTS market_{stream} (
                capture_id UInt64,
                hour_slot UInt64,
                kind LowCardinality(String),
                symbol LowCardinality(String),
                receive_ns Int64,
                receive_time DateTime64(9, 'UTC') ALIAS fromUnixTimestamp64Nano(receive_ns, 'UTC'),
                exchange_ms Nullable(Int64),
                {columns}
            ) ENGINE = MergeTree
            PARTITION BY (capture_id, hour_slot)
            ORDER BY (symbol, receive_ns, capture_id)
        """)


def partition_files(pairs):
    for quote, trade in pairs:
        with pq.ParquetFile(quote) as book:
            count = book.metadata.num_rows
            if not count:
                with pq.ParquetFile(trade) as trades:
                    if trades.metadata.num_rows:
                        raise ValueError(f"Trade partition has no quote timestamps: {trade}")
                continue
            first = book.read_row_group(0, columns=["receive_ns"]).column(0)[0].as_py()
            last = book.read_row_group(book.num_row_groups - 1, columns=["receive_ns"]).column(0)[-1].as_py()
            if first // HOUR_NS != last // HOUR_NS:
                raise ValueError(f"Expected an hourly Parquet pair, got multiple UTC hours in {quote}.")
        yield first // HOUR_NS, quote, trade


def import_file(db, stream, path, capture_id, hour_slot):
    with pq.ParquetFile(path) as source:
        metadata = source.schema_arrow.metadata or {}
        count = source.metadata.num_rows
        if metadata.get(b"dsrl_stream") != stream.encode() or metadata.get(b"dsrl_event_format") != b"2":
            raise ValueError(f"Unsupported market data schema in {path}.")
        available = set(source.schema_arrow.names)

    table = f"market_{stream}"
    params = {"capture": capture_id, "hour": hour_slot}
    partition = "({capture:UInt64}, {hour:UInt64})"
    existing = db.query(f"""
        SELECT count() FROM {table}
        WHERE capture_id = {{capture:UInt64}} AND hour_slot = {{hour:UInt64}}
    """, params=params)
    if int(str(existing)) == count:
        return 0
    if not count:
        raise ValueError(f"{path} is empty but a partition is already loaded for this source.")

    stage = f"_load_{stream}"
    fields = SCHEMAS[stream]
    names = ", ".join(fields)
    values = ", ".join(name if name in available else f"CAST(NULL AS {kind})"
                       for name, kind in fields.items())
    db.query(f"CREATE TABLE IF NOT EXISTS {stage} AS {table}")
    db.query(f"TRUNCATE TABLE {stage}")
    db.query(f"""
        INSERT INTO {stage} (capture_id, hour_slot, kind, symbol, receive_ns, exchange_ms, {names})
        SELECT {{capture:UInt64}}, {{hour:UInt64}}, assumeNotNull(kind), ifNull(symbol, ''),
               assumeNotNull(receive_ns), exchange_ms, {values}
        FROM file({{path:String}}, Parquet)
    """, params={**params, "path": str(path)})
    if int(str(db.query(f"SELECT count() FROM {stage}"))) != count:
        raise ValueError(f"chDB import count did not match the Parquet metadata for {path}.")
    db.query(f"ALTER TABLE {table} REPLACE PARTITION {partition} FROM {stage}", params=params)
    db.query(f"TRUNCATE TABLE {stage}")
    return count


def ingest_pairs(dataset, path, pairs):
    counts = {"quotes": 0, "trades": 0}
    with database(path) as db:
        create_tables(db)
        for hour_slot, quote, trade in partition_files(pairs):
            capture_id = int(dataset.name)
            counts["quotes"] += import_file(db, "quotes", quote, capture_id, hour_slot)
            counts["trades"] += import_file(db, "trades", trade, capture_id, hour_slot)
    return {"capture_id": dataset.name, "database": str(path.resolve()),
            "finalized_hours_checked": len(pairs), "rows_imported": counts}


def ingest(dataset: Path, path: Path, *, follow=False):
    dataset = dataset.resolve()
    capture_started_at(dataset)
    if not follow:
        pairs = stream_files(dataset)
        if not pairs:
            raise ValueError(f"No finalized market data hours in {dataset}.")
        return ingest_pairs(dataset, path, pairs)

    seen = set()
    try:
        while True:
            pairs = [pair for pair in stream_files(dataset) if pair not in seen]
            if pairs:
                report = ingest_pairs(dataset, path, pairs)
                seen.update(pairs)
                print(json.dumps(report), flush=True)
            sleep(15)
    except KeyboardInterrupt:
        return None


def query(path: Path, sql: str) -> str:
    with database(path, readonly=True) as db:
        return str(db.query(sql, "PrettyCompact"))
