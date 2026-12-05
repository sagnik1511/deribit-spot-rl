import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import pyarrow.parquet as pq

from dsrl.candles import export_candles
from dsrl.cli import experiment_signature
from dsrl.data import HourlyWriter, hour_partitions, maintain_hours, read_events, write_json
from dsrl.orderbook import Book
from dsrl.refdata import read_refdata
from dsrl.replay import Settings, replay_window, utc_ns
from tests.fixture import SYMBOLS, create_fixture

BOUNDARY = utc_ns("2025-01-02T00:00:00Z")
SYMBOL = "BTC_USDT"
REFDATA = {
    "universe_version": 1,
    "fetched_at": "2025-01-01T23:58:00Z",
    "instruments": [{"instrument_name": SYMBOL}],
}


def event(kind: str, timestamp: int, **fields) -> dict:
    return {"kind": kind, "receive_ns": timestamp, "symbol": SYMBOL, **fields}


def snapshot(timestamp: int) -> dict:
    return event(
        "snapshot", timestamp, change_id=10, exchange_ms=timestamp // 1_000_000,
        bids=[{"action": "new", "price": "99", "size": "2"}],
        asks=[{"action": "new", "price": "101", "size": "3"}],
    )


class HourlyCaptureTests(unittest.TestCase):
    def test_rotation_at_utc_midnight_keeps_streams_separate_and_preserves_book_age(self):
        with TemporaryDirectory() as temp:
            dataset = Path(temp)
            first = dataset / "date=2025-01-01/hour=23"
            second = dataset / "date=2025-01-02/hour=00"
            last_quote = BOUNDARY - 2_000_000_000
            with HourlyWriter(dataset, REFDATA) as writer:
                writer.append(snapshot(last_quote))
                writer.append(event("trade", BOUNDARY - 10, exchange_ms=last_quote // 1_000_000,
                                    trade_id="test", price="101", size="0.2"))
                writer.append(event("change", BOUNDARY + 100, previous_id=10, change_id=11,
                                    bids=[], asks=[{"action": "change", "price": "101", "size": "4"}]))
                self.assertEqual(hour_partitions(dataset), (first,))
                self.assertTrue((second.with_suffix(".partial") / "instruments.json").is_file())
                writer.append(event("end", BOUNDARY + 1_000))
            self.assertEqual(hour_partitions(dataset), (first, second))
            self.assertEqual(hour_partitions(dataset, BOUNDARY), (first,))
            self.assertEqual([row["kind"] for row in read_events(dataset, stream="quotes")],
                             ["snapshot", "end", "snapshot", "change", "end"])
            trades = list(read_events(dataset, stream="trades"))
            self.assertEqual([row["trade_id"] for row in trades], ["test"])
            self.assertEqual(pq.ParquetFile(second / "trades.parquet").metadata.num_rows, 0)

            rows = list(read_events(second, stream="quotes"))
            self.assertEqual(rows[0]["book_updated_ns"], last_quote)
            book = Book()
            book.apply(rows[0])
            self.assertIsNone(book.view(BOUNDARY, 500_000_000, 5))
            book.apply(rows[1])
            self.assertEqual(str(book.view(BOUNDARY + 100, 500_000_000, 5).asks[0][1]), "4")

    def test_hourly_and_legacy_data_produce_equivalent_replay_and_candles(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            legacy = root / "legacy"
            hourly = root / "hourly"
            config = root / "config.toml"
            create_fixture(legacy, config)
            metadata = read_refdata(legacy / "instruments.json")
            hourly.mkdir()
            write_json(hourly / "instruments.json", metadata)
            settings = Settings.load(config, legacy, SYMBOLS)
            with HourlyWriter(hourly, metadata) as writer:
                for row in read_events(legacy):
                    writer.append(row)
            baseline = replay_window(legacy, settings, "test")
            converted = replay_window(hourly, settings, "test")
            self.assertEqual([step.close.marks for step in baseline], [step.close.marks for step in converted])
            self.assertEqual([step.execution.quotes for step in baseline],
                             [step.execution.quotes for step in converted])
            self.assertEqual(export_candles(hourly, root / "candles.parquet", 1), 98)

    def test_fingerprint_ignores_finalized_hours_beyond_the_experiment(self):
        with TemporaryDirectory() as temp:
            dataset = Path(temp)
            config = dataset / "scope.toml"
            config.write_text("[splits]\n")
            write_json(dataset / "instruments.json", REFDATA)
            with HourlyWriter(dataset, REFDATA) as writer:
                writer.append(snapshot(BOUNDARY - 1_000))
                writer.advance(BOUNDARY)
                signature = experiment_signature(dataset, config, BOUNDARY)
                writer.append(event("end", BOUNDARY + 1_000))
            self.assertEqual(experiment_signature(dataset, config, BOUNDARY), signature)
            self.assertNotEqual(experiment_signature(dataset, config, BOUNDARY + 2_000), signature)


class HourlyMaintenanceTests(unittest.IsolatedAsyncioTestCase):
    async def test_idle_stream_still_rotates_and_refreshes_once_at_the_boundary(self):
        with TemporaryDirectory() as temp:
            dataset = Path(temp)
            fresh = {**REFDATA, "fetched_at": "2025-01-02T00:00:01Z"}
            refresh = Mock(return_value=fresh)
            refreshed = asyncio.Event()

            async def run_once(function):
                result = function()
                refreshed.set()
                return result

            with HourlyWriter(dataset, REFDATA, refresh) as writer:
                writer.append(snapshot(BOUNDARY - 1_000))
                with (patch("dsrl.data.time.time_ns", return_value=BOUNDARY),
                      patch("dsrl.data.asyncio.to_thread", side_effect=run_once)):
                    task = asyncio.create_task(maintain_hours(writer))
                    try:
                        await asyncio.wait_for(refreshed.wait(), timeout=1)
                        refresh.assert_called_once_with()
                        self.assertEqual(writer.refdata_refreshes, 1)
                        self.assertEqual(writer.partitions, 1)
                        self.assertEqual(writer.metadata, fresh)
                    finally:
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                writer.append(event("end", BOUNDARY + 1_000))


if __name__ == "__main__":
    unittest.main()
