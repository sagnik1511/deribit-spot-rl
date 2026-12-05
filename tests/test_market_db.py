"""Optional integration checks for the embedded market database."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from dsrl.data import HOUR_NS, HourlyWriter, capture_folder
from dsrl.market_db import database, ingest, query


@unittest.skipUnless(find_spec("chdb"), "Install the chDB extra to test market history.")
class MarketDatabaseTests(unittest.TestCase):
    def test_reimports_only_new_finalized_hours(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            hour_slot = 500_000
            started = hour_slot * HOUR_NS + 1
            capture = capture_folder(root, started)
            storage = root / "market"
            with HourlyWriter(capture, ("BTC_USDT",)) as writer:
                writer.append({
                    "kind": "snapshot", "symbol": "BTC_USDT", "receive_ns": started,
                    "change_id": 1, "previous_id": None,
                    "bids": [{"action": "new", "price": "999", "size": "1"}],
                    "asks": [{"action": "new", "price": "1001", "size": "1"}],
                })
                with self.assertRaisesRegex(ValueError, "No finalized"):
                    ingest(capture, storage)
                next_hour = (hour_slot + 1) * HOUR_NS
                writer.advance(next_hour)
                self.assertEqual(ingest(capture, storage)["rows_imported"], {"quotes": 2, "trades": 0})
                writer.append({
                    "kind": "trade", "symbol": "BTC_USDT", "receive_ns": next_hour + 1,
                    "price": "1001", "size": "0.01", "trade_id": "one",
                })

            self.assertEqual(ingest(capture, storage)["rows_imported"], {"quotes": 1, "trades": 1})
            self.assertEqual(ingest(capture, storage)["rows_imported"], {"quotes": 0, "trades": 0})
            with database(storage, readonly=True) as db:
                self.assertEqual(int(str(db.query("SELECT count() FROM market_quotes"))), 3)
                self.assertEqual(int(str(db.query("SELECT count() FROM market_trades"))), 1)
            self.assertIn("BTC_USDT", query(storage, "SELECT symbol FROM market_trades"))
