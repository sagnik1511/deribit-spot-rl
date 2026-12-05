from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
import unittest
from unittest.mock import Mock, patch

from bson.int64 import Int64

from dsrl.refdata_store import (
    RefdataStore, change_key, changed_fields, parse_timestamp, query_refdata, rebuild,
)

INITIAL = parse_timestamp("2025-01-01T00:00:00Z")
CHANGE = parse_timestamp("2025-01-01T00:01:00Z")
LATER = parse_timestamp("2025-01-01T00:02:00Z")
SYMBOL = "BTC_USDT"
METADATA = {"instrument_name": SYMBOL, "tick_size": 1, "state": "open", "optional": True}


def initialized() -> dict:
    stamp = change_key(INITIAL)
    return {"_id": SYMBOL, "init_at": stamp, "checked_at": stamp, "init": METADATA}


class RefdataStoreTests(unittest.TestCase):
    def test_initial_observation_saves_one_full_snapshot(self):
        collection = Mock()
        collection.find_one.return_value = None
        store = RefdataStore(collection)
        first = {"fetched_at": INITIAL.isoformat(), "instruments": [METADATA]}
        self.assertEqual(store.record(first)["inserted"], 1)
        collection.insert_one.assert_called_once_with(initialized())

    def test_changes_append_a_field_patch_with_an_atomic_watermark(self):
        collection = Mock()
        collection.find_one.return_value = initialized()
        collection.update_one.return_value.matched_count = 1
        store = RefdataStore(collection)
        changed = {"instrument_name": SYMBOL, "tick_size": 0.1, "state": "open"}
        stamp = change_key(CHANGE)
        self.assertEqual(store.record_instrument(changed, stamp), "changed")
        collection.update_one.assert_called_once_with(
            {"_id": SYMBOL, "checked_at": change_key(INITIAL)},
            {"$set": {"checked_at": stamp, stamp: {"set": {"tick_size": 0.1}, "unset": ["optional"]}}},
        )

    def test_identical_observation_creates_no_revision_and_rejects_older_updates(self):
        collection = Mock()
        collection.find_one.return_value = initialized()
        collection.update_one.return_value.matched_count = 1
        store = RefdataStore(collection)
        self.assertEqual(store.record_instrument(METADATA, change_key(CHANGE)), "unchanged")
        collection.update_one.assert_called_once_with(
            {"_id": SYMBOL, "checked_at": change_key(INITIAL)},
            {"$set": {"checked_at": change_key(CHANGE)}},
        )
        collection.reset_mock()
        collection.find_one.return_value = {**initialized(), "checked_at": change_key(LATER)}
        self.assertEqual(store.record_instrument({**METADATA, "state": "halted"}, change_key(CHANGE)),
                         "older_observations")
        collection.update_one.assert_not_called()

    def test_rebuild_stops_before_later_revisions(self):
        document = {
            **initialized(),
            change_key(LATER): {"set": {"state": "halted"}},
            change_key(CHANGE): {"set": {"tick_size": 0.1}, "unset": ["optional"]},
        }
        self.assertEqual(rebuild(document, change_key(INITIAL)), METADATA)
        self.assertEqual(rebuild(document, change_key(CHANGE)),
                         {"instrument_name": SYMBOL, "tick_size": 0.1, "state": "open"})

    def test_bson_integer_types_do_not_create_duplicate_revisions(self):
        before = {"timestamp": Int64(1_700_000_000_000), "flag": False}
        self.assertEqual(changed_fields(before, {"timestamp": 1_700_000_000_000, "flag": False}), {})
        self.assertEqual(changed_fields(before, {"timestamp": 1_700_000_000_000, "flag": 0}),
                         {"set": {"flag": 0}})

    def test_mongo_query_excludes_symbols_first_seen_after_cutoff(self):
        collection = Mock()
        collection.find.return_value.sort.return_value = [initialized()]
        self.assertEqual(RefdataStore(collection).catalog_at(CHANGE)["instruments"], [METADATA])
        collection.find.assert_called_once_with({"init_at": {"$lte": change_key(CHANGE)}})

    def test_current_reads_refresh_once_before_assembling_from_mongo(self):
        store = Mock()
        catalog = {"fetched_at": INITIAL.isoformat(), "instruments": [METADATA]}
        with (patch("dsrl.refdata_store.connect_refdata", return_value=nullcontext(store)),
              patch("dsrl.refdata_store.reference_data", return_value=catalog) as fetch):
            query_refdata()
        fetch.assert_called_once_with()
        store.record.assert_called_once_with(catalog)
        store.catalog_at.assert_called_once_with(INITIAL, [SYMBOL])

    def test_historical_reads_do_not_refresh_and_future_reads_stop_before_connecting(self):
        store = Mock()
        with (patch("dsrl.refdata_store.connect_refdata", return_value=nullcontext(store)) as connect,
              patch("dsrl.refdata_store.reference_data") as fetch):
            query_refdata(CHANGE)
            store.catalog_at.assert_called_once_with(CHANGE)
            fetch.assert_not_called()
            connect.reset_mock()
            with self.assertRaisesRegex(ValueError, "future timestamp"):
                query_refdata(datetime.now(timezone.utc) + timedelta(days=1))
            connect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
