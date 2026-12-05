"""MongoDB storage for Deribit spot metadata and point-in-time reads."""

from contextlib import contextmanager
from datetime import datetime, timezone
import os

from pymongo import MongoClient
from pymongo.errors import DuplicateKeyError, PyMongoError

from .refdata import reference_data

DEFAULT_URI = "mongodb://127.0.0.1:27017"
DEFAULT_DATABASE = "dsrl"
COLLECTION = "refdata"
METADATA_FIELDS = {"_id", "init_at", "checked_at", "init"}


def parse_timestamp(value: str) -> datetime:
    timestamp = datetime.fromisoformat(value)
    if timestamp.tzinfo is None:
        raise ValueError("Refdata timestamps require a timezone, such as 2026-12-05T03:00:00Z.")
    return timestamp.astimezone(timezone.utc)


def change_key(timestamp: datetime) -> str:
    # MongoDB field paths use dots. This UTC key is sortable and has no dots.
    return timestamp.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S_%fZ")


def rebuild(document: dict, cutoff: str) -> dict:
    metadata = document["init"].copy()
    for stamp in sorted(document.keys() - METADATA_FIELDS):
        if stamp > cutoff:
            break
        patch = document[stamp]
        metadata.update(patch.get("set", {}))
        for field in patch.get("unset", ()):
            metadata.pop(field, None)
    return metadata


def changed_fields(previous: dict, observed: dict) -> dict:
    patch = {}
    changes = {
        field: value for field, value in observed.items()
        if (field not in previous or previous[field] != value
            or isinstance(previous[field], bool) != isinstance(value, bool))
    }
    removed = sorted(previous.keys() - observed.keys())
    if changes:
        patch["set"] = changes
    if removed:
        patch["unset"] = removed
    return patch


class RefdataStore:
    def __init__(self, collection):
        self.collection = collection

    def record(self, catalog: dict) -> dict[str, int]:
        instruments = catalog["instruments"]
        names = [item["instrument_name"] for item in instruments]
        if not names or len(set(names)) != len(names):
            raise ValueError("Expected a nonempty Deribit catalog with unique instrument names.")
        stamp = change_key(parse_timestamp(catalog["fetched_at"]))
        counts = {"inserted": 0, "changed": 0, "unchanged": 0, "older_observations": 0}
        for item in instruments:
            outcome = self.record_instrument(item, stamp)
            counts[outcome] += 1
        return counts

    def record_instrument(self, metadata: dict, stamp: str) -> str:
        symbol = metadata["instrument_name"]
        while True:
            document = self.collection.find_one({"_id": symbol})
            if document is None:
                try:
                    self.collection.insert_one({
                        "_id": symbol, "init_at": stamp, "checked_at": stamp, "init": metadata,
                    })
                except DuplicateKeyError:
                    continue
                return "inserted"
            checked_at = document["checked_at"]
            if stamp <= checked_at:
                return "older_observations" if stamp < checked_at else "unchanged"

            patch = changed_fields(rebuild(document, checked_at), metadata)
            updates = {"checked_at": stamp}
            if patch:
                updates[stamp] = patch
            # Advance the observation watermark even after a no-op so a delayed refresh
            # cannot append an older revision. Only real changes create a history entry.
            result = self.collection.update_one(
                {"_id": symbol, "checked_at": checked_at}, {"$set": updates},
            )
            if result.matched_count:
                return "changed" if patch else "unchanged"

    def catalog_at(self, when: datetime, symbols: list[str] | None = None) -> dict:
        cutoff = change_key(when)
        query = {"init_at": {"$lte": cutoff}}
        if symbols is not None:
            query["_id"] = {"$in": symbols}
        items = [rebuild(document, cutoff) for document in self.collection.find(query).sort("_id", 1)]
        return {"fetched_at": when.astimezone(timezone.utc).isoformat(), "instruments": items}


@contextmanager
def connect_refdata():
    uri = os.environ.get("DSRL_MONGO_URI", DEFAULT_URI)
    database = os.environ.get("DSRL_MONGO_DATABASE", DEFAULT_DATABASE)
    try:
        with MongoClient(uri, serverSelectionTimeoutMS=4000, timeoutMS=8000) as client:
            collection = client[database][COLLECTION]
            # Avoid fetching from the exchange when the local database is unavailable.
            client.admin.command("ping")
            yield RefdataStore(collection)
    except PyMongoError as exc:
        raise OSError("MongoDB refdata request failed. Check the server and DSRL_MONGO_URI.") from exc


def query_refdata(as_of: datetime | None = None) -> tuple[dict, dict]:
    if as_of is not None and as_of > datetime.now(timezone.utc):
        raise ValueError("Refdata cannot be queried for a future timestamp.")
    with connect_refdata() as store:
        if as_of is not None:
            return store.catalog_at(as_of), {}
        observed = reference_data()
        stats = store.record(observed)
        when = parse_timestamp(observed["fetched_at"])
        symbols = [item["instrument_name"] for item in observed["instruments"]]
        return store.catalog_at(when, symbols), stats
