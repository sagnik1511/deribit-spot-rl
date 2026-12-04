"""Deribit instrument discovery and the ordered ticker universe."""

from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
from urllib.request import urlopen

REFERENCE_URL = "https://www.deribit.com/api/v2/public/get_instruments"
INSTRUMENTS_FILE = "instruments.json"
UNIVERSE_VERSION = 1


def reference_data() -> dict:
    url = f"{REFERENCE_URL}?currency=any&kind=spot&expired=false"
    with urlopen(url, timeout=15) as response:
        payload = json.load(response)
    if "result" not in payload:
        raise ValueError(f"Deribit instrument request failed: {payload}")
    return {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "instruments": [item for item in payload["result"] if item["kind"] == "spot"],
    }


def read_refdata(path: Path, *, parse_float=float) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle, parse_float=parse_float)


def define_universe(catalog: dict, tickers: list[str]) -> dict:
    names = [ticker.strip().upper() for ticker in tickers]
    if not names or "" in names or len(set(names)) != len(names):
        raise ValueError("Choose at least one ticker and list each ticker once.")
    by_name = {item["instrument_name"]: item for item in catalog["instruments"]}
    unknown = [name for name in names if name not in by_name]
    if unknown:
        raise ValueError(f"Unknown Deribit spot tickers: {', '.join(unknown)}.")
    universe = {
        "universe_version": UNIVERSE_VERSION,
        "fetched_at": catalog["fetched_at"],
        "instruments": [by_name[name] for name in names],
    }
    universe_symbols(universe)
    return universe


def universe_symbols(universe: dict) -> tuple[str, ...]:
    if universe.get("universe_version") != UNIVERSE_VERSION:
        raise ValueError("Expected a ticker universe created with dsrl refdata.")
    instruments = universe["instruments"]
    names = tuple(item["instrument_name"] for item in instruments)
    if not names or len(set(names)) != len(names):
        raise ValueError("The refdata universe must contain unique tickers.")
    unsupported = [
        item["instrument_name"] for item in instruments
        if (item["kind"] != "spot" or item.get("state") != "open"
            or item.get("is_cbe_routed") or item.get("is_csr"))
    ]
    if unsupported:
        raise ValueError(f"Select open, Deribit-native spot tickers: {', '.join(unsupported)}.")
    validate_portfolio_pairs(
        [item["base_currency"] for item in instruments],
        [item["quote_currency"] for item in instruments],
    )
    return names


def validate_portfolio_pairs(bases: list[str], quotes: list[str]) -> None:
    unique_bases = set(bases)
    unique_quotes = set(quotes)
    if len(unique_quotes) != 1 or unique_bases & unique_quotes or len(unique_bases) != len(bases):
        raise ValueError("Use distinct base currencies and a single common quote currency.")


def replay_symbols(dataset: Path, configured: tuple[str, ...]) -> tuple[str, ...]:
    metadata = read_refdata(dataset / INSTRUMENTS_FILE, parse_float=Decimal)
    if "universe_version" not in metadata:
        if not configured:
            raise ValueError("A legacy dataset needs [universe].symbols in its replay config.")
        return configured
    symbols = universe_symbols(metadata)
    if configured and configured != symbols:
        raise ValueError("Config [universe].symbols conflicts with the dataset refdata. Remove it.")
    return symbols
