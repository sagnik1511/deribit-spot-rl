"""Deribit spot reference data and run-specific ticker selection."""

from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
from urllib.request import urlopen

REFERENCE_URL = "https://www.deribit.com/api/v2/public/get_instruments"
INSTRUMENTS_FILE = "instruments.json"
CAPTURE_SYMBOLS_FILE = "symbols.json"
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


def normalize_symbols(tickers: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    names = tuple(ticker.strip().upper() for ticker in tickers)
    if not names or "" in names or len(set(names)) != len(names):
        raise ValueError("Choose at least one ticker and list each ticker once.")
    return names


def select_instruments(metadata: dict, tickers: list[str] | tuple[str, ...]) -> list[dict]:
    names = normalize_symbols(tickers)
    by_name = {item["instrument_name"]: item for item in metadata["instruments"]
               if item["kind"] == "spot"}
    unknown = [name for name in names if name not in by_name]
    if unknown:
        raise ValueError(f"Deribit spot tickers missing from the instrument metadata: {', '.join(unknown)}.")
    return [by_name[name] for name in names]


def capture_refdata(catalog: dict, tickers: list[str]) -> dict:
    instruments = select_instruments(catalog, tickers)
    unavailable = [item["instrument_name"] for item in instruments if item.get("state") != "open"]
    if unavailable:
        raise ValueError(f"Spot tickers are not open in this catalog: {', '.join(unavailable)}.")
    return {
        "universe_version": UNIVERSE_VERSION,
        "fetched_at": catalog["fetched_at"],
        "instruments": instruments,
    }


def universe_symbols(universe: dict) -> tuple[str, ...]:
    if universe.get("universe_version") != UNIVERSE_VERSION:
        raise ValueError("Expected selected instrument metadata archived with the capture.")
    instruments = universe["instruments"]
    names = tuple(item["instrument_name"] for item in instruments)
    if not names or len(set(names)) != len(names):
        raise ValueError("The refdata universe must contain unique tickers.")
    return names


def validate_portfolio_pairs(bases: list[str], quotes: list[str], *, mixed: bool = False) -> None:
    unique_bases = set(bases)
    unique_quotes = set(quotes)
    if unique_bases & unique_quotes or len(unique_bases) != len(bases):
        raise ValueError("Use distinct base currencies that are separate from the quote currencies.")
    if not mixed and len(unique_quotes) != 1:
        raise ValueError("Use a single common quote currency or configure [cash] for separate balances.")


def replay_symbols(dataset: Path, requested: list[str] | tuple[str, ...] | None,
                   configured: tuple[str, ...]) -> tuple[str, ...]:
    archive = dataset / INSTRUMENTS_FILE
    if not archive.is_file():
        if requested is None:
            raise ValueError("Specify the capture's tickers with --symbol.")
        names = normalize_symbols(requested)
        manifest = dataset / CAPTURE_SYMBOLS_FILE
        if manifest.is_file():
            with manifest.open(encoding="utf-8") as handle:
                captured = json.load(handle)
            if not isinstance(captured, list) or not all(isinstance(name, str) for name in captured):
                raise ValueError(f"Expected an array of ticker names in {manifest}.")
            available = set(normalize_symbols(captured))
            missing = [name for name in names if name not in available]
            if missing:
                raise ValueError(f"Tickers not listed in this capture: {', '.join(missing)}.")
        return names
    metadata = read_refdata(archive, parse_float=Decimal)
    tickers = requested
    if tickers is None:
        # Local scripts from before the CLI required explicit symbols still use these inputs.
        tickers = configured or universe_symbols(metadata)
    return tuple(item["instrument_name"] for item in select_instruments(metadata, tickers))


def validate_policy_symbols(saved_tickers: list[str] | None, requested: tuple[str, ...]) -> None:
    if not saved_tickers:
        raise ValueError("This PPO checkpoint has no saved tickers. Retrain with explicit --symbol flags.")
    if tuple(saved_tickers) != requested:
        expected = ", ".join(saved_tickers)
        actual = ", ".join(requested)
        raise ValueError(f"PPO checkpoint requires this ticker order: {expected}. Received: {actual}.")
