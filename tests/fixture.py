"""Generate a synthetic two-asset recording for smoke testing."""

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dsrl.data import EventWriter, write_json
from dsrl.refdata import capture_refdata
from dsrl.replay import MS, utc_ns

SYMBOLS = ("AAA_USDC", "BBB_USDC")
START = datetime(2025, 1, 1, tzinfo=timezone.utc)


def create_fixture(dataset: Path, config: Path) -> None:
    dataset.mkdir(parents=True)
    instruments = [
        {"kind": "spot", "instrument_name": symbol, "base_currency": symbol.split("_")[0],
         "quote_currency": "USDC", "tick_size": "0.01", "min_trade_amount": "0.01",
         "state": "open"}
        for symbol in SYMBOLS
    ]
    catalog = {"fetched_at": START.isoformat(), "instruments": instruments}
    write_json(dataset / "instruments.json", capture_refdata(catalog, list(SYMBOLS)))
    start_ns = utc_ns(START.isoformat())
    with EventWriter(dataset / "events.parquet") as writer:
        for tick in range(12 * 48 + 1):
            time_ns = start_ns + tick * 5000 * MS
            for index, symbol in enumerate(SYMBOLS):
                mid_cents = 10000 + 7 * tick if index == 0 else 22000 - 5 * tick
                event = {
                    "kind": "snapshot" if tick == 0 else "change",
                    "symbol": symbol,
                    "receive_ns": time_ns,
                    "exchange_ms": time_ns // MS,
                    "change_id": tick + 1,
                    "previous_id": tick or None,
                }
                for side, offset in (("bids", -2), ("asks", 2)):
                    level = {"action": "new", "price": str((mid_cents + offset) / 100), "size": "100"}
                    previous_price = mid_cents - (7 if index == 0 else -5) + offset
                    if tick:
                        event[side] = [
                            {"action": "delete", "price": str(previous_price / 100), "size": "0"},
                            level,
                        ]
                    else:
                        event[side] = [level]
                writer.append(event)
                writer.append({
                    "kind": "trade", "symbol": symbol, "receive_ns": time_ns,
                    "exchange_ms": time_ns // MS, "price": str(mid_cents / 100), "size": "0.5",
                    "direction": "buy", "trade_id": f"{index}-{tick}",
                })

    dates = [(START + timedelta(minutes=minute)).isoformat() for minute in (0, 24, 36, 48)]
    config.write_text(f'''[splits]
start = "{dates[0]}"
validation = "{dates[1]}"
test = "{dates[2]}"
end = "{dates[3]}"

[execution]
initial_cash = "1000"
decision_ms = 60000
latency_ms = 100
stale_ms = 5000
depth = 5
max_weight = 0.60
deadband = 0.01
limit_bps = "10"
fee_bps = "10"
''', encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    create_fixture(args.dataset, args.config)
