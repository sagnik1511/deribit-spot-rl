from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from dsrl.cli import main
from dsrl.data import capture, capture_folder, write_json
from dsrl.refdata import (
    capture_refdata, read_refdata, replay_symbols, universe_symbols, validate_policy_symbols,
)
from dsrl.replay import D, instrument_specs, replay_reference, utc_ns


def spot(ticker: str, state: str = "open", **overrides) -> dict:
    base, quote = ticker.split("_")
    return {"instrument_name": ticker, "kind": "spot", "state": state,
            "base_currency": base, "quote_currency": quote, **overrides}


CATALOG = {
    "fetched_at": "2025-01-01T00:00:00Z",
    "instruments": [
        spot("BTC_USDT"),
        spot("ETH_USDT"),
        spot("BTC_USDC", is_cbe_routed=True),
        spot("ETH_BTC", state="halted"),
    ],
}


class RefdataTests(unittest.TestCase):
    def test_refdata_command_writes_the_entire_spot_catalog(self):
        with TemporaryDirectory() as root:
            output = Path(root) / "catalog.json"
            with (patch("sys.argv", ["dsrl", "refdata", "--output", str(output)]),
                  patch("dsrl.cli.query_refdata", return_value=(CATALOG, {})),
                  redirect_stdout(StringIO())):
                main()
            self.assertEqual(read_refdata(output), CATALOG)

    def test_capture_cli_accepts_a_comma_separated_symbol_list(self):
        argv = ["dsrl", "capture", "--symbols", "eth_usdt, BTC_USDT", "--seconds", "2600"]
        with (patch("sys.argv", argv),
              patch("dsrl.cli.query_refdata", return_value=(CATALOG, {})),
              patch("dsrl.cli.capture", return_value={}) as record,
              redirect_stdout(StringIO())):
            main()
        _, metadata, seconds = record.call_args.args
        self.assertEqual(universe_symbols(metadata), ("ETH_USDT", "BTC_USDT"))
        self.assertEqual(seconds, 2600)

    def test_capture_selection_preserves_requested_order_and_catalog_timestamp(self):
        universe = capture_refdata(CATALOG, [" eth_usdt ", "btc_usdt"])
        self.assertEqual(universe_symbols(universe), ("ETH_USDT", "BTC_USDT"))
        self.assertEqual(universe["instruments"], CATALOG["instruments"][:2][::-1])
        self.assertEqual(universe["fetched_at"], CATALOG["fetched_at"])

    def test_rejects_invalid_capture_ticker_lists(self):
        cases = [
            ([], "at least one ticker"),
            (["BTC_USDT", "btc_usdt"], "list each ticker once"),
            (["MISSING_USDT"], "missing from the instrument metadata"),
            (["ETH_BTC"], "not open"),
        ]
        for tickers, message in cases:
            with self.subTest(tickers=tickers), self.assertRaisesRegex(ValueError, message):
                capture_refdata(CATALOG, tickers)

    def test_capture_archives_streams_and_symbol_names_under_a_timestamped_run(self):
        tickers = ("BTC_USDC", "ETH_USDT", "BTC_USDT")
        universe = capture_refdata(CATALOG, list(tickers))
        with TemporaryDirectory() as root:
            root = Path(root)
            run_id = utc_ns("2025-01-01T00:07:00Z") + 321
            dataset = root / "20250101-00-07" / str(run_id)

            async def record(writer, symbols, trade_symbols, duration):
                writer.append({"kind": "reset", "receive_ns": run_id})
                return {"snapshot": 0}

            with (patch("dsrl.data.capture_events", side_effect=record) as collect,
                  patch("dsrl.data.time.time_ns", return_value=run_id)):
                result = capture(root, universe, 1)
            self.assertEqual(collect.await_args.args[1:3], (tickers, ("ETH_USDT", "BTC_USDT")))
            self.assertEqual(result["tickers"], tickers)
            self.assertEqual(result["book_only_tickers"], ("BTC_USDC",))
            self.assertEqual(result["dataset"], str(dataset.resolve()))
            self.assertEqual(set(entry.name for entry in dataset.iterdir()),
                             {"trade.parquet", "quote.parquet", "symbols.json"})
            self.assertEqual(json.loads((dataset / "symbols.json").read_text()), list(tickers))

    def test_replay_validates_requested_symbols_against_the_list_without_reordering(self):
        with TemporaryDirectory() as root:
            dataset = Path(root)
            write_json(dataset / "symbols.json", ["BTC_USDT", "ETH_USDT"])
            self.assertEqual(replay_symbols(dataset, ("eth_usdt", "BTC_USDT"), ()),
                             ("ETH_USDT", "BTC_USDT"))
            self.assertEqual(replay_symbols(dataset, ["BTC_USDT"], ()), ("BTC_USDT",))
            with self.assertRaisesRegex(ValueError, "Tickers not listed in this capture: ETH_BTC"):
                replay_symbols(dataset, ["BTC_USDT", "ETH_BTC"], ())
            with self.assertRaisesRegex(ValueError, "with --symbol"):
                replay_symbols(dataset, None, ())

    def test_replay_resolves_ordered_metadata_from_mongo_at_the_run_id(self):
        run_id = utc_ns("2025-01-01T00:07:00.123456Z") + 789
        tickers = ("ETH_USDT", "BTC_USDT")
        items = [{**item, "tick_size": 0.1, "min_trade_amount": 0.0001}
                 for item in CATALOG["instruments"][:2]]
        with TemporaryDirectory() as root:
            dataset = capture_folder(Path(root), run_id)
            dataset.mkdir(parents=True)
            self.assertEqual(replay_symbols(dataset, list(tickers), ()), tickers)
            with patch("dsrl.replay.query_refdata", return_value=({"instruments": items}, {})) as query:
                metadata, digest = replay_reference(dataset, tickers)
                self.assertEqual(query.call_args.args[0].isoformat(), "2025-01-01T00:07:00.123456+00:00")
                self.assertEqual(instrument_specs(metadata)[0].price_tick, D("0.1"))
                self.assertEqual([item["instrument_name"] for item in metadata], list(tickers))
                self.assertNotEqual(replay_reference(dataset, tickers[::-1])[1], digest)
                with self.assertRaisesRegex(ValueError, "MongoDB refdata at capture start"):
                    replay_reference(dataset, ("ETH_BTC",))

    def test_legacy_recording_still_checks_its_archived_tickers(self):
        with TemporaryDirectory() as root:
            dataset = Path(root)
            write_json(dataset / "instruments.json", capture_refdata(CATALOG, ["BTC_USDT"]))
            with self.assertRaisesRegex(ValueError, "missing from the instrument metadata"):
                replay_symbols(dataset, ["ETH_BTC"], ())

    def test_existing_recordings_can_supply_symbols_to_older_local_scripts(self):
        tickers = ("ETH_USDT",)
        with TemporaryDirectory() as root:
            dataset = Path(root)
            write_json(dataset / "instruments.json", CATALOG)
            self.assertEqual(replay_symbols(dataset, None, tickers), tickers)
            with self.assertRaisesRegex(ValueError, "archived with the capture"):
                replay_symbols(dataset, None, ())

    def test_ppo_checkpoint_requires_the_same_ticker_order(self):
        tickers = ["ETH_USDT", "BTC_USDT"]
        validate_policy_symbols(tickers, tuple(tickers))
        with self.assertRaisesRegex(ValueError, "requires this ticker order: ETH_USDT, BTC_USDT"):
            validate_policy_symbols(tickers, tuple(reversed(tickers)))


if __name__ == "__main__":
    unittest.main()
