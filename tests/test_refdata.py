from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from dsrl.cli import main
from dsrl.data import capture, write_json
from dsrl.refdata import (
    capture_refdata, read_refdata, replay_symbols, universe_symbols, validate_policy_symbols,
)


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

    def test_capture_archives_its_selection_and_only_requests_supported_trades(self):
        tickers = ("BTC_USDC", "ETH_USDT", "BTC_USDT")
        universe = capture_refdata(CATALOG, list(tickers))
        with TemporaryDirectory() as root:
            dataset = Path(root) / "capture"
            with patch("dsrl.data.capture_events", return_value={"snapshot": 3}) as collect:
                result = capture(dataset, universe, 1)
            self.assertEqual(collect.await_args.args[1:3], (tickers, ("ETH_USDT", "BTC_USDT")))
            self.assertEqual(result["tickers"], tickers)
            self.assertEqual(result["book_only_tickers"], ("BTC_USDC",))
            self.assertEqual(read_refdata(dataset / "instruments.json"), universe)
            self.assertEqual(replay_symbols(dataset, ["BTC_USDT", "ETH_USDT"], ()),
                             ("BTC_USDT", "ETH_USDT"))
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
