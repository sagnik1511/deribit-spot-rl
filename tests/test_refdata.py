from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from dsrl.data import capture, write_json
from dsrl.refdata import define_universe, read_refdata, replay_symbols, universe_symbols


def spot(ticker: str, **overrides) -> dict:
    base, quote = ticker.split("_")
    return {"instrument_name": ticker, "kind": "spot", "state": "open",
            "base_currency": base, "quote_currency": quote, **overrides}


CATALOG = {
    "fetched_at": "2025-01-01T00:00:00Z",
    "instruments": [
        spot("BTC_USDT"),
        spot("ETH_USDT"),
        spot("BTC_USDC", is_cbe_routed=True),
        spot("ETH_BTC"),
    ],
}


class RefdataTests(unittest.TestCase):
    def test_selection_preserves_requested_order_and_catalog_timestamp(self):
        universe = define_universe(CATALOG, [" eth_usdt ", "btc_usdt"])
        self.assertEqual(universe_symbols(universe), ("ETH_USDT", "BTC_USDT"))
        self.assertEqual(universe["instruments"], CATALOG["instruments"][:2][::-1])
        self.assertEqual(universe["fetched_at"], CATALOG["fetched_at"])

    def test_rejects_invalid_ticker_lists(self):
        cases = [
            ([], "at least one ticker"),
            (["BTC_USDT", "btc_usdt"], "list each ticker once"),
            (["MISSING_USDT"], "Unknown Deribit spot tickers"),
            (["BTC_USDC"], "Deribit-native"),
            (["BTC_USDT", "ETH_BTC"], "single common quote currency"),
        ]
        for tickers, message in cases:
            with self.subTest(tickers=tickers), self.assertRaisesRegex(ValueError, message):
                define_universe(CATALOG, tickers)

    def test_capture_archives_the_refdata_used_for_subscription_and_replay(self):
        tickers = ("ETH_USDT", "BTC_USDT")
        universe = define_universe(CATALOG, list(tickers))
        with TemporaryDirectory() as root:
            dataset = Path(root) / "capture"
            with patch("dsrl.data.capture_events", return_value={"snapshot": 2}) as collect:
                result = capture(dataset, universe, 1)
            self.assertEqual(collect.await_args.args[1], tickers)
            self.assertEqual(result["tickers"], tickers)
            self.assertEqual(read_refdata(dataset / "instruments.json"), universe)
            self.assertEqual(replay_symbols(dataset, ()), tickers)
            with self.assertRaisesRegex(ValueError, "conflicts"):
                replay_symbols(dataset, tickers[::-1])

    def test_legacy_captures_still_resolve_the_universe_from_config(self):
        tickers = ("ETH_USDT",)
        with TemporaryDirectory() as root:
            dataset = Path(root)
            write_json(dataset / "instruments.json", CATALOG)
            self.assertEqual(replay_symbols(dataset, tickers), tickers)
            with self.assertRaisesRegex(ValueError, "legacy dataset"):
                replay_symbols(dataset, ())


if __name__ == "__main__":
    unittest.main()
