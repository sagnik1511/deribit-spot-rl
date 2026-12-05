from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pyarrow.parquet as pq

from dsrl.candles import export_candles
from dsrl.portfolio import action_weights, baseline, Order, Portfolio
from dsrl.replay import Book, D, load_instruments, Quote, replay_window, Settings
from tests.fixture import SYMBOLS, create_fixture


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        root = Path(cls.temp.name)
        cls.dataset, cls.config = root / "events", root / "replay.toml"
        create_fixture(cls.dataset, cls.config)
        cls.settings = Settings.load(cls.config, cls.dataset, SYMBOLS)
        cls.instruments = load_instruments(cls.dataset, cls.settings.symbols)

    def test_gap_invalidates_until_new_snapshot(self):
        book = Book()
        snapshot = {"kind": "snapshot", "change_id": 1, "receive_ns": 10,
                    "bids": [{"action": "new", "price": "99", "size": "1"}],
                    "asks": [{"action": "new", "price": "101", "size": "1"}]}
        book.apply(snapshot)
        self.assertIsNotNone(book.view(10, 10, 1))
        book.apply({**snapshot, "kind": "change", "previous_id": 2, "change_id": 3})
        self.assertIsNone(book.view(10, 10, 1))
        book.apply({**snapshot, "kind": "change", "previous_id": 3, "change_id": 4})
        self.assertIsNone(book.view(10, 10, 1))
        book.apply(snapshot)
        self.assertIsNotNone(book.view(10, 10, 1))
        self.assertIsNone(book.view(21, 10, 1))

    def test_replay_is_deterministic_with_chronological_windows(self):
        train = replay_window(self.dataset, self.settings, "train")
        self.assertEqual(len(train), 24)
        self.assertEqual(train[-1].close.at_ns, self.settings.validation - 1)
        test = replay_window(self.dataset, self.settings, "test")
        self.assertEqual(len(test), 12)
        self.assertEqual(test[0].decision.at_ns, self.settings.test)
        self.assertEqual(test[0].execution.at_ns - test[0].decision.at_ns, 100_000_000)
        results = []
        for _ in range(2):
            portfolio = Portfolio(self.instruments, self.settings)
            for index, step in enumerate(test):
                portfolio.step(step, baseline("equal-weight", step, 0.6, index))
            results.append((portfolio.summary(), portfolio.decisions, portfolio.orders))
        self.assertEqual(*results)
        self.assertEqual(results[0][0]["full_fills"], 2)
        self.assertGreater(results[0][0]["fees"], 0)

    def test_partial_fill_and_exact_fee(self):
        portfolio = Portfolio(self.instruments, self.settings)
        step = replay_window(self.dataset, self.settings, "test")[0]
        quote = Quote((), ((D("100"), D("2")), (D("101"), D("2")), (D("104"), D("4"))))
        arrival = replace(step.execution, quotes=(quote, None))
        portfolio.execute(Order(0, "buy", D("6"), D("102")), replace(step, execution=arrival))
        self.assertEqual(portfolio.cash, D("597.598"))
        self.assertEqual(portfolio.holdings[0], D("4"))
        self.assertEqual(portfolio.orders[0]["status"], "partial")

    def test_execution_uses_only_book_updates_before_arrival(self):
        settings = replace(self.settings, latency_ms=5500)
        step = replay_window(self.dataset, settings, "test")[0]
        decision_ask = step.decision.quotes[0].asks[0][0]
        arrival_ask = step.execution.quotes[0].asks[0][0]
        self.assertEqual(arrival_ask - decision_ask, D("0.07"))
        self.assertGreater(step.close.quotes[0].asks[0][0], arrival_ask)

    def test_trade_candles(self):
        output = Path(self.temp.name) / "candles.parquet"
        self.assertEqual(export_candles(self.dataset, output, 1), 98)
        first = pq.read_table(output).to_pylist()[0]
        self.assertEqual((first["symbol"], first["trades"]), ("AAA_USDC", 12))
        self.assertEqual((D(first["open"]), D(first["close"]), D(first["volume"])),
                         (D("100"), D("100.77"), D("6")))

    def test_limit_caps_and_cash_reservation(self):
        portfolio = Portfolio(self.instruments, self.settings)
        step = replay_window(self.dataset, self.settings, "test")[0]
        weights = action_weights(np.array([1, -1, -1]), 0.6)
        self.assertAlmostEqual(weights[0], 0.6)
        self.assertAlmostEqual(float(weights.sum()), 1)
        orders = portfolio.propose_orders(step.decision, np.array([0.50, 0.50, 0.0]))
        self.assertGreaterEqual(portfolio.cash, sum(o.quantity * o.limit for o in orders)
                                * (1 + self.settings.fee_rate))
        quote = Quote((), ((orders[0].limit + D("0.01"), D("200")),))
        arrival = replace(step.execution, quotes=(quote, None))
        portfolio.execute(orders[0], replace(step, execution=arrival))
        self.assertEqual(portfolio.orders[0]["status"], "no_cross")
        self.assertEqual(portfolio.cash, self.settings.initial_cash)


if __name__ == "__main__":
    unittest.main()
