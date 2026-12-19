import unittest
from decimal import Decimal

import numpy as np
import pandas as pd
from test_candles import candles

from cryptolab.afml.candle_engine import RETAIL_COSTS, CandleCosts, candle_outcome, evaluate_candles
from cryptolab.afml.download_klines import normalize_candles
from cryptolab.afml.market_context import context_features
from cryptolab.afml.probe_markets import depth_cost
from cryptolab.afml.retail_wallet import MarketRules, replay
from cryptolab.afml.run_expected_value import fit_model, predict_model, select


def rules(step=".001", minimum="5"):
    return MarketRules(
        Decimal(step), Decimal(step), Decimal("9000"), Decimal(minimum), Decimal("1000000"), 0
    )


class RetailTests(unittest.TestCase):
    def test_context_is_prefix_invariant_and_gaps_are_not_filled(self):
        btc = candles(5000)
        eth = candles(5000)
        eth["close"] = eth.close * (1 + np.sin(np.arange(len(eth)) / 50) * 0.02)
        full = context_features(btc, eth)
        prefix = context_features(btc.iloc[:3500], eth.iloc[:3500])
        pd.testing.assert_frame_equal(full.iloc[:3500], prefix)
        eth = eth.drop(eth.index[2500])
        missing = context_features(btc, eth)
        self.assertTrue(missing.iloc[2500:4517].isna().all().all())
        self.assertTrue(missing.iloc[4517].notna().all())

    def test_costs_reach_labels_stops_and_portfolio_and_cannot_be_mixed(self):
        frame = candles(30)
        frame[["open", "close", "high", "low"]] = 100.0
        low = candle_outcome(frame, 0, 12, 15.0, CandleCosts(fee=0))
        high = candle_outcome(frame, 0, 12, 15.0, RETAIL_COSTS)
        self.assertEqual(low["exit_reason"], "time")
        self.assertEqual(high["exit_reason"], "stop")
        self.assertLess(high["net_return"], low["net_return"])
        events = pd.DataFrame([high])
        with self.assertRaisesRegex(ValueError, "costs differ"):
            evaluate_candles(events, frame)
        result = evaluate_candles(events, frame, costs=RETAIL_COSTS)
        self.assertAlmostEqual(result["metrics"]["net_pnl"], result["ledger"].pnl.sum())
        with self.assertRaises(ValueError):
            CandleCosts(fee=float("nan"))

    def test_payoff_model_distinguishes_magnitude_from_win_rate(self):
        n = 120
        events = pd.DataFrame(
            dict(
                x=np.zeros(n),
                risk_bps=np.full(n, 100.0),
                target=np.arange(n) % 2,
                net_return=np.tile([-0.01, 0.10], n // 2),
                decision_i=np.arange(n) * 10,
                exit_i=np.arange(n) * 10 + 2,
            )
        )
        value = fit_model(events, ["x"], "value")
        classifier = fit_model(events, ["x"], "classifier")
        self.assertAlmostEqual(
            predict_model(value, events.iloc[:1], ["x"], "value")[0], 450.0, places=5
        )
        self.assertAlmostEqual(
            predict_model(classifier, events.iloc[:1], ["x"], "classifier")[0], 0.5
        )

    def test_selection_prefers_consistent_halves_and_requires_activity(self):
        def candidate(net, worst, trades=80):
            return dict(
                metrics=dict(net_pnl=net, trades=trades),
                positive_months=7,
                worst_half_pnl=worst,
                stress=dict(net_pnl=net - 10),
            )

        robust = candidate(30, 10)
        chosen, qualified = select([candidate(200, -5), robust, candidate(100, 45, 10)])
        self.assertIs(chosen, robust)
        self.assertTrue(qualified)

    def test_exchange_market_filters_and_decimal_rounding(self):
        symbol = dict(
            status="TRADING",
            orderTypes=["MARKET"],
            filters=[
                dict(filterType="LOT_SIZE", minQty=".001", maxQty="100", stepSize=".002"),
                dict(filterType="MARKET_LOT_SIZE", minQty="0", maxQty="20", stepSize=".003"),
                dict(
                    filterType="NOTIONAL",
                    minNotional="5",
                    maxNotional="10",
                    applyMinToMarket=True,
                    applyMaxToMarket=False,
                    avgPriceMins=5,
                ),
            ],
        )
        market = MarketRules.from_symbol(symbol)
        self.assertEqual(market.step, Decimal(".006"))
        self.assertEqual(market.floor_quantity(0.017999999), Decimal(".012"))
        self.assertFalse(market.accepts(0.006, 100))
        self.assertFalse(market.accepts(0.061, 100))
        self.assertTrue(market.accepts(0.12, 100))

    def test_wallet_base_fee_dust_and_cash_conservation(self):
        frame = candles(50)
        frame[["open", "close", "high", "low"]] = 100.0
        trades = pd.DataFrame(
            [
                candle_outcome(frame, 0, 10, 10000.0, RETAIL_COSTS),
                candle_outcome(frame, 25, 10, 10000.0, RETAIL_COSTS),
            ]
        )
        result = replay(
            trades, frame, rules(), initial=100.0, fraction=0.2, start_ms=int(frame.index[0])
        )
        book = result["ledger"]
        metrics = result["metrics"]
        self.assertEqual(metrics["completed_exits"], 2)
        self.assertGreater(metrics["residual_base"], 0)
        self.assertAlmostEqual(
            100 - book.cash_spent.sum() + book.sale_proceeds.sum(), metrics["final_cash"]
        )
        self.assertAlmostEqual(
            book.quantity_bought.sum() * 0.999 - book.quantity_sold.sum(), metrics["residual_base"]
        )
        self.assertAlmostEqual(
            metrics["indicative_equity"], metrics["final_cash"] + metrics["residual_base"] * 100
        )
        self.assertLess(metrics["net_marked_pnl"], 0)

    def test_minimum_entry_rejection_does_not_invent_trade(self):
        frame = candles(30)
        trades = pd.DataFrame([candle_outcome(frame, 0, 10, 10000.0, RETAIL_COSTS)])
        result = replay(trades, frame, rules(), initial=20.0, fraction=0.1)
        self.assertEqual(result["metrics"]["trades"], 0)
        self.assertEqual(result["metrics"]["final_cash"], 20)
        self.assertEqual(result["rejections"].reason.iloc[0], "entry_filters")

    def test_rejected_exit_retains_inventory_and_halts_buys(self):
        frame = candles(30)
        frame[["open", "close", "high", "low"]] = 100.0
        frame.loc[frame.index[4] :, ["open", "close", "high", "low"]] = 1.0
        trade = candle_outcome(frame, 0, 10, 10000.0, RETAIL_COSTS)
        result = replay(pd.DataFrame([trade]), frame, rules(), initial=100.0, fraction=0.1)
        self.assertEqual(result["metrics"]["completed_exits"], 0)
        self.assertTrue(result["metrics"]["entry_lock"])
        self.assertGreater(result["metrics"]["residual_base"], 0.09)
        self.assertLess(result["metrics"]["indicative_equity"], 92)

    def test_absolute_drawdown_lock_can_overshoot_and_blocks_later_entries(self):
        frame = candles(70)
        frame[["open", "close", "high", "low"]] = 100.0
        frame.iloc[3, frame.columns.get_loc("close")] = 80.0
        frame.iloc[5, frame.columns.get_loc("open")] = 50.0
        trades = pd.DataFrame(
            [
                candle_outcome(frame, 0, 12, 10000.0, RETAIL_COSTS),
                candle_outcome(frame, 30, 10, 10000.0, RETAIL_COSTS),
            ]
        )
        result = replay(trades, frame, rules(), initial=100.0, fraction=1.0, loss_limit=10.0)
        self.assertEqual(result["metrics"]["trades"], 1)
        self.assertEqual(result["ledger"].exit_reason.iloc[0], "drawdown_request")
        self.assertEqual(result["ledger"].exit_i.iloc[0], 5)
        self.assertLess(result["metrics"]["net_marked_pnl"], -40)
        self.assertTrue(result["metrics"]["entry_lock"])

    def test_archive_rejects_impossible_taker_volume(self):
        raw = candles(3).reset_index(names="open_time")
        raw["close_time"] = raw.open_time + 299999
        raw["ignore"] = 0
        raw["taker_buy_quote_volume"] = raw.quote_volume * 2
        with self.assertRaisesRegex(ValueError, "taker volume"):
            normalize_candles(raw, "2025-01")

    def test_depth_cost_consumes_multiple_levels_and_marks_insufficient_depth(self):
        book = dict(asks=[["100", "1"], ["110", "1"]], bids=[["99", "2"]])
        result = depth_cost(book, 210)
        self.assertTrue(result["covered"])
        self.assertAlmostEqual(result["roundtrip_book_cost_bps"], (1 - 198 / 210) * 10000)
        self.assertFalse(depth_cost(book, 300)["covered"])


if __name__ == "__main__":
    unittest.main()
