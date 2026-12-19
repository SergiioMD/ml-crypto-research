import unittest

import numpy as np
import pandas as pd

from cryptolab.afml.event_execution import (
    evaluate,
    purged_training,
    triple_barrier,
    uniqueness_weights,
)
from cryptolab.afml.event_features import (
    cusum_events,
    features,
    fractionally_difference,
    order_flow_imbalance,
    prepare_quotes,
)
from cryptolab.afml.run_events import choose_active


def raw_book(prices, spacing=1000):
    prices = np.asarray(prices, dtype=float)
    frame = pd.DataFrame({"timestamp": np.arange(len(prices)) * spacing + 1765324800000.0})
    for i in range(5):
        frame[f"bid_p_{i}"] = prices - 0.01 - i * 0.01
        frame[f"ask_p_{i}"] = prices + 0.01 + i * 0.01
        frame[f"bid_s_{i}"] = 2.0 + i
        frame[f"ask_s_{i}"] = 1.0 + i
    return frame


class EventFeatureTests(unittest.TestCase):
    def test_ofi_constant_quote_changes_and_price_move(self):
        result = order_flow_imbalance([100, 100, 101], [101, 101, 102], [2, 5, 4], [3, 2, 6])
        # Same price: +3 bid, -1 ask -> +4. Higher bid +4; higher ask removes old 2.
        np.testing.assert_array_equal(result, [0, 4, 6])

    def test_observation_and_execution_are_on_opposite_sides_of_clock(self):
        raw = raw_book(np.arange(20) + 100.0)
        bars, execution, _ = prepare_quotes(raw)
        first = execution.iloc[0]
        self.assertLess(first.source_timestamp, execution.index[0])
        self.assertGreaterEqual(first.fill_timestamp, execution.index[0] + 1000)
        self.assertEqual(first.bid, 99.99)
        self.assertEqual(first.fill_bid, 101.99)

    def test_features_cusum_and_fractional_difference_are_prefix_invariant(self):
        rng = np.random.default_rng(21)
        raw = raw_book(100 * np.exp(np.cumsum(rng.normal(0, 0.0003, 2500))))
        full, _, _ = prepare_quotes(raw)
        short, _, _ = prepare_quotes(raw.iloc[:1800])
        x, small = features(full), features(short)
        pd.testing.assert_frame_equal(x.loc[small.index], small)
        full_events = cusum_events(full, x)
        short_events = cusum_events(short, small)
        np.testing.assert_array_equal(full_events[full_events < len(short)], short_events)
        series = pd.Series(np.arange(200, dtype=float))
        np.testing.assert_allclose(
            fractionally_difference(series).iloc[:120],
            fractionally_difference(series.iloc[:120]),
            equal_nan=True,
        )
        self.assertFalse(any(name.startswith("fill_") for name in x))


class BarrierTests(unittest.TestCase):
    def test_profit_exit_has_latency_and_does_not_fill_at_barrier(self):
        prices = np.full(14, 100.0)
        prices[4:] = 110.0
        prices[6:] = 125.0
        _, execution, _ = prepare_quotes(raw_book(prices))
        decision = int(execution.index[0])
        outcome = triple_barrier(execution, decision, 1, 9, 20, 20)
        self.assertEqual(outcome["entry_ms"], decision + 1000)
        self.assertEqual(outcome["exit_ms"], decision + 5000)
        self.assertEqual(outcome["exit_reason"], "profit")
        self.assertGreater(outcome["exit_price"], 124.0)
        self.assertGreater(outcome["net_return"] * 10000, 20.0)

    def test_stop_gap_overshoots_and_future_after_exit_cannot_change_label(self):
        prices = np.full(14, 100.0)
        prices[4:] = 99.0
        prices[6:] = 90.0
        raw = raw_book(prices)
        _, execution, _ = prepare_quotes(raw)
        decision = int(execution.index[0])
        outcome = triple_barrier(execution, decision, 1, 9, 20, 20)
        self.assertEqual(outcome["exit_reason"], "stop")
        self.assertLess(outcome["net_return"] * 10000, -500)
        raw.loc[10:, ["bid_p_0", "ask_p_0"]] *= 5
        _, changed, _ = prepare_quotes(raw)
        self.assertEqual(outcome, triple_barrier(changed, decision, 1, 9, 20, 20))

    def test_short_costs_and_portfolio_reconcile(self):
        raw = raw_book(np.full(50, 100.0))
        _, execution, _ = prepare_quotes(raw)
        records = [
            triple_barrier(execution, int(execution.index[0]), -1, 10, 20, 20),
            triple_barrier(execution, int(execution.index[20]), 1, 10, 20, 20),
        ]
        events = pd.DataFrame(records)
        self.assertTrue((events.net_return < 0).all())
        result = evaluate(events, execution, cooldown=0)
        self.assertEqual(result["metrics"]["trades"], 2)
        self.assertAlmostEqual(result["ledger"].PnL.sum(), result["equity"][-1] - 10000)
        stress = evaluate(events, execution, cooldown=0, stress=True)
        self.assertLess(stress["metrics"]["net_pnl"], result["metrics"]["net_pnl"])

    def test_labels_never_control_entry_filter(self):
        raw = raw_book(np.linspace(100, 120, 50))
        _, execution, _ = prepare_quotes(raw)
        record = triple_barrier(execution, int(execution.index[0]), 1, 10, 20, 20)
        events = pd.DataFrame([record])
        accepted = evaluate(events, execution, scores=[0.7], threshold=0.6)
        events["target"] = 1 - events.target
        unchanged = evaluate(events, execution, scores=[0.7], threshold=0.6)
        self.assertEqual(accepted["metrics"], unchanged["metrics"])
        self.assertEqual(
            evaluate(events, execution, scores=[0.4], threshold=0.6)["metrics"]["trades"], 0
        )

    def test_uniqueness_and_interval_purge(self):
        events = pd.DataFrame(
            {"decision_ms": [0.0, 0.0, 5000.0], "exit_ms": [2000.0, 2000.0, 6000.0]}
        )
        np.testing.assert_allclose(uniqueness_weights(events), [0.5, 0.5, 1.0])
        selected = purged_training(events, 6000, gap_seconds=1)
        self.assertEqual(len(selected), 2)
        self.assertTrue((selected.exit_ms < 5000).all())

    def test_selection_requires_activity_and_aggregate_profit_not_every_day(self):
        def candidate(p, t, s, d):
            return dict(aggregate=dict(net_pnl=p, trades=t, cost_stress_pnl=s, positive_days=d))

        inactive = candidate(0, 0, 0, 0)
        winner = candidate(30, 12, 10, 2)
        loser = candidate(-10, 20, -30, 1)
        selected, qualified = choose_active([inactive, winner, loser])
        self.assertIs(selected, winner)
        self.assertTrue(qualified)
        selected, qualified = choose_active([inactive, loser])
        self.assertIs(selected, loser)
        self.assertFalse(qualified)


if __name__ == "__main__":
    unittest.main()
