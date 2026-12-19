import unittest

import numpy as np
import pandas as pd

from cryptolab.microstructure.cost_aware import (
    FEATURE_NAMES,
    Policy,
    causal_features,
    choose_candidate,
    fit_ridge,
    forecast_diagnostics,
    forward_targets,
    predict,
    second_bars,
    simulate_policy,
)


def bars_for_test(n=800, price=None):
    mid = np.full(n, 100.0) if price is None else np.asarray(price, dtype=float)
    return pd.DataFrame(
        {
            "bid": mid - 0.01,
            "ask": mid + 0.01,
            "mid": mid,
            "bid_size": np.full(n, 2.0),
            "ask_size": np.full(n, 1.0),
            "quote_ok": np.ones(n, dtype=bool),
        },
        index=np.arange(n, dtype=np.int64) * 1000 + 1765324800000,
    )


class FeatureTests(unittest.TestCase):
    def test_snapshot_is_strictly_before_boundary_and_whole_row(self):
        raw = pd.DataFrame(
            {
                "timestamp": [1000.0, 1500.0, 1999.0, 2000.0, 2000.0],
                "bid_p_0": [100.0, 101.0, 102.0, 103.0, 104.0],
                "ask_p_0": [101.0, 102.0, 103.0, 104.0, 105.0],
                "bid_s_0": [1.0, 2.0, 3.0, 4.0, 5.0],
                "ask_s_0": [1.0] * 5,
            }
        )
        bars = second_bars(raw)
        self.assertEqual(bars.loc[2000, "bid"], 102.0)
        self.assertEqual(bars.loc[2000, "bid_size"], 3.0)
        self.assertEqual(bars.loc[3000, "bid"], 104.0)
        with self.assertRaises(ValueError):
            second_bars(raw.astype({"timestamp": "float32"}))

    def test_long_gap_not_executable(self):
        raw = pd.DataFrame(
            {
                "timestamp": [1001.0, 20001.0],
                "bid_p_0": [100.0, 101.0],
                "ask_p_0": [101.0, 102.0],
                "bid_s_0": [1.0, 1.0],
                "ask_s_0": [1.0, 1.0],
            }
        )
        bars = second_bars(raw)
        self.assertFalse(bars.loc[10000, "quote_ok"])
        self.assertTrue(bars.loc[21000, "quote_ok"])

    def test_prefix_invariance_and_no_backfill(self):
        prices = 100 * np.exp(np.cumsum(np.random.default_rng(8).normal(0, 0.001, 800)))
        bars = bars_for_test(price=prices)
        features = causal_features(bars)
        self.assertTrue(features.iloc[:300].isna().all().all())
        pd.testing.assert_frame_equal(features.iloc[:500], causal_features(bars.iloc[:500]))
        changed = bars.copy()
        changed.loc[changed.index[500] :, ["bid", "ask", "mid"]] *= 2
        pd.testing.assert_frame_equal(features.iloc[:500], causal_features(changed).iloc[:500])

    def test_target_uses_delayed_entry_and_keeps_tail_missing(self):
        bars = bars_for_test(n=5, price=[100.0, 200.0, 220.0, 242.0, 300.0])
        targets = forward_targets(bars, 2)
        self.assertAlmostEqual(targets.iloc[0], np.log(242 / 200) * 10000)
        self.assertTrue(targets.iloc[-3:].isna().all())

    def test_training_scaler_uses_training_only_and_contract(self):
        rng = np.random.default_rng(5)
        bars = bars_for_test(n=2200, price=100 * np.exp(np.cumsum(rng.normal(0, 0.0001, 2200))))
        features = causal_features(bars)
        model = fit_ridge([(bars, features)], horizon=60)
        valid = np.isfinite(features.to_numpy()).all(axis=1) & forward_targets(bars, 60).notna()
        valid &= np.arange(len(features)) % 10 == 0
        np.testing.assert_allclose(model["mean"], features.loc[valid].mean().to_numpy())
        output = predict(model, features)
        np.testing.assert_allclose(
            output[:500], predict(model, features.iloc[:500]), equal_nan=True
        )
        with self.assertRaises(ValueError):
            predict(model, features[list(reversed(FEATURE_NAMES))])


class PolicyTests(unittest.TestCase):
    def test_diagnostics_distinguish_weak_forecasts_from_missing_data(self):
        bars = bars_for_test()
        diagnostics = forecast_diagnostics(bars, np.full(len(bars), 1.0), 60, Policy())
        self.assertEqual(diagnostics["valid_forecasts"], len(bars))
        self.assertEqual(diagnostics["max_absolute_forecast_bps"], 1.0)
        self.assertEqual(diagnostics["decisions_above_cost_hurdle"], 0)
        self.assertGreater(diagnostics["minimum_cost_hurdle_bps"], 15.0)
        self.assertIsNone(diagnostics["forecast_target_correlation"])

    def test_short_trades_and_missing_quotes(self):
        bars = bars_for_test(n=100)
        bars.loc[bars.index[:5], "quote_ok"] = False
        result = simulate_policy(bars, np.full(len(bars), -100.0), 10, Policy(max_trades=1))
        trade = result["trades"].iloc[0]
        self.assertEqual(trade["Side"], "SHORT")
        self.assertEqual(trade["Entry Tick"], 6)
        self.assertLess(trade.PnL, 0.0)
        self.assertGreater(trade.Costs, 0.0)
        self.assertAlmostEqual(result["equity"][-1] - 10000, trade.PnL)

    def test_cost_gate_rejects_subcost_and_cash_is_explicit(self):
        bars = bars_for_test()
        # Costs ~10 bps + spread 2 bps + safety margin 5 bps.
        result = simulate_policy(bars, np.full(len(bars), 16.0), 60)
        self.assertEqual(len(result["trades"]), 0)
        self.assertEqual(result["metrics"]["Final Equity"], 10000.0)
        cash = simulate_policy(bars, np.full(len(bars), 100.0), 60, enabled=False)
        self.assertEqual(cash["metrics"]["Total Trades"], 0)

    def test_latency_fixed_horizon_spread_fees_and_exposure(self):
        bars = bars_for_test(n=100)
        result = simulate_policy(
            bars, np.full(len(bars), 100.0), 10, Policy(max_trades=1, cooldown_seconds=0)
        )
        trade = result["trades"].iloc[0]
        self.assertEqual(trade["Entry Tick"], 1)
        self.assertEqual(trade["Exit Tick"], 11)
        self.assertLessEqual(trade["Quantity"] * trade["Entry Price"], 1000.0)
        expected = trade["Quantity"] * (trade["Exit Price"] - trade["Entry Price"])
        expected -= trade["Quantity"] * (trade["Entry Price"] + trade["Exit Price"]) * 0.0004
        self.assertAlmostEqual(trade.PnL, expected)
        self.assertGreater(trade.Costs, 0)
        self.assertAlmostEqual(result["equity"][-1] - 10000, trade.PnL)

    def test_future_does_not_change_positions_before_terminal_close(self):
        bars = bars_for_test(n=800)
        forecast = np.full(len(bars), 100.0)
        full = simulate_policy(bars, forecast, 60)
        prefix = simulate_policy(bars.iloc[:400], forecast[:400], 60)
        # Exclude terminal session boundary and its no-new-entry horizon.
        np.testing.assert_array_equal(full["signal"][:339], prefix["signal"][:339])
        np.testing.assert_allclose(full["equity"][:339], prefix["equity"][:339])

    def test_trade_cap_and_cooldown(self):
        result = simulate_policy(
            bars_for_test(), np.full(800, 100.0), 10, Policy(max_trades=3, cooldown_seconds=30)
        )
        trades = result["trades"]
        self.assertEqual(len(trades), 3)
        for before, after in zip(trades["Exit Tick"], trades["Entry Tick"].iloc[1:]):
            self.assertGreaterEqual(after - before, 30)

    def test_risk_halt_exits_next_usable_quote_and_stops_entries(self):
        prices = np.full(100, 100.0)
        prices[4:] = 70.0
        bars = bars_for_test(n=100, price=prices)
        bars.loc[bars.index[4:7], "quote_ok"] = False
        result = simulate_policy(bars, np.full(100, 100.0), 60, Policy(max_trades=10))
        self.assertTrue(result["halted"])
        self.assertEqual(len(result["trades"]), 1)
        self.assertEqual(result["trades"].iloc[0]["Exit Tick"], 7)
        self.assertEqual(result["trades"].iloc[0]["Exit Reason"], "risk_halt")
        self.assertLess(result["metrics"]["ROI"], -2.0)  # Gaps can overshoot the budget.

    def test_validation_rejects_losses_halts_and_insufficient_evidence(self):
        def candidate(pnls, count=10, halted=False):
            return dict(
                validation=[
                    dict(metrics={"Net PnL": p, "Total Trades": count}, halted=halted) for p in pnls
                ]
            )

        bad = [
            candidate([100, -1]),
            candidate([100, 100], count=1),
            candidate([100, 100], halted=True),
        ]
        self.assertIsNone(choose_candidate(bad))
        good = candidate([1, 2])
        self.assertIs(choose_candidate(bad + [good]), good)


if __name__ == "__main__":
    unittest.main()
