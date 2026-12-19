import unittest

import numpy as np
import pandas as pd

from cryptolab.afml.candle_engine import (
    candle_features,
    candle_outcome,
    evaluate_candles,
    sample_events,
)
from cryptolab.afml.download_klines import normalize_candles
from cryptolab.afml.run_candles import select_model


def candles(n=3000):
    rng = np.random.default_rng(77)
    opens = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    closes = opens * np.exp(rng.normal(0, 0.0002, n))
    return pd.DataFrame(
        {
            "open": opens,
            "close": closes,
            "high": np.maximum(opens, closes) * 1.001,
            "low": np.minimum(opens, closes) * 0.999,
            "volume": np.ones(n) * 100,
            "quote_volume": opens * 100,
            "trades": np.full(n, 20),
            "taker_buy_quote_volume": opens * 50,
            "taker_buy_volume": np.full(n, 50),
        },
        index=1735689600000 + np.arange(n) * 300000,
    )


class CandleTests(unittest.TestCase):
    def test_archive_units_and_partial_candles(self):
        raw = candles(3).reset_index(names="open_time")
        raw["close_time"] = raw.open_time + 299999
        raw["ignore"] = 0
        raw.loc[1, "close_time"] -= 1000
        raw["open_time"] *= 1000
        raw["close_time"] = raw.close_time * 1000 + 999
        normalized = normalize_candles(raw, "2025-01")
        self.assertEqual(len(normalized), 2)
        self.assertEqual(normalized.attrs["incomplete_candles_dropped"], 1)
        self.assertEqual(normalized.open_time.iloc[0], 1735689600000)

    def test_prefix_features_and_events(self):
        frame = candles(4000)
        full = candle_features(frame)
        prefix = candle_features(frame.iloc[:3000])
        pd.testing.assert_frame_equal(full.iloc[:3000], prefix)
        events = sample_events(frame, full)
        np.testing.assert_array_equal(
            events[events < 3000], sample_events(frame.iloc[:3000], prefix)
        )
        self.assertTrue(full.iloc[:2016].isna().all().all())

    def test_delayed_stop_fill_and_gap(self):
        frame = candles(20)
        frame[["open", "close", "high", "low"]] = 100.0
        frame.iloc[2, frame.columns.get_loc("close")] = 98.0
        frame.iloc[4, frame.columns.get_loc("open")] = 90.0
        outcome = candle_outcome(frame, 0, 10, 30.0)
        self.assertEqual(outcome["entry_i"], 2)
        self.assertEqual(outcome["exit_i"], 4)
        self.assertEqual(outcome["exit_reason"], "stop")
        self.assertLess(outcome["net_return"], -0.09)
        frame.iloc[4, frame.columns.get_loc("open")] = np.nan
        frame.iloc[5, frame.columns.get_loc("open")] = 85.0
        delayed = candle_outcome(frame, 0, 10, 30.0)
        self.assertEqual(delayed["exit_i"], 5)
        self.assertLess(delayed["net_return"], outcome["net_return"])

    def test_no_intrabar_or_exact_barrier_fill_claim(self):
        frame = candles(20)
        frame[["open", "close"]] = 100.0
        frame["high"] = 200.0
        frame["low"] = 1.0
        outcome = candle_outcome(frame, 0, 10, 30.0)
        self.assertEqual(outcome["exit_reason"], "time")
        self.assertEqual(outcome["exit_i"], 12)
        self.assertLess(outcome["net_return"], 0)

    def test_missing_entry_cancels_and_unknown_tail_is_excluded(self):
        frame = candles(20)
        frame.iloc[2, frame.columns.get_loc("open")] = np.nan
        self.assertIsNone(candle_outcome(frame, 0, 10, 30))
        self.assertIsNone(candle_outcome(frame, 15, 10, 30))

    def test_accounting_continuous_capital_and_cost_stress(self):
        frame = candles(70)
        first = candle_outcome(frame, 0, 10, 10000.0)
        second = candle_outcome(frame, 25, 10, 10000.0)
        events = pd.DataFrame([first, second])
        result = evaluate_candles(events, frame)
        self.assertEqual(result["metrics"]["trades"], 2)
        self.assertAlmostEqual(result["ledger"].pnl.sum(), result["metrics"]["net_pnl"])
        self.assertAlmostEqual(
            sum(result["metrics"]["monthly_pnl"].values()), result["metrics"]["net_pnl"]
        )
        stress = evaluate_candles(events, frame, stress=True)
        self.assertLess(stress["metrics"]["net_pnl"], result["metrics"]["net_pnl"])
        self.assertLessEqual(
            (result["ledger"].quantity * result["ledger"].entry_price).iloc[0], 1000.0
        )

    def test_monthly_mark_belongs_to_candle_month(self):
        frame = candles(12)
        frame.index = (
            pd.date_range("2025-01-31 23:00", periods=12, freq="5min", tz="UTC").astype("int64")
            // 10**6
        )
        result = evaluate_candles(pd.DataFrame(columns=["entry_i", "exit_i"]), frame)
        self.assertEqual(list(result["metrics"]["monthly_pnl"]), ["2025-01"])

    def test_model_selection_excludes_cash_and_unfiltered_primary(self):
        def item(variant, pnl, trades, stress):
            return dict(
                variant=variant,
                metrics=dict(
                    net_pnl=pnl, trades=trades, monthly_pnl={str(i): 1 for i in range(12)}
                ),
                stress=dict(net_pnl=stress),
            )

        primary = item("primary", 1000, 100, 900)
        chosen = item("meta_050", 10, 40, 5)
        selected, qualified = select_model([primary, chosen, item("meta_060", 0, 0, 0)])
        self.assertIs(selected, chosen)
        self.assertTrue(qualified)


if __name__ == "__main__":
    unittest.main()
