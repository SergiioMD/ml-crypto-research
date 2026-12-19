import unittest

import numpy as np
import pandas as pd
from test_candles import candles

from cryptolab.afml.candle_engine import candle_outcome
from cryptolab.afml.download_meme_data import normalize_funding
from cryptolab.afml.meme_config import COSTS
from cryptolab.afml.meme_engine import evaluate, feature_panel, funding_features, signal
from cryptolab.afml.run_candles import block_bootstrap
from cryptolab.afml.run_memes import choose


def funding(frame):
    stamps = frame.index.to_numpy()[::96]
    return pd.DataFrame(
        dict(
            calc_time=stamps,
            funding_interval_hours=np.full(len(stamps), 8),
            last_funding_rate=np.sin(np.arange(len(stamps))) * 0.0003,
        )
    )


class MemeTests(unittest.TestCase):
    def test_settled_funding_is_never_observable_before_publication_delay(self):
        times = np.arange(0, 16) * 300000
        f = pd.DataFrame(
            dict(
                calc_time=[600000, 1800000],
                funding_interval_hours=[8, 4],
                last_funding_rate=[0.001, -0.002],
            )
        )
        x = funding_features(times, f)
        self.assertEqual(x.funding_known.iloc[1], 0)  # Close 600k, rate only available at 900k.
        self.assertEqual(x.funding_8h_bps.iloc[2], 10)
        self.assertEqual(x.funding_8h_bps.iloc[5], 10)
        self.assertEqual(x.funding_8h_bps.iloc[6], -40)
        changed = f.copy()
        changed.loc[1, "last_funding_rate"] = 0.1
        pd.testing.assert_frame_equal(x.iloc[:6], funding_features(times, changed).iloc[:6])

    def test_funding_staleness_is_explicit_and_no_backfill(self):
        frame = candles(200)
        f = funding(frame).iloc[:1]
        x = funding_features(frame.index, f)
        self.assertEqual(x.funding_known.iloc[-1], 0)
        self.assertEqual(x.funding_8h_bps.iloc[-1], 0)

    def test_funding_archive_schema_timestamps_and_intervals(self):
        frame = candles(300)
        f = funding(frame)
        self.assertEqual(len(normalize_funding(f, "2025-01")), len(f))
        with self.assertRaises(ValueError):
            normalize_funding(f, "2024-12")
        f.loc[0, "funding_interval_hours"] = 0
        with self.assertRaises(ValueError):
            normalize_funding(f, "2025-01")

    def test_sector_features_are_prefix_invariant_and_have_no_price_level(self):
        btc = candles(4000)
        bars = {"A": btc.copy(), "B": btc.copy()}
        bars["B"]["close"] *= np.exp(np.sin(np.arange(len(btc)) / 30) * 0.01)
        f = {s: funding(b) for s, b in bars.items()}
        full, schemas = feature_panel(bars, btc, f)
        prefix, _ = feature_panel({s: b.iloc[:3000] for s, b in bars.items()}, btc.iloc[:3000], f)
        for s in bars:
            pd.testing.assert_frame_equal(full[s].iloc[:3000], prefix[s])
        self.assertNotIn("fracdiff_logprice", schemas["market"])
        self.assertNotIn("funding_8h_bps", schemas["market"])
        self.assertIn("funding_8h_bps", schemas["funding"])

    def test_one_account_never_stacks_simultaneous_assets(self):
        frame = candles(60)
        first = candle_outcome(frame, 0, 10, 10000.0, COSTS)
        second = dict(first)
        first.update(symbol="A", primary_score=1.0, bar_quote_volume=1e6)
        second.update(symbol="B", primary_score=2.0, bar_quote_volume=1e6)
        result = evaluate(pd.DataFrame([first, second]), {"A": frame, "B": frame})
        self.assertEqual(result["metrics"]["trades"], 1)
        self.assertEqual(result["ledger"].symbol.iloc[0], "B")
        self.assertLessEqual(result["ledger"].quantity.iloc[0] * first["entry_price"], 100.0)
        self.assertAlmostEqual(result["metrics"]["net_pnl"], result["ledger"].pnl.sum())
        self.assertAlmostEqual(
            result["metrics"]["net_pnl"], sum(result["metrics"]["monthly_pnl"].values())
        )

    def test_model_priority_never_uses_realized_label_and_liquidity_caps_order(self):
        frame = candles(70)
        trade = candle_outcome(frame, 0, 10, 10000.0, COSTS)
        a = dict(trade, symbol="A", primary_score=100.0, bar_quote_volume=10000.0)
        b = dict(trade, symbol="B", primary_score=1.0, bar_quote_volume=10000.0)
        events = pd.DataFrame([a, b])
        result = evaluate(events, {"A": frame, "B": frame}, scores=[16.0, 20.0])
        self.assertEqual(result["ledger"].symbol.iloc[0], "B")
        self.assertAlmostEqual(result["ledger"].entry_budget.iloc[0], 10.0)
        events["target"] = 1 - events.target
        same = evaluate(events, {"A": frame, "B": frame}, scores=[16.0, 20.0])
        self.assertEqual(result["ledger"].symbol.tolist(), same["ledger"].symbol.tolist())
        stress = evaluate(events, {"A": frame, "B": frame}, scores=[16.0, 20.0], stress=True)
        self.assertLess(stress["metrics"]["net_pnl"], same["metrics"]["net_pnl"])

    def test_funding_rule_requires_known_rate(self):
        row = pd.Series(
            dict(
                day_quote_volume=2e6,
                bar_quote_volume=20000,
                funding_known=0,
                funding_8h_bps=-10,
                ret_12=2,
                flow_1=0.1,
            )
        )
        self.assertFalse(signal("negative_funding_rebound", row))
        row.funding_known = 1
        self.assertTrue(signal("negative_funding_rebound", row))

    def test_bootstrap_respects_small_initial_capital(self):
        frame = pd.DataFrame(
            dict(timestamp=1735689600000 + np.arange(20) * 86400000, equity=np.full(20, 200.0))
        )
        result = block_bootstrap(frame, capital=200.0)
        self.assertEqual(result["mean_daily_return"], 0)
        self.assertEqual(result["mean_daily_return_95pct"], [0.0, 0.0])

    def test_selection_does_not_accept_excessive_drawdown_or_empty_cash(self):
        def item(net, trades, dd):
            return dict(
                metrics=dict(trades=trades, net_pnl=net, max_drawdown_quote=dd),
                positive_months=7,
                worst_half_pnl=net / 3,
                stress=dict(net_pnl=net / 2),
            )

        acceptable = item(10, 80, 20)
        selected, qualified = choose([item(100, 100, 60), item(0, 0, 0), acceptable])
        self.assertIs(selected, acceptable)
        self.assertTrue(qualified)


if __name__ == "__main__":
    unittest.main()
