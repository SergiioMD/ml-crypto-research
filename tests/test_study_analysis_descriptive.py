"""Gate A analysis, descriptive statistics on synthetic candles and swaps."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _puerta_a_synth import (  # noqa: E402
    SwapBuilder,
    candle,
    candle_meta,
    cohort_entry,
    floor_price,
    initial_price,
)

from cryptolab.solana.study.analysis import descriptive, h1  # noqa: E402

T0 = 1_780_000_020
WEEK = "2026-W22"
PF = float(floor_price())
P0 = float(initial_price())


def summary(rows, *, observed_until=None, state="complete"):
    entry = cohort_entry("P", WEEK, t0=T0)
    meta = candle_meta("P", WEEK, T0, observed_until=observed_until, state=state)
    return descriptive.candle_pool_summary(entry, pd.DataFrame(rows), meta)


class CandleSummaryTests(unittest.TestCase):
    def test_initial_price_before_the_first_candle(self) -> None:
        s = summary([candle(T0 + 400, PF * 1.0)])
        self.assertEqual(s["status"], "ok")
        self.assertFalse(s["at_floor"]["1m"])  # no candle ended yet: initial price
        self.assertFalse(s["at_floor"]["5m"])  # the candle ends at T0 + 460
        self.assertTrue(s["at_floor"]["15m"])
        self.assertTrue(s["at_floor"]["14d"])
        self.assertEqual(s["time_to_floor_s"], 460)

    def test_censored_horizons_are_marked(self) -> None:
        s = summary([candle(T0 + 400, PF * 1.0)], observed_until=T0 + 7_200)
        self.assertTrue(s["at_floor"]["60m"])
        self.assertIsNone(s["at_floor"]["6h"])
        self.assertIsNone(s["at_floor"]["14d"])

    def test_peak_multiples_of_the_initial_price(self) -> None:
        s = summary([candle(T0, P0 * 1.2, high=P0 * 5.5)])
        self.assertEqual(s["peak_above"], {"2x": True, "5x": True, "10x": False})
        self.assertIsNone(s["time_to_floor_s"])

    def test_unusable_series(self) -> None:
        self.assertEqual(summary([], state="unavailable_180d")["status"], "unavailable_180d")
        entry = cohort_entry("P", WEEK, t0=T0)
        self.assertEqual(
            descriptive.candle_pool_summary(entry, None, None)["status"], "no_candles_file"
        )

    def test_aggregate_counts_censored_apart(self) -> None:
        records = [
            summary([candle(T0 + 400, PF)]),
            summary([candle(T0 + 400, PF * 3)]),
            summary([candle(T0 + 400, PF)], observed_until=T0 + 7_200),
            summary([], state="unavailable_180d"),
        ]
        for record in records:
            record["week"] = WEEK
        agg = descriptive.aggregate_candles(records, (WEEK,))
        total = agg["total"]
        self.assertEqual(total["pools"], 4)
        self.assertEqual(total["excluded"], {"unavailable_180d": 1})
        self.assertEqual(
            total["at_floor"]["6h"], {"known": 2, "at_floor": 1, "censored": 1, "fraction": 0.5}
        )
        self.assertEqual(total["at_floor"]["15m"]["fraction"], 2 / 3)
        self.assertEqual(total["time_to_floor"]["reached"], 2)
        self.assertEqual(agg["by_week"][WEEK]["pools"], 4)


class PartATests(unittest.TestCase):
    def test_rates_and_candle_error(self) -> None:
        b = SwapBuilder()
        for k in range(10):
            b.swap(10_000 + k * 20_000, "buy", 100_000_000, user=f"U{k}")
        pool = h1.prepare_pool(b.meta(), b.table(), week=WEEK, cashback=False)
        t0 = b.meta()["migration"]["block_time"]
        exact = pool.path.state_at(30_000)
        price = exact.effective_quote / exact.base_vault
        candles = pd.DataFrame(
            [candle(t0 + 15, price * 1.01, kind="15s"), candle(t0 + 15, price * 9, kind="1m")]
        )
        record = descriptive.part_a_pool_summary(pool, b.meta(), candles, t0)
        self.assertAlmostEqual(record["ops_per_min"]["5m"], 10 / 5)
        self.assertAlmostEqual(record["ops_per_min"]["130m"], 10 / 130)
        self.assertEqual(len(record["candle_errors"]), 1)
        self.assertAlmostEqual(record["candle_errors"][0], 0.01, places=9)
        agg = descriptive.aggregate_part_a([{**record, "week": WEEK}], (WEEK,))
        self.assertEqual(agg["total"]["pools"], 1)
        self.assertAlmostEqual(agg["total"]["candle_error"]["median"], 0.01, places=9)

    def test_incomplete_window_censors_the_long_rates(self) -> None:
        b = SwapBuilder()
        b.swap(10_000, "buy", 100_000_000)
        meta = b.meta()
        meta["coverage_end_slot"] = meta["migration"]["slot"] + 1_000  # about 7 minutes
        pool = h1.prepare_pool(meta, b.table(), week=WEEK, cashback=False)
        record = descriptive.part_a_pool_summary(pool, meta, None, 0)
        self.assertAlmostEqual(record["ops_per_min"]["5m"], 1 / 5)
        self.assertIsNone(record["ops_per_min"]["30m"])


if __name__ == "__main__":
    unittest.main()
