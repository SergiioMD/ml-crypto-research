"""Gate A analysis: draws, block bootstrap, summaries, selection and decision bands.

Synthetic numbers only; nothing here reads the study data.
"""

from __future__ import annotations

import unittest
from fractions import Fraction
from hashlib import sha256

from cryptolab.solana.study.analysis import stats


class DrawTests(unittest.TestCase):
    def test_matches_the_brief_formula(self) -> None:
        key = "20261111|POOL|2|5|R0|buy_drop|0"
        expected = Fraction(int.from_bytes(sha256(key.encode()).digest()[:8], "big"), 2**64)
        self.assertEqual(stats.draw("POOL", 2, 5, "R0", "buy_drop", 0), expected)

    def test_deterministic_and_in_unit_interval(self) -> None:
        values = [stats.draw("P", 2, 5, "R0", "sell_drop", k) for k in range(50)]
        self.assertEqual(values, [stats.draw("P", 2, 5, "R0", "sell_drop", k) for k in range(50)])
        self.assertTrue(all(isinstance(v, Fraction) and 0 <= v < 1 for v in values))

    def test_differs_by_every_component(self) -> None:
        base = stats.draw("P", 2, 5, "R0", "buy_drop", 0)
        others = [
            stats.draw("Q", 2, 5, "R0", "buy_drop", 0),
            stats.draw("P", 5, 5, "R0", "buy_drop", 0),
            stats.draw("P", 2, 30, "R0", "buy_drop", 0),
            stats.draw("P", 2, 5, "R1", "buy_drop", 0),
            stats.draw("P", 2, 5, "R0", "buy_sandwich", 0),
            stats.draw("P", 2, 5, "R0", "sell_drop", 0),
            stats.draw("P", 2, 5, "R0", "buy_drop", 1),
        ]
        self.assertEqual(len(set(others + [base])), len(others) + 1)

    def test_unknown_kind_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            stats.draw("P", 2, 5, "R0", "other", 0)


class BootstrapTests(unittest.TestCase):
    WEEKS = ("2026-W22", "2026-W23", "2026-W24")
    DATA = {"2026-W22": [-0.5, 0.1, 0.3], "2026-W23": [0.2, -0.9], "2026-W24": [1.5]}

    def test_deterministic_and_2000_resamples(self) -> None:
        a = stats.bootstrap_means(self.DATA, self.WEEKS, "x")
        b = stats.bootstrap_means(self.DATA, self.WEEKS, "x")
        self.assertEqual(a, b)
        self.assertEqual(len(a), 2000)
        self.assertNotEqual(a, stats.bootstrap_means(self.DATA, self.WEEKS, "y"))

    def test_uses_the_labelled_seed_and_pooled_mean(self) -> None:
        import random

        rng = random.Random("20261111|bootstrap|x")
        picks = rng.choices(list(self.WEEKS), k=3)
        values = [v for w in picks for v in self.DATA[w]]
        self.assertAlmostEqual(
            stats.bootstrap_means(self.DATA, self.WEEKS, "x")[0],
            sum(values) / len(values),
            places=12,
        )

    def test_single_week_gives_a_degenerate_interval(self) -> None:
        data = {"2026-W22": [-0.5, 0.1, 0.7]}
        summary = stats.bootstrap_summary(data, ("2026-W22",), "one", (5, 95))
        self.assertAlmostEqual(summary[5], summary[95], places=12)
        self.assertAlmostEqual(summary[5], 0.1, places=12)

    def test_p5_is_below_the_mean_with_variance(self) -> None:
        summary = stats.bootstrap_summary(self.DATA, self.WEEKS, "v", (5, 95))
        mean = sum(v for vs in self.DATA.values() for v in vs) / 6
        self.assertLessEqual(summary[5], mean)
        self.assertGreaterEqual(summary[95], mean)

    def test_empty_resamples_are_redrawn(self) -> None:
        data = {"2026-W22": [0.4], "2026-W23": []}
        means = stats.bootstrap_means(data, ("2026-W22", "2026-W23"), "e")
        self.assertEqual(len(means), 2000)
        self.assertTrue(all(abs(m - 0.4) < 1e-12 for m in means))

    def test_no_trades_at_all_gives_nothing(self) -> None:
        self.assertEqual(stats.bootstrap_means({"2026-W22": []}, ("2026-W22",), "z"), [])
        self.assertIsNone(stats.bootstrap_summary({}, ("2026-W22",), "z", (5, 95)))


class SummaryTests(unittest.TestCase):
    def test_percentiles_and_trimmed_means(self) -> None:
        values = [-1.0, -0.6, -0.2, 0.0, 0.1, 0.4, 3.0]
        s = stats.describe(values)
        self.assertEqual(s["n"], 7)
        self.assertAlmostEqual(s["mean"], sum(values) / 7)
        self.assertAlmostEqual(s["median"], 0.0)
        self.assertAlmostEqual(s["prob_below_minus_half"], 2 / 7)
        self.assertAlmostEqual(stats.mean_without_top(values, 3), (-1.0 - 0.6 - 0.2 - 0.0) / 4)
        self.assertIsNone(stats.mean_without_top([0.1, 0.2], 3))

    def test_top_one_percent_count_rounds_up_with_minimum_one(self) -> None:
        self.assertEqual(stats.top_one_percent_count(1), 1)
        self.assertEqual(stats.top_one_percent_count(100), 1)
        self.assertEqual(stats.top_one_percent_count(101), 2)
        self.assertEqual(stats.top_one_percent_count(250), 3)

    def test_empty_describe(self) -> None:
        s = stats.describe([])
        self.assertEqual(s["n"], 0)
        self.assertIsNone(s["mean"])


class SelectionTests(unittest.TestCase):
    @staticmethod
    def row(age: int, horizon: int, rule: str, executed: int, p5: float | None) -> dict:
        return {
            "age_min": age,
            "horizon_min": horizon,
            "rule": rule,
            "executed": executed,
            "bootstrap_p5": p5,
        }

    def test_respects_the_minimum_and_picks_the_highest_p5(self) -> None:
        rows = [
            self.row(2, 5, "R0", 59, 0.5),
            self.row(5, 5, "R0", 60, -0.1),
            self.row(15, 5, "R1", 200, -0.05),
            self.row(60, 60, "R6", 61, -0.2),
        ]
        chosen = stats.select_combination(rows)
        self.assertEqual((chosen["age_min"], chosen["horizon_min"], chosen["rule"]), (15, 5, "R1"))

    def test_ties_are_broken_by_age_horizon_rule(self) -> None:
        rows = [
            self.row(15, 5, "R2", 80, -0.05),
            self.row(5, 30, "R3", 80, -0.05),
            self.row(5, 30, "R1", 80, -0.05),
            self.row(5, 60, "R0", 80, -0.05),
        ]
        chosen = stats.select_combination(rows)
        self.assertEqual((chosen["age_min"], chosen["horizon_min"], chosen["rule"]), (5, 30, "R1"))

    def test_none_reaches_the_minimum(self) -> None:
        self.assertIsNone(stats.select_combination([self.row(2, 5, "R0", 59, 0.9)]))
        self.assertIsNone(stats.select_combination([]))


class DecisionTests(unittest.TestCase):
    def test_h1_bands_with_boundaries(self) -> None:
        self.assertEqual(stats.h1_decision(selected=True, executed=40, mean=0.0001), "continue")
        self.assertEqual(stats.h1_decision(selected=True, executed=40, mean=0.0), "reduced_scope")
        self.assertEqual(
            stats.h1_decision(selected=True, executed=40, mean=-0.025), "reduced_scope"
        )
        self.assertEqual(stats.h1_decision(selected=True, executed=40, mean=-0.0251), "abandon")
        self.assertEqual(stats.h1_decision(selected=True, executed=39, mean=0.5), "inconclusive")
        self.assertEqual(stats.h1_decision(selected=False, executed=0, mean=None), "not_evaluable")

    def test_h2_decision_with_boundaries(self) -> None:
        self.assertEqual(stats.h2_decision(mean=0.01, p2_5=-0.0099, trimmed_mean=0.001), "pass")
        self.assertEqual(stats.h2_decision(mean=0.0, p2_5=0.1, trimmed_mean=0.1), "abandon")
        self.assertEqual(stats.h2_decision(mean=0.1, p2_5=-0.01, trimmed_mean=0.1), "abandon")
        self.assertEqual(stats.h2_decision(mean=0.1, p2_5=0.1, trimmed_mean=0.0), "abandon")
        self.assertEqual(stats.h2_decision(mean=None, p2_5=None, trimmed_mean=None), "abandon")


if __name__ == "__main__":
    unittest.main()
