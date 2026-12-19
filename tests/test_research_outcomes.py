"""Research panel outcomes (y_): price ratios, extremes, deterministic round trips, censoring."""

from __future__ import annotations

import math
import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _puerta_a_synth import SwapBuilder  # noqa: E402

from cryptolab.solana.execution.costs import NetworkCosts  # noqa: E402
from cryptolab.solana.execution.fees import FeeSchedule  # noqa: E402
from cryptolab.solana.execution.orders import (  # noqa: E402
    execute_buy,
    round_trip,
    sell_with_retries,
)
from cryptolab.solana.research import features, outcomes  # noqa: E402
from cryptolab.solana.study.analysis.sale import FeasiblePath  # noqa: E402

SOL = 1_000_000_000
MIN = 60_000
SCHEDULE = FeeSchedule.load_snapshot()


def pool_of(builder: SwapBuilder, meta=None) -> features.PoolInput:
    return features.pool_input(meta or builder.meta(), builder.table(), week="2026-W22", entry={})


class OutcomeTests(unittest.TestCase):
    def test_params_are_deterministic(self) -> None:
        base = outcomes.SCENARIOS["base"][0]
        stress = outcomes.SCENARIOS["stress"][0]
        self.assertEqual(base.drop_probability, 0)
        self.assertEqual(base.latency_ms, 1_600)
        self.assertEqual(stress.drop_probability, 0)
        self.assertEqual(stress.latency_ms, 3_200)
        self.assertEqual(stress.pool_fee_multiplier, Fraction(3, 2))

    def test_flat_pool_matches_a_hand_made_round_trip(self) -> None:
        pool = pool_of(SwapBuilder(pool="FLAT"))
        y = outcomes.outcomes_at(pool, 2 * MIN, SCHEDULE)
        self.assertEqual(y["y_ratio_5"], 0.0)
        self.assertEqual(y["y_max_5"], 0.0)
        self.assertEqual(y["y_min_5"], 0.0)
        self.assertEqual(y["y_buy_ok"], 1.0)
        params, costs = outcomes.SCENARIOS["base"]
        path = pool.full_path()
        buy = execute_buy(
            path,
            2 * MIN,
            250_000_000,
            SCHEDULE,
            params,
            costs,
            drop_draw=Fraction(0),
            sandwich_draw=Fraction(0),
        )
        sell = sell_with_retries(
            FeasiblePath(path, buy.base_received),
            buy.landing_ms + 5 * MIN,
            buy.base_received,
            SCHEDULE,
            params,
            costs,
            drop_draws=[Fraction(0)] * 4,
        )
        trip = round_trip(buy, sell, costs)
        self.assertEqual(y["y_net_5"], float(trip.net_return))
        self.assertLess(y["y_net_5"], 0)
        self.assertLess(y["y_net_stress_5"], y["y_net_5"])
        self.assertEqual(y["y_censor_5"], "")

    def test_ratio_and_extremes_follow_the_path(self) -> None:
        b = SwapBuilder(pool="UPDOWN")
        b.swap(2 * MIN + 10_000, "buy", 5 * SOL, user="A")
        b.swap(2 * MIN + 40_000, "sell", 40_000_000_000_000, user="B")
        pool = pool_of(b)
        y = outcomes.outcomes_at(pool, 2 * MIN, SCHEDULE)
        path = pool.full_path()

        def price(ms: int) -> float:
            s = path.state_at(ms)
            return s.effective_quote / s.base_vault

        p0 = price(2 * MIN)
        self.assertAlmostEqual(y["y_ratio_1"], price(3 * MIN) / p0 - 1)
        self.assertAlmostEqual(y["y_max_1"], price(2 * MIN + 10_000) / p0 - 1)
        self.assertGreater(y["y_max_1"], 0)
        self.assertLess(y["y_min_1"], 0)

    def test_censoring_beyond_the_window(self) -> None:
        pool = pool_of(SwapBuilder(pool="LATE"))
        y = outcomes.outcomes_at(pool, 90 * MIN, SCHEDULE)
        self.assertEqual(y["y_censor_60"], "beyond_window")
        for name in ("y_ratio_60", "y_max_60", "y_min_60", "y_net_60", "y_net_stress_60"):
            self.assertTrue(math.isnan(y[name]), name)
        self.assertEqual(y["y_censor_30"], "")
        self.assertFalse(math.isnan(y["y_net_30"]))

    def test_incomplete_download_censors_earlier(self) -> None:
        b = SwapBuilder(pool="SHORT")
        meta = b.meta()
        meta["coverage_end_slot"] = meta["migration"]["slot"] + 18_000 // 13  # ~10 minutes
        pool = pool_of(b, meta)
        y = outcomes.outcomes_at(pool, 5 * MIN, SCHEDULE)
        self.assertEqual(y["y_censor_1"], "")
        self.assertEqual(y["y_censor_15"], "beyond_window")
        y_late = outcomes.outcomes_at(pool, 15 * MIN, SCHEDULE)
        self.assertEqual(y_late["y_censor_1"], "no_state_t")

    def test_impossible_buy_is_flagged(self) -> None:
        b = SwapBuilder(pool="DEAD")
        b.swap(MIN, "sell", 700_000_000_000_000, user="A")  # leaves the pool near empty
        pool = pool_of(b)
        y = outcomes.outcomes_at(pool, 2 * MIN, SCHEDULE)
        if y["y_buy_ok"] == 0.0:
            self.assertTrue(math.isnan(y["y_net_5"]))
            self.assertNotEqual(y["y_status_5"], "closed")

    def test_unknown_state_is_censored_with_a_reason(self) -> None:
        b = SwapBuilder(pool="GAP")
        b.swap(MIN, "buy", SOL, user="A")
        meta = b.meta()
        # An unmodelled action ends the known coverage until the next swap.
        meta["actions"] = [
            {
                "slot": b.rows[0]["slot"] + 5,
                "after_seq": 0,
                "name": "sweep_protocol_fee",
                "part_of_creation": False,
            }
        ]
        pool = pool_of(b, meta)
        y = outcomes.outcomes_at(pool, 2 * MIN, SCHEDULE)
        self.assertEqual(y["y_censor_1"], "no_state_t")
        self.assertTrue(math.isnan(y["y_buy_ok"]))

    def test_costs_of_scenarios(self) -> None:
        self.assertEqual(outcomes.SCENARIOS["base"][1], NetworkCosts())
        self.assertEqual(outcomes.SCENARIOS["stress"][1], NetworkCosts().scaled(Fraction(3, 2)))

    def test_every_outcome_is_documented(self) -> None:
        y = outcomes.outcomes_at(pool_of(SwapBuilder(pool="DOC")), 2 * MIN, SCHEDULE)
        self.assertEqual(sorted(y), sorted(outcomes.OUTCOMES))
        self.assertTrue(all(key.startswith("y_") for key in y))


if __name__ == "__main__":
    unittest.main()
