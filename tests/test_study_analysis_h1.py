"""Gate A analysis, H1: rules without look-ahead, simulated cells and cell metrics.

All pools are synthetic (exact AMM swaps built in the test); no study data is read.
"""

from __future__ import annotations

import math
import sys
import unittest
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _puerta_a_synth import CREATOR, SwapBuilder  # noqa: E402

from cryptolab.solana.chain.pumpswap import ZERO_KEY  # noqa: E402
from cryptolab.solana.execution.costs import NetworkCosts  # noqa: E402
from cryptolab.solana.execution.fees import FeeSchedule  # noqa: E402
from cryptolab.solana.execution.orders import (  # noqa: E402
    ExecutionParams,
    PathPoint,
    StatePath,
    execute_buy,
    round_trip,
    sell_with_retries,
)
from cryptolab.solana.study.analysis import h1, stats  # noqa: E402

SOL = 1_000_000_000
MIN = 60_000
SCHEDULE = FeeSchedule.load_snapshot()


def prepared(builder: SwapBuilder, *, week: str = "2026-W22", cashback: bool = False):
    return h1.prepare_pool(builder.meta(week), builder.table(), week=week, cashback=cashback)


def lucky(prefix: str, age: int, horizon: int, rule: str) -> str:
    """A pool name whose base-scenario draws neither drop the buy nor the first sell."""
    for number in range(10_000):
        name = f"{prefix}{number}"
        if stats.draw(name, age, horizon, rule, "buy_drop", 0) >= Fraction(1, 5) and stats.draw(
            name, age, horizon, rule, "sell_drop", 0
        ) >= Fraction(1, 5):
            return name
    raise AssertionError("no lucky name")


class FeatureTests(unittest.TestCase):
    """Every rule has a case that passes, one that fails, and ignores rows after t."""

    def assert_no_lookahead(self, builder: SwapBuilder, age: int) -> h1.AgeFeatures:
        before = h1.features(prepared(builder), age)
        t = age * MIN
        builder.swap(t + 1_000, "sell", 50_000_000_000_000, user=CREATOR)
        builder.swap(t + 2_000, "buy", 30 * SOL, user="WHALE")
        builder.swap(t + 3_000, "sell", 10_000_000_000_000, user="U9")
        after = h1.features(prepared(builder), age)
        self.assertEqual(before, after)
        return before

    def test_r1_above_water(self) -> None:
        up = SwapBuilder()
        up.swap(30_000, "buy", 2 * SOL, user="A")
        self.assertTrue(self.assert_no_lookahead(up, 2).r1)
        down = SwapBuilder()
        down.swap(30_000, "sell", 10_000_000_000_000, user="A")
        self.assertFalse(self.assert_no_lookahead(down, 2).r1)
        flat = SwapBuilder()
        self.assertTrue(h1.features(prepared(flat), 2).r1)  # equal to the initial reserve

    def test_r2_recent_flow_uses_30_s_at_two_minutes(self) -> None:
        recent = SwapBuilder()
        recent.swap(100_000, "buy", SOL, user="A")  # between t - 30 s and t for age 2
        self.assertTrue(self.assert_no_lookahead(recent, 2).r2)
        early = SwapBuilder()
        early.swap(70_000, "buy", SOL, user="A")  # before t - 30 s: no change in the window
        self.assertFalse(h1.features(prepared(early), 2).r2)
        self.assertTrue(h1.features(prepared(early), 5).r2 is False)
        selling = SwapBuilder()
        selling.swap(4 * MIN + 10_000, "sell", 5_000_000_000_000, user="A")
        self.assertFalse(self.assert_no_lookahead(selling, 5).r2)
        rising = SwapBuilder()
        rising.swap(4 * MIN + 10_000, "buy", SOL, user="A")
        self.assertTrue(h1.features(prepared(rising), 5).r2)

    def test_r2_is_false_when_the_earlier_state_is_unknown(self) -> None:
        pool = prepared(SwapBuilder())
        state = pool.path.state_at(2 * MIN)
        gap = StatePath([PathPoint(100_000, state)], [(100_000, 7_800_000)])
        self.assertFalse(h1.features(replace(pool, path=gap), 2).r2)

    def test_r3_counts_distinct_buyers_up_to_t(self) -> None:
        b = SwapBuilder()
        for user in ("A", "B", "A", "C"):
            b.swap(20_000 + len(b.rows) * 1_000, "buy", SOL // 10, user=user)
        b.swap(40_000, "sell", 1_000_000_000, user="D")  # a seller is not a buyer
        f = self.assert_no_lookahead(b, 2)
        self.assertEqual(f.buyers, 3)
        self.assertTrue(h1.rule_holds(f, "R3", {2: 3}))
        self.assertFalse(h1.rule_holds(f, "R3", {2: 3.5}))

    def test_r4_concentration(self) -> None:
        even = SwapBuilder()
        for index, user in enumerate("ABCDEF"):
            even.swap(10_000 + index * 1_000, "buy", SOL // 5, user=user)
        self.assertTrue(self.assert_no_lookahead(even, 2).r4)  # top 3 = exactly 50 %
        whale = SwapBuilder()
        whale.swap(10_000, "buy", 3 * SOL, user="W")
        for index, user in enumerate("ABC"):
            whale.swap(20_000 + index * 1_000, "buy", SOL // 5, user=user)
        self.assertFalse(self.assert_no_lookahead(whale, 2).r4)
        five = SwapBuilder()
        for index, user in enumerate("ABCDE"):
            five.swap(10_000 + index * 1_000, "buy", SOL // 5, user=user)
        self.assertFalse(h1.features(prepared(five), 2).r4)  # top 3 = 60 %
        self.assertFalse(h1.features(prepared(SwapBuilder()), 2).r4)  # no buys

    def test_r5_creator(self) -> None:
        clean = SwapBuilder()
        clean.swap(10_000, "buy", SOL, user=CREATOR)
        clean.swap(20_000, "sell", 1_000_000_000, user="A")
        self.assertTrue(self.assert_no_lookahead(clean, 2).r5)
        sold = SwapBuilder()
        sold.swap(20_000, "sell", 1_000_000_000, user=CREATOR)
        self.assertFalse(h1.features(prepared(sold), 2).r5)
        nobody = SwapBuilder(coin_creator=ZERO_KEY)
        nobody.swap(20_000, "sell", 1_000_000_000, user=ZERO_KEY)
        self.assertTrue(h1.features(prepared(nobody), 2).r5)
        missing = SwapBuilder(coin_creator=None)
        self.assertTrue(h1.features(prepared(missing), 2).r5)

    def test_r6_is_the_conjunction(self) -> None:
        f = h1.AgeFeatures(known=True, operable=True, r1=True, r2=True, r4=True, r5=True, buyers=4)
        self.assertTrue(h1.rule_holds(f, "R6", {2: 4}))
        self.assertFalse(h1.rule_holds(f, "R6", {2: 5}))
        self.assertFalse(h1.rule_holds(replace(f, r4=False), "R6", {2: 1}))
        self.assertTrue(h1.rule_holds(replace(f, r1=False), "R0", {}))

    def test_operable_needs_a_known_and_sandwich_safe_state(self) -> None:
        self.assertTrue(h1.features(prepared(SwapBuilder()), 2).operable)
        dumped = SwapBuilder()
        dumped.swap(30_000, "sell", 600_000_000_000_000, user="A")
        self.assertFalse(h1.features(prepared(dumped), 2).operable)  # under 40 SOL effective
        pool = prepared(SwapBuilder())
        empty = StatePath([], [])
        f = h1.features(replace(pool, path=empty), 2)
        self.assertFalse(f.known)
        self.assertFalse(f.operable)


class TradeTests(unittest.TestCase):
    def test_constant_price_matches_a_hand_made_round_trip(self) -> None:
        name = lucky("FLAT", 2, 5, "R0")
        pool = prepared(SwapBuilder(pool=name))
        op = h1.simulate_trade(pool, 2, 5, "R0", "base", SCHEDULE)
        params, costs = ExecutionParams(), NetworkCosts()
        buy = execute_buy(
            pool.path,
            2 * MIN,
            250_000_000,
            SCHEDULE,
            params,
            costs,
            drop_draw=stats.draw(name, 2, 5, "R0", "buy_drop", 0),
            sandwich_draw=stats.draw(name, 2, 5, "R0", "buy_sandwich", 0),
        )
        self.assertEqual(buy.status, "filled")
        sell = sell_with_retries(
            pool.path,
            buy.landing_ms + 5 * MIN,
            buy.base_received,
            SCHEDULE,
            params,
            costs,
            drop_draws=[stats.draw(name, 2, 5, "R0", "sell_drop", k) for k in range(4)],
        )
        trip = round_trip(buy, sell, costs)
        self.assertEqual(op["status"], "closed")
        self.assertEqual(op["net_return"], float(trip.net_return))
        self.assertEqual(op["net_lamports"], trip.net_lamports)
        self.assertLess(op["net_return"], 0)  # fees and costs at a constant price

    def test_stress_and_flow_preserving_scenarios(self) -> None:
        name = lucky("FLAT", 2, 5, "R0")
        pool = prepared(SwapBuilder(pool=name))
        base = h1.simulate_trade(pool, 2, 5, "R0", "base", SCHEDULE)
        stress = h1.simulate_trade(pool, 2, 5, "R0", "stress", SCHEDULE)
        flow = h1.simulate_trade(pool, 2, 5, "R0", "flow_preserving", SCHEDULE)
        self.assertEqual(flow["status"], "closed")
        self.assertGreater(flow["net_return"], base["net_return"])  # optimistic sale
        if stress["status"] == "closed":
            self.assertLess(stress["net_return"], base["net_return"])

    def test_a_crash_to_the_floor_is_counted_not_dropped(self) -> None:
        name = lucky("CRASH", 2, 5, "R0")
        b = SwapBuilder(pool=name)
        for k in range(8):
            b.swap(3 * MIN + k * 10_000, "sell", 60_000_000_000_000, user=f"S{k}")
        pool = prepared(b)
        op = h1.simulate_trade(pool, 2, 5, "R0", "base", SCHEDULE)
        self.assertIn(op["status"], ("closed", "unsold"))
        self.assertLess(op["net_return"], -0.7)
        ops, _ = h1.pool_operations(
            pool, SCHEDULE, combos=[(2, 5, "R0")], thresholds={2: 0}, scenarios=("base",)
        )
        frame = pd.DataFrame(ops)
        metrics = h1.cell_metrics(frame, ("2026-W22",), "t", {"2026-W22": 1.0})
        self.assertEqual(metrics["executed"], 1)
        self.assertAlmostEqual(metrics["mean"], op["net_return"])

    def test_everyone_selling_out_is_a_capped_closed_sale(self) -> None:
        from cryptolab.solana.execution.fees import FeeRates

        name = lucky("DEAD", 2, 5, "R0")
        b = SwapBuilder(pool=name, rates=FeeRates(0, 95, 30))  # no LP fee left in the vault
        outside = b.state.base_supply - b.state.base_vault
        for k in range(8):
            b.swap(3 * MIN + k * 10_000, "sell", outside // 8, user=f"S{k}")
        if outside % 8:
            b.swap(3 * MIN + 90_000, "sell", outside % 8, user="S8")
        pool = prepared(b)
        dead = pool.path.state_at(6 * MIN)
        self.assertEqual(dead.base_vault, b.state.base_supply)
        self.assertLess(dead.real_quote, 2_000_000)  # less than our sale would take out
        for scenario in ("base", "stress"):
            op = h1.simulate_trade(pool, 2, 5, "R0", scenario, SCHEDULE)
            if op["buy_status"] != "filled":
                continue
            self.assertEqual(op["status"], "closed", scenario)
            self.assertTrue(op["sale_capped"])
            self.assertLess(op["net_return"], -0.8)
        base = h1.simulate_trade(pool, 2, 5, "R0", "base", SCHEDULE)
        self.assertEqual(base["status"], "closed")
        ops, _ = h1.pool_operations(
            pool, SCHEDULE, combos=[(2, 5, "R0")], thresholds={2: 0}, scenarios=("base",)
        )
        metrics = h1.cell_metrics(pd.DataFrame(ops), ("2026-W22",), "t", {})
        self.assertEqual(metrics["sale_capped"], 1)

    def test_a_drained_vault_with_tokens_outside_is_still_unsold(self) -> None:
        from cryptolab.solana.execution.amm import PoolState

        name = lucky("DRAIN", 2, 5, "R0")
        pool = prepared(SwapBuilder(pool=name))
        start = pool.path.state_at(2 * MIN)
        drained = PoolState(
            quote_vault=1_000, base_vault=440_000_000_000_000, virtual_quote=40_000_000_000
        )
        path = StatePath([PathPoint(0, start), PathPoint(3 * MIN, drained)], [(0, 7_800_000)])
        op = h1.simulate_trade(replace(pool, path=path), 2, 5, "R0", "base", SCHEDULE)
        self.assertEqual(op["status"], "unsold")
        self.assertFalse(op["sale_capped"])

    def test_only_rules_that_hold_are_simulated(self) -> None:
        pool = prepared(SwapBuilder(pool="P"))
        ops, _ = h1.pool_operations(
            pool,
            SCHEDULE,
            combos=[(2, 5, r) for r in stats.RULES],
            thresholds={2: 0},
            scenarios=("base",),
        )
        self.assertEqual({op["rule"] for op in ops}, {"R0", "R1", "R3", "R5"})


class PoolOperationsTests(unittest.TestCase):
    def test_discovery_mode_keeps_buyers_and_gates_r3_later(self) -> None:
        b = SwapBuilder(pool="G")
        for index, user in enumerate("ABCDEF"):
            b.swap(95_000 + index * 1_000, "buy", SOL // 5, user=user)
        pool = prepared(b)
        ops, feats = h1.pool_operations(
            pool,
            SCHEDULE,
            combos=[(2, 5, "R3"), (2, 5, "R6")],
            thresholds=None,
            scenarios=("base",),
        )
        self.assertEqual(len(ops), 2)
        self.assertTrue(all(op["buyers"] == 6 for op in ops))
        self.assertEqual(feats[0]["buyers"], 6)
        frame = pd.DataFrame(ops)
        self.assertEqual(len(h1.gate_r3(frame, {2: 6.0})), 2)
        self.assertEqual(len(h1.gate_r3(frame, {2: 6.5})), 0)

    def test_thresholds_are_the_median_over_pools_with_known_state(self) -> None:
        feats = pd.DataFrame(
            [
                {"pool": "a", "age_min": 2, "known": True, "buyers": 1},
                {"pool": "b", "age_min": 2, "known": True, "buyers": 4},
                {"pool": "c", "age_min": 2, "known": False, "buyers": 100},
                {"pool": "a", "age_min": 5, "known": True, "buyers": 3},
            ]
        )
        self.assertEqual(h1.r3_thresholds(feats), {2: 2.5, 5: 3.0, 15: None, 60: None})


class CellMetricsTests(unittest.TestCase):
    def frame(self) -> pd.DataFrame:
        rows = []

        def add(pool, week, status, ret, scenario="base", cashback=False, buy="filled"):
            rows.append(
                {
                    "pool": pool,
                    "week": week,
                    "age_min": 2,
                    "horizon_min": 5,
                    "rule": "R0",
                    "scenario": scenario,
                    "status": status,
                    "buy_status": buy,
                    "sell_status": "filled",
                    "net_return": ret,
                    "cashback": cashback,
                }
            )

        add("a", "2026-W22", "closed", 0.10)
        add("b", "2026-W22", "closed", -0.20, cashback=True)
        add("c", "2026-W23", "unsold", -1.0)
        add("d", "2026-W23", "not_entered", math.nan, buy="dropped")
        add("e", "2026-W23", "unknown", math.nan, buy="unknown")
        add("a", "2026-W22", "closed", 0.05, scenario="stress")
        add("a", "2026-W22", "closed", 0.20, scenario="flow_preserving")
        return pd.DataFrame(rows)

    def test_not_entered_and_unknown_are_counted_but_not_averaged(self) -> None:
        m = h1.cell_metrics(
            self.frame(), ("2026-W22", "2026-W23"), "cell", {"2026-W22": 3.0, "2026-W23": 1.0}
        )
        self.assertEqual(m["candidates"], 5)
        self.assertEqual(m["executed"], 3)
        self.assertEqual(m["not_entered"], 1)
        self.assertEqual(m["not_entered_by_status"], {"dropped": 1})
        self.assertEqual(m["unknown"], 1)
        self.assertEqual(m["unsold"], 1)
        self.assertAlmostEqual(m["execution_rate"], 3 / 4)
        self.assertAlmostEqual(m["mean"], (0.10 - 0.20 - 1.0) / 3)
        self.assertAlmostEqual(m["mean_by_week"]["2026-W22"]["mean"], -0.05)
        self.assertAlmostEqual(m["weighted_mean"], (3.0 * -0.05 + 1.0 * -1.0) / 4)
        self.assertAlmostEqual(m["mean_stress"], 0.05)
        self.assertAlmostEqual(m["mean_flow_preserving"], 0.20)
        self.assertAlmostEqual(m["mean_without_cashback"], (0.10 - 1.0) / 2)
        self.assertAlmostEqual(m["mean_cashback_only"], -0.20)
        self.assertIsNone(m["mean_without_top3"])
        self.assertIsNotNone(m["bootstrap_p5"])
        self.assertLessEqual(m["bootstrap_p5"], m["bootstrap_p95"])

    def test_empty_cell(self) -> None:
        m = h1.cell_metrics(self.frame().iloc[0:0], ("2026-W22",), "empty", {})
        self.assertEqual(m["executed"], 0)
        self.assertIsNone(m["mean"])
        self.assertIsNone(m["bootstrap_p5"])


if __name__ == "__main__":
    unittest.main()
