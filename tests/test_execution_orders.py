"""Tests for the simulated order execution over an observed pool path (no network)."""

from __future__ import annotations

import unittest
from dataclasses import replace
from fractions import Fraction

from cryptolab.solana.execution.amm import (
    PoolState,
    SwapError,
    buy_exact_quote_in,
    sell_exact_base_in,
)
from cryptolab.solana.execution.costs import NetworkCosts
from cryptolab.solana.execution.fees import FeeSchedule
from cryptolab.solana.execution.orders import (
    ExecutionParams,
    PathPoint,
    StatePath,
    execute_buy,
    execute_sell,
    round_trip,
    sell_with_retries,
)
from cryptolab.solana.execution.sizing import is_sandwich_safe, max_sandwich_safe_quote

LAMPORTS = 1_000_000_000
FRESH = PoolState(
    quote_vault=67_405_853_768, base_vault=206_900_000_000_000, virtual_quote=17_584_505_288
)
NEVER = Fraction(999, 1000)  # a draw that never triggers a low-probability event
ALWAYS = Fraction(0)  # a draw that always triggers an event with p > 0


def schedule() -> FeeSchedule:
    return FeeSchedule.load_snapshot()


def flat_path(state: PoolState = FRESH, end: int = 1_000_000) -> StatePath:
    return StatePath([PathPoint(0, state)], [(0, end)])


class StatePathTests(unittest.TestCase):
    def setUp(self) -> None:
        self.a = FRESH
        self.b = replace(FRESH, quote_vault=FRESH.quote_vault + 1)
        self.c = replace(FRESH, quote_vault=FRESH.quote_vault + 2)
        self.path = StatePath(
            [PathPoint(100, self.a), PathPoint(200, self.b), PathPoint(700, self.c)],
            [(100, 400), (600, 900)],
        )

    def test_before_first_point_is_unknown(self) -> None:
        self.assertIsNone(self.path.state_at(99))
        self.assertIsNone(self.path.state_at(0))

    def test_outside_coverage_and_in_the_gap_is_unknown(self) -> None:
        self.assertIsNone(self.path.state_at(400))  # end is exclusive
        self.assertIsNone(self.path.state_at(500))  # gap between intervals
        self.assertIsNone(self.path.state_at(900))
        self.assertIsNone(self.path.state_at(5_000))

    def test_inside_coverage_returns_the_last_earlier_point(self) -> None:
        self.assertIs(self.path.state_at(100), self.a)
        self.assertIs(self.path.state_at(199), self.a)
        self.assertIs(self.path.state_at(200), self.b)
        self.assertIs(self.path.state_at(399), self.b)
        self.assertIsNone(self.path.state_at(650))  # only point <= 650 is pre-gap: stale
        self.assertIs(self.path.state_at(700), self.c)
        self.assertIs(self.path.state_at(899), self.c)

    def test_unsorted_or_repeated_points_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            StatePath([PathPoint(200, self.a), PathPoint(100, self.b)], [(0, 1_000)])
        with self.assertRaises(ValueError):
            StatePath([PathPoint(100, self.a), PathPoint(100, self.b)], [(0, 1_000)])

    def test_bad_coverage_is_rejected(self) -> None:
        points = [PathPoint(0, self.a)]
        for coverage in ([(10, 5)], [(5, 5)], [(0, 10), (5, 20)], [(20, 30), (0, 10)]):
            with self.assertRaises(ValueError, msg=str(coverage)):
                StatePath(points, coverage)

    def test_touching_intervals_are_allowed(self) -> None:
        path = StatePath([PathPoint(0, self.a), PathPoint(10, self.b)], [(0, 10), (10, 20)])
        self.assertIs(path.state_at(9), self.a)
        self.assertIs(path.state_at(10), self.b)
        # intervals are separate observations: a point of the first never serves the second
        only_first = StatePath([PathPoint(0, self.a)], [(0, 10), (10, 20)])
        self.assertIsNone(only_first.state_at(10))

    def test_state_before_a_gap_is_stale_after_it(self) -> None:
        path = StatePath([PathPoint(50, self.a), PathPoint(250, self.b)], [(0, 100), (200, 300)])
        self.assertIs(path.state_at(60), self.a)
        self.assertIsNone(path.state_at(220))  # only earlier point predates the gap
        self.assertIs(path.state_at(250), self.b)
        self.assertIs(path.state_at(299), self.b)

    def test_point_exactly_at_an_interval_start_is_valid_from_that_instant(self) -> None:
        path = StatePath([PathPoint(0, self.a), PathPoint(200, self.b)], [(0, 100), (200, 300)])
        self.assertIs(path.state_at(200), self.b)
        self.assertIs(path.state_at(201), self.b)

    def test_buy_decided_right_after_a_gap_without_a_fresh_point_is_unknown(self) -> None:
        path = StatePath([PathPoint(0, FRESH)], [(0, 100), (200, 100_000)])
        outcome = execute_buy(
            path,
            220,
            LAMPORTS,
            schedule(),
            ExecutionParams(),
            NetworkCosts(),
            drop_draw=NEVER,
            sandwich_draw=NEVER,
        )
        self.assertEqual(outcome.status, "unknown")
        self.assertEqual((outcome.base_received, outcome.lamports_spent), (0, 0))

    def test_empty_path_knows_nothing(self) -> None:
        self.assertIsNone(StatePath([], [(0, 10)]).state_at(5))


class ExecutionParamsTests(unittest.TestCase):
    def test_defaults(self) -> None:
        params = ExecutionParams()
        self.assertEqual((params.latency_ms, params.slippage_bps), (1_600, 200))
        self.assertEqual(params.drop_probability, Fraction(1, 10))
        self.assertEqual(params.sandwich_probability, 0)
        self.assertEqual(params.pool_fee_multiplier, 1)
        self.assertEqual(
            (params.sell_retries, params.retry_delay_ms, params.retry_extra_slippage_bps),
            (3, 800, 300),
        )

    def test_stressed_scenario(self) -> None:
        stressed = ExecutionParams().stressed()
        self.assertEqual(stressed.latency_ms, 3_200)
        self.assertEqual(stressed.drop_probability, Fraction(3, 20))
        self.assertEqual(stressed.sandwich_probability, Fraction(1, 10))
        self.assertEqual(stressed.pool_fee_multiplier, Fraction(3, 2))
        self.assertEqual(stressed.slippage_bps, 200)

    def test_stressed_drop_probability_is_capped_at_one(self) -> None:
        self.assertEqual(
            ExecutionParams(drop_probability=Fraction(9, 10)).stressed().drop_probability, 1
        )

    def test_invalid_parameters_are_rejected(self) -> None:
        bad = [
            dict(latency_ms=-1),
            dict(slippage_bps=-1),
            dict(slippage_bps=10_001),
            dict(drop_probability=Fraction(-1, 10)),
            dict(drop_probability=Fraction(11, 10)),
            dict(sandwich_probability=Fraction(2)),
            dict(sandwich_probability=Fraction(-1)),
            dict(pool_fee_multiplier=Fraction(1, 2)),
            dict(sell_retries=-1),
            dict(retry_delay_ms=-1),
            dict(retry_extra_slippage_bps=-1),
        ]
        for kwargs in bad:
            with self.assertRaises(ValueError, msg=str(kwargs)):
                ExecutionParams(**kwargs)


def price_up(state: PoolState, percent: int) -> PoolState:
    """Same pool with ``percent`` % more quote in the vault (the token costs more)."""
    return replace(state, quote_vault=state.quote_vault * (100 + percent) // 100)


class BuyTests(unittest.TestCase):
    params = ExecutionParams()
    costs = NetworkCosts()

    def buy(
        self,
        path: StatePath,
        quote_in: int = LAMPORTS,
        decision_ms: int = 10_000,
        *,
        params: ExecutionParams | None = None,
        drop_draw: Fraction = NEVER,
        sandwich_draw: Fraction = NEVER,
        costs: NetworkCosts | None = None,
        **kwargs,
    ):
        return execute_buy(
            path,
            decision_ms,
            quote_in,
            schedule(),
            params or self.params,
            costs or self.costs,
            drop_draw=drop_draw,
            sandwich_draw=sandwich_draw,
            **kwargs,
        )

    def test_stable_price_fills_at_the_landing_state(self) -> None:
        outcome = self.buy(flat_path())
        expected = buy_exact_quote_in(FRESH, LAMPORTS, schedule())
        self.assertEqual(outcome.status, "filled")
        self.assertEqual(outcome.base_received, expected.base)
        self.assertEqual(outcome.swap, expected)
        self.assertEqual((outcome.decision_ms, outcome.landing_ms), (10_000, 11_600))
        self.assertFalse(outcome.sandwiched)
        self.assertEqual(outcome.rent_locked, self.costs.token_account_rent)

    def test_fill_uses_the_state_at_landing_not_at_decision(self) -> None:
        after = price_up(FRESH, 1)  # within the 2 % tolerance
        path = StatePath([PathPoint(0, FRESH), PathPoint(11_000, after)], [(0, 100_000)])
        outcome = self.buy(path)
        self.assertEqual(outcome.status, "filled")
        self.assertEqual(outcome.swap, buy_exact_quote_in(after, LAMPORTS, schedule()))
        self.assertLess(outcome.base_received, buy_exact_quote_in(FRESH, LAMPORTS, schedule()).base)

    def test_price_rising_beyond_the_tolerance_reverts(self) -> None:
        path = StatePath(
            [PathPoint(0, FRESH), PathPoint(11_000, price_up(FRESH, 10))], [(0, 100_000)]
        )
        outcome = self.buy(path)
        self.assertEqual(outcome.status, "reverted")
        self.assertEqual(outcome.base_received, 0)
        self.assertEqual(outcome.lamports_spent, self.costs.landed_reverted())
        self.assertEqual(outcome.rent_locked, 0)
        self.assertIsNone(outcome.swap)

    def test_min_base_out_is_the_integer_floor_of_the_tolerance(self) -> None:
        expected = buy_exact_quote_in(FRESH, LAMPORTS, schedule()).base
        floor = expected * 9_800 // 10_000
        seen = set()
        for percent in range(1, 6):
            landing = price_up(FRESH, percent)
            base = buy_exact_quote_in(landing, LAMPORTS, schedule()).base
            path = StatePath([PathPoint(0, FRESH), PathPoint(11_000, landing)], [(0, 100_000)])
            status = self.buy(path).status
            self.assertEqual(status == "filled", base >= floor, (percent, status))
            seen.add(status)
        self.assertEqual(seen, {"filled", "reverted"})

    def test_dropped_transaction_costs_nothing(self) -> None:
        outcome = self.buy(flat_path(), drop_draw=Fraction(1, 20))
        self.assertEqual(outcome.status, "dropped")
        self.assertEqual(
            (outcome.base_received, outcome.lamports_spent, outcome.rent_locked), (0, 0, 0)
        )

    def test_drop_draw_equal_to_the_probability_does_not_drop(self) -> None:
        self.assertEqual(self.buy(flat_path(), drop_draw=Fraction(1, 10)).status, "filled")

    def test_unknown_when_decision_or_landing_is_not_covered(self) -> None:
        no_decision = StatePath([PathPoint(0, FRESH)], [(20_000, 30_000)])
        self.assertEqual(self.buy(no_decision).status, "unknown")
        no_landing = StatePath([PathPoint(0, FRESH)], [(0, 11_000)])  # ends before 11_600
        outcome = self.buy(no_landing)
        self.assertEqual(outcome.status, "unknown")
        self.assertEqual((outcome.base_received, outcome.lamports_spent), (0, 0))
        # unknown wins over a drop: we cannot tell what happened
        self.assertEqual(self.buy(no_landing, drop_draw=ALWAYS).status, "unknown")

    def test_unaffordable_budget_is_rejected_and_costs_nothing(self) -> None:
        outcome = self.buy(flat_path(), quote_in=1)
        self.assertEqual(outcome.status, "rejected")
        self.assertEqual(outcome.lamports_spent, 0)

    def test_pool_empty_at_landing_reverts(self) -> None:
        empty = replace(FRESH, base_vault=0)
        path = StatePath([PathPoint(0, FRESH), PathPoint(11_000, empty)], [(0, 100_000)])
        self.assertEqual(self.buy(path).status, "reverted")

    def test_sandwich_on_a_large_buy_leaves_exactly_the_minimum(self) -> None:
        params = replace(self.params, sandwich_probability=Fraction(1))
        large = max_sandwich_safe_quote(FRESH, schedule(), Fraction(1)) + 1
        self.assertFalse(is_sandwich_safe(FRESH, large, schedule(), Fraction(1)))
        outcome = self.buy(flat_path(), quote_in=large, params=params, sandwich_draw=ALWAYS)
        expected = buy_exact_quote_in(FRESH, large, schedule()).base
        self.assertEqual(outcome.status, "filled")
        self.assertTrue(outcome.sandwiched)
        self.assertEqual(outcome.base_received, expected * 9_800 // 10_000)
        self.assertLess(outcome.base_received, expected)

    def test_sandwich_does_not_touch_a_small_buy(self) -> None:
        params = replace(self.params, sandwich_probability=Fraction(1))
        small = max_sandwich_safe_quote(FRESH, schedule(), Fraction(1, 2))
        outcome = self.buy(flat_path(), quote_in=small, params=params, sandwich_draw=ALWAYS)
        self.assertFalse(outcome.sandwiched)
        self.assertEqual(outcome.base_received, buy_exact_quote_in(FRESH, small, schedule()).base)

    def test_sandwich_needs_the_draw_below_the_probability(self) -> None:
        params = replace(self.params, sandwich_probability=Fraction(1, 10))
        large = LAMPORTS * 5
        self.assertFalse(
            self.buy(
                flat_path(), quote_in=large, params=params, sandwich_draw=Fraction(1, 10)
            ).sandwiched
        )
        self.assertTrue(
            self.buy(
                flat_path(), quote_in=large, params=params, sandwich_draw=Fraction(1, 11)
            ).sandwiched
        )

    def test_no_future_information(self) -> None:
        base = StatePath(
            [PathPoint(0, FRESH), PathPoint(10_500, price_up(FRESH, 1))], [(0, 100_000)]
        )
        extended = StatePath(
            [
                PathPoint(0, FRESH),
                PathPoint(10_500, price_up(FRESH, 1)),
                PathPoint(11_601, price_up(FRESH, 90)),
                PathPoint(50_000, replace(FRESH, base_vault=1)),
            ],
            [(0, 100_000)],
        )
        self.assertEqual(self.buy(base), self.buy(extended))
        self.assertEqual(self.buy(base).status, "filled")

    def test_lamports_spent_covers_budget_network_and_rent(self) -> None:
        costs = NetworkCosts(tip=7_000)
        outcome = self.buy(flat_path(), costs=costs)
        self.assertEqual(
            outcome.lamports_spent, LAMPORTS + costs.landed_success() + costs.token_account_rent
        )
        no_rent = self.buy(flat_path(), costs=costs, open_token_account=False)
        self.assertEqual(no_rent.lamports_spent, LAMPORTS + costs.landed_success())
        self.assertEqual(no_rent.rent_locked, 0)

    def test_pool_fee_stress_surcharge_is_exact(self) -> None:
        base = self.buy(flat_path())
        stressed = self.buy(
            flat_path(), params=replace(self.params, pool_fee_multiplier=Fraction(3, 2))
        )
        swap = base.swap
        fees = swap.lp_fee + swap.protocol_fee + swap.creator_fee
        self.assertEqual(stressed.lamports_spent - base.lamports_spent, -(-fees // 2))
        self.assertEqual(stressed.base_received, base.base_received)

    def test_stressed_params_double_the_latency(self) -> None:
        outcome = self.buy(flat_path(), params=self.params.stressed())
        self.assertEqual(outcome.landing_ms - outcome.decision_ms, 3_200)

    def test_draws_outside_the_unit_interval_are_rejected(self) -> None:
        for bad in (Fraction(-1, 10), Fraction(1), Fraction(3, 2)):
            with self.assertRaises(ValueError):
                self.buy(flat_path(), drop_draw=bad)
            with self.assertRaises(ValueError):
                self.buy(flat_path(), sandwich_draw=bad)


TOKENS = buy_exact_quote_in(FRESH, LAMPORTS, schedule()).base


def price_down(state: PoolState, percent: int) -> PoolState:
    """Same pool with the effective quote reserves ``percent`` % lower (the token pays less)."""
    return replace(state, quote_vault=state.quote_vault - state.effective_quote * percent // 100)


def shifted(state: PoolState, base_in: int) -> PoolState:
    """Independent restatement of the flow-preserving state (our tokens stay out of the pool)."""
    base = state.base_vault - base_in
    effective = state.effective_quote * state.base_vault // base
    return replace(
        state, base_vault=base, quote_vault=state.quote_vault + effective - state.effective_quote
    )


class SellTests(unittest.TestCase):
    params = ExecutionParams()
    costs = NetworkCosts()

    def sell(
        self,
        path: StatePath,
        base_in: int = TOKENS,
        decision_ms: int = 10_000,
        *,
        params: ExecutionParams | None = None,
        drop_draw: Fraction = NEVER,
        costs: NetworkCosts | None = None,
        **kwargs,
    ):
        return execute_sell(
            path,
            decision_ms,
            base_in,
            schedule(),
            params or self.params,
            costs or self.costs,
            drop_draw=drop_draw,
            **kwargs,
        )

    def test_stable_price_fills_and_nets_the_network_cost(self) -> None:
        outcome = self.sell(flat_path())
        expected = sell_exact_base_in(FRESH, TOKENS, schedule())
        self.assertEqual(outcome.status, "filled")
        self.assertEqual(outcome.swap, expected)
        self.assertEqual(outcome.base_sold, TOKENS)
        self.assertEqual(outcome.lamports_received, expected.quote - self.costs.landed_success())
        self.assertEqual((outcome.decision_ms, outcome.landing_ms), (10_000, 11_600))

    def test_fill_uses_the_state_at_landing(self) -> None:
        after = price_down(FRESH, 1)
        path = StatePath([PathPoint(0, FRESH), PathPoint(11_000, after)], [(0, 100_000)])
        outcome = self.sell(path)
        self.assertEqual(outcome.status, "filled")
        self.assertEqual(outcome.swap, sell_exact_base_in(after, TOKENS, schedule()))

    def test_price_falling_beyond_the_tolerance_reverts(self) -> None:
        path = StatePath(
            [PathPoint(0, FRESH), PathPoint(11_000, price_down(FRESH, 5))], [(0, 100_000)]
        )
        outcome = self.sell(path)
        self.assertEqual(outcome.status, "reverted")
        self.assertEqual(
            (outcome.base_sold, outcome.lamports_received), (0, -self.costs.landed_reverted())
        )
        self.assertIsNone(outcome.swap)

    def test_extra_slippage_widens_the_tolerance_and_is_capped(self) -> None:
        # a 4 % fall beats the 2 % tolerance but not 2 % + 3 %
        path = StatePath(
            [PathPoint(0, FRESH), PathPoint(11_000, price_down(FRESH, 4))], [(0, 100_000)]
        )
        self.assertEqual(self.sell(path).status, "reverted")
        self.assertEqual(self.sell(path, extra_slippage_bps=300).status, "filled")
        self.assertEqual(self.sell(path, extra_slippage_bps=1_000_000).status, "filled")

    def test_dropped_sell_costs_nothing(self) -> None:
        outcome = self.sell(flat_path(), drop_draw=ALWAYS)
        self.assertEqual(
            (outcome.status, outcome.lamports_received, outcome.base_sold), ("dropped", 0, 0)
        )

    def test_unknown_when_not_covered(self) -> None:
        self.assertEqual(
            self.sell(StatePath([PathPoint(0, FRESH)], [(0, 5_000)])).status, "unknown"
        )
        self.assertEqual(
            self.sell(StatePath([PathPoint(0, FRESH)], [(0, 11_000)]), drop_draw=ALWAYS).status,
            "unknown",
        )

    def test_invalid_sell_is_rejected_at_decision(self) -> None:
        outcome = self.sell(flat_path(), base_in=0)
        self.assertEqual((outcome.status, outcome.lamports_received), ("rejected", 0))

    def test_stress_surcharge_lowers_the_proceeds_exactly(self) -> None:
        base = self.sell(flat_path())
        stressed = self.sell(
            flat_path(), params=replace(self.params, pool_fee_multiplier=Fraction(3, 2))
        )
        swap = base.swap
        fees = swap.lp_fee + swap.protocol_fee + swap.creator_fee
        self.assertEqual(base.lamports_received - stressed.lamports_received, -(-fees // 2))

    def test_no_future_information(self) -> None:
        base = StatePath(
            [PathPoint(0, FRESH), PathPoint(10_500, price_down(FRESH, 1))], [(0, 100_000)]
        )
        extended = StatePath(
            [
                PathPoint(0, FRESH),
                PathPoint(10_500, price_down(FRESH, 1)),
                PathPoint(11_601, price_down(FRESH, 90)),
            ],
            [(0, 100_000)],
        )
        self.assertEqual(self.sell(base), self.sell(extended))
        self.assertEqual(self.sell(base).status, "filled")

    def test_flow_preserving_state_is_the_shifted_curve(self) -> None:
        outcome = self.sell(flat_path(), counterfactual="flow_preserving")
        self.assertEqual(
            outcome.swap, sell_exact_base_in(shifted(FRESH, TOKENS), TOKENS, schedule())
        )

    def test_flow_preserving_pays_more_than_price_taking(self) -> None:
        taking = self.sell(flat_path())
        preserving = self.sell(flat_path(), counterfactual="flow_preserving")
        self.assertGreater(preserving.lamports_received, taking.lamports_received)

    def test_flow_preserving_rejects_selling_the_whole_base_vault(self) -> None:
        outcome = self.sell(flat_path(), base_in=FRESH.base_vault, counterfactual="flow_preserving")
        self.assertEqual(outcome.status, "rejected")

    def test_flow_preserving_applies_at_landing_too(self) -> None:
        path = StatePath(
            [PathPoint(0, FRESH), PathPoint(11_000, replace(FRESH, base_vault=TOKENS))],
            [(0, 100_000)],
        )
        # at landing the vault no longer exceeds the tokens sold: the shift is impossible
        outcome = self.sell(path, counterfactual="flow_preserving")
        self.assertEqual(outcome.status, "reverted")

    def test_unknown_counterfactual_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.sell(flat_path(), counterfactual="optimistic")

    def test_immediate_round_trip_without_other_flow_only_loses_fees_and_network(self) -> None:
        costs = NetworkCosts()
        path = flat_path()  # the observed pool never saw our trade
        buy = execute_buy(
            path,
            10_000,
            LAMPORTS,
            schedule(),
            self.params,
            costs,
            drop_draw=NEVER,
            sandwich_draw=NEVER,
        )
        sell = sell_with_retries(
            path,
            20_000,
            buy.base_received,
            schedule(),
            self.params,
            costs,
            drop_draws=[NEVER] * 4,
            counterfactual="flow_preserving",
        )
        trip = round_trip(buy, sell, costs)
        self.assertEqual(trip.status, "closed")
        fees = (
            buy.swap.lp_fee
            + buy.swap.protocol_fee
            + buy.swap.creator_fee
            + sell.attempts[0].swap.lp_fee
            + sell.attempts[0].swap.protocol_fee
            + sell.attempts[0].swap.creator_fee
        )
        network = 2 * costs.landed_success()
        # the swaps leave the curve within a few lamports of rounding (floors and ceilings)
        self.assertLessEqual(abs(trip.net_lamports + fees + network), 5)
        self.assertGreater(fees, 0)
        # by contrast, selling into the observed pool as it is makes us pay our own impact
        taking = sell_with_retries(
            path, 20_000, buy.base_received, schedule(), self.params, costs, drop_draws=[NEVER] * 4
        )
        self.assertLess(round_trip(buy, taking, costs).net_lamports, trip.net_lamports)


class SellSequenceTests(unittest.TestCase):
    params = ExecutionParams()
    costs = NetworkCosts()

    def run_sequence(
        self,
        path: StatePath,
        params: ExecutionParams | None = None,
        draws=None,
        base_in: int = TOKENS,
        **kwargs,
    ):
        params = params or self.params
        draws = draws if draws is not None else [NEVER] * (1 + params.sell_retries)
        return sell_with_retries(
            path, 10_000, base_in, schedule(), params, self.costs, drop_draws=draws, **kwargs
        )

    def test_first_attempt_fills_and_stops(self) -> None:
        sequence = self.run_sequence(flat_path())
        self.assertEqual(sequence.status, "filled")
        self.assertEqual(len(sequence.attempts), 1)
        self.assertEqual(sequence.base_sold, TOKENS)
        self.assertEqual(sequence.lamports_received, sequence.attempts[0].lamports_received)

    def test_retry_succeeds_thanks_to_the_added_tolerance(self) -> None:
        s1, s2 = price_down(FRESH, 4), price_down(price_down(FRESH, 4), 4)
        # attempt 0: decision 10_000 at FRESH, lands 11_600 at s1 (-4 %, beyond 2 %): reverts
        # attempt 1: decision 12_400 at s1, lands 14_000 at s2 (-4 % again): within 2 % + 3 %
        path = StatePath(
            [PathPoint(0, FRESH), PathPoint(11_000, s1), PathPoint(13_000, s2)], [(0, 100_000)]
        )
        sequence = self.run_sequence(path)
        first, second = sequence.attempts
        self.assertEqual((first.status, second.status), ("reverted", "filled"))
        self.assertEqual(first.decision_ms, 10_000)
        self.assertEqual(second.decision_ms, 10_000 + 1_600 + 800)
        self.assertEqual(second.swap, sell_exact_base_in(s2, TOKENS, schedule()))
        self.assertEqual(
            sequence.lamports_received,
            -self.costs.landed_reverted() + second.swap.quote - self.costs.landed_success(),
        )
        self.assertEqual(sequence.status, "filled")
        # without the added tolerance the second attempt reverts as well
        strict = replace(self.params, retry_extra_slippage_bps=0)
        self.assertEqual(self.run_sequence(path, strict).attempts[1].status, "reverted")

    def test_dropped_attempt_is_retried(self) -> None:
        sequence = self.run_sequence(flat_path(), draws=[ALWAYS, NEVER, NEVER, NEVER])
        self.assertEqual([a.status for a in sequence.attempts], ["dropped", "filled"])
        self.assertEqual(sequence.lamports_received, sequence.attempts[1].lamports_received)

    def test_stops_on_unknown_and_keeps_the_costs_already_paid(self) -> None:
        bad = replace(FRESH, quote_vault=1_000)  # cannot cover the sell
        path = StatePath(
            [PathPoint(0, FRESH), PathPoint(11_000, bad), PathPoint(12_000, FRESH)], [(0, 13_000)]
        )  # attempt 1 decides at 12_400 but lands at 14_000
        sequence = self.run_sequence(path)
        self.assertEqual([a.status for a in sequence.attempts], ["reverted", "unknown"])
        self.assertEqual(sequence.status, "unknown")
        self.assertEqual(sequence.lamports_received, -self.costs.landed_reverted())
        self.assertEqual(sequence.base_sold, 0)

    def test_impossible_sell_reverts_every_attempt_and_stays_unsold(self) -> None:
        bad = replace(FRESH, quote_vault=1_000)  # real balance cannot cover the output
        with self.assertRaises(SwapError):
            sell_exact_base_in(bad, TOKENS, schedule())
        # sellable when the bot decides, drained when its transaction lands, on every attempt
        points, now = [], 0
        for _ in range(4):
            points += [PathPoint(now, FRESH), PathPoint(now + 1_000, bad)]
            now += 2_400
        path = StatePath(points, [(0, 100_000)])
        sequence = sell_with_retries(
            path, 0, TOKENS, schedule(), self.params, self.costs, drop_draws=[NEVER] * 4
        )
        self.assertEqual([a.status for a in sequence.attempts], ["reverted"] * 4)
        self.assertEqual(sequence.status, "unsold")
        self.assertEqual(sequence.base_sold, 0)
        self.assertEqual(sequence.lamports_received, -4 * self.costs.landed_reverted())
        buy = execute_buy(
            flat_path(),
            0,
            LAMPORTS,
            schedule(),
            self.params,
            self.costs,
            drop_draw=NEVER,
            sandwich_draw=NEVER,
        )
        trip = round_trip(buy, sequence, self.costs)
        self.assertEqual(trip.status, "unsold")
        self.assertLessEqual(trip.net_return, -1)
        self.assertLess(trip.net_return, -1)

    def test_pool_that_is_never_sellable_ends_unsold_without_costs(self) -> None:
        bad = replace(FRESH, quote_vault=1_000)
        sequence = self.run_sequence(flat_path(bad))
        self.assertEqual([a.status for a in sequence.attempts], ["rejected"] * 4)
        self.assertEqual((sequence.status, sequence.lamports_received), ("unsold", 0))

    def test_missing_draws_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.run_sequence(flat_path(), draws=[NEVER] * 3)
        with self.assertRaises(ValueError):
            self.run_sequence(flat_path(), draws=[])

    def test_retry_count_follows_the_parameters(self) -> None:
        params = replace(self.params, sell_retries=1)
        sequence = self.run_sequence(flat_path(), params, draws=[ALWAYS, ALWAYS])
        self.assertEqual(len(sequence.attempts), 2)
        self.assertEqual(sequence.status, "unsold")
        self.assertEqual(sequence.lamports_received, 0)

    def test_rug_during_the_position_sells_at_the_price_after_the_fall(self) -> None:
        rug = PoolState(
            quote_vault=500_000_000,
            base_vault=900_000_000_000_000,
            virtual_quote=FRESH.virtual_quote,
        )
        path = StatePath([PathPoint(0, FRESH), PathPoint(100_000, rug)], [(0, 1_000_000)])
        buy = execute_buy(
            path,
            10_000,
            LAMPORTS,
            schedule(),
            self.params,
            self.costs,
            drop_draw=NEVER,
            sandwich_draw=NEVER,
        )
        self.assertEqual(buy.status, "filled")
        sequence = sell_with_retries(
            path,
            200_000,
            buy.base_received,
            schedule(),
            self.params,
            self.costs,
            drop_draws=[NEVER] * 4,
        )
        self.assertEqual(sequence.status, "filled")
        sold = sequence.attempts[-1]
        self.assertEqual(sold.swap, sell_exact_base_in(rug, buy.base_received, schedule()))
        before = sell_exact_base_in(FRESH, buy.base_received, schedule())
        self.assertLess(sold.swap.quote * 10, before.quote)
        self.assertEqual(round_trip(buy, sequence, self.costs).status, "closed")
        self.assertLess(round_trip(buy, sequence, self.costs).net_return, Fraction(-9, 10))


class RoundTripTests(unittest.TestCase):
    params = ExecutionParams()

    def trip(self, costs: NetworkCosts, path: StatePath | None = None, **kwargs):
        path = path or flat_path()
        buy = execute_buy(
            path,
            10_000,
            LAMPORTS,
            schedule(),
            self.params,
            costs,
            drop_draw=NEVER,
            sandwich_draw=NEVER,
            **kwargs,
        )
        sell = sell_with_retries(
            path, 20_000, buy.base_received, schedule(), self.params, costs, drop_draws=[NEVER] * 4
        )
        return buy, sell, round_trip(buy, sell, costs)

    def test_closed_trip_reconciles_with_swaps_and_costs(self) -> None:
        costs = NetworkCosts(tip=9_000)
        buy, sell, trip = self.trip(costs)
        self.assertEqual(trip.status, "closed")
        self.assertEqual(trip.net_lamports, trip.lamports_in - trip.lamports_out)
        out = buy.swap.quote + costs.landed_success() + costs.token_account_rent
        self.assertIn(trip.lamports_out - out, range(0, 6))  # the budget may exceed the swap
        self.assertEqual(
            trip.lamports_out, LAMPORTS + costs.landed_success() + costs.token_account_rent
        )
        fill = sell.attempts[-1].swap
        self.assertEqual(
            trip.lamports_in, fill.quote - costs.landed_success() + costs.token_account_rent
        )
        self.assertEqual(trip.net_return, Fraction(trip.net_lamports, trip.lamports_out))

    def test_rent_is_locked_and_recovered_on_close(self) -> None:
        costs = NetworkCosts()
        buy, sell, trip = self.trip(costs)
        self.assertEqual(buy.rent_locked, costs.token_account_rent)
        self.assertEqual(trip.lamports_in, sell.lamports_received + costs.token_account_rent)

    def test_rent_not_recovered_when_the_costs_say_so(self) -> None:
        costs = NetworkCosts(rent_recovered=False)
        buy, sell, trip = self.trip(costs)
        self.assertEqual(trip.lamports_in, sell.lamports_received)
        recovered = self.trip(NetworkCosts())[2]
        self.assertEqual(recovered.net_lamports - trip.net_lamports, costs.token_account_rent)

    def test_no_rent_when_the_account_already_exists(self) -> None:
        costs = NetworkCosts()
        buy, sell, trip = self.trip(costs, open_token_account=False)
        self.assertEqual(buy.rent_locked, 0)
        self.assertEqual(trip.lamports_in, sell.lamports_received)

    def test_not_entered_trips_report_what_was_paid(self) -> None:
        costs = NetworkCosts()
        empty = sell_with_retries(
            flat_path(), 0, 1, schedule(), self.params, costs, drop_draws=[ALWAYS] * 4
        )
        dropped = execute_buy(
            flat_path(),
            0,
            LAMPORTS,
            schedule(),
            self.params,
            costs,
            drop_draw=ALWAYS,
            sandwich_draw=NEVER,
        )
        trip = round_trip(dropped, empty, costs)
        self.assertEqual(
            (trip.status, trip.net_lamports, trip.net_return), ("not_entered", 0, None)
        )
        reverting = StatePath(
            [PathPoint(0, FRESH), PathPoint(500, price_up(FRESH, 10))], [(0, 100_000)]
        )
        reverted = execute_buy(
            reverting,
            0,
            LAMPORTS,
            schedule(),
            self.params,
            costs,
            drop_draw=NEVER,
            sandwich_draw=NEVER,
        )
        trip = round_trip(reverted, empty, costs)
        self.assertEqual(
            (trip.status, trip.net_lamports, trip.net_return),
            ("not_entered", -costs.landed_reverted(), None),
        )
        rejected = execute_buy(
            flat_path(), 0, 1, schedule(), self.params, costs, drop_draw=NEVER, sandwich_draw=NEVER
        )
        self.assertEqual(round_trip(rejected, empty, costs).status, "not_entered")

    def test_unknown_buy_or_sell_is_never_given_a_value(self) -> None:
        costs = NetworkCosts()
        blind = StatePath([PathPoint(0, FRESH)], [(500_000, 600_000)])
        unknown_buy = execute_buy(
            blind, 0, LAMPORTS, schedule(), self.params, costs, drop_draw=NEVER, sandwich_draw=NEVER
        )
        sell = sell_with_retries(
            flat_path(), 0, 1, schedule(), self.params, costs, drop_draws=[NEVER] * 4
        )
        trip = round_trip(unknown_buy, sell, costs)
        self.assertEqual(trip.status, "unknown")
        self.assertIsNone(trip.net_return)
        self.assertIsNone(trip.net_lamports)
        buy = execute_buy(
            flat_path(),
            0,
            LAMPORTS,
            schedule(),
            self.params,
            costs,
            drop_draw=NEVER,
            sandwich_draw=NEVER,
        )
        unknown_sell = sell_with_retries(
            StatePath([PathPoint(0, FRESH)], [(0, 100)]),
            0,
            buy.base_received,
            schedule(),
            self.params,
            costs,
            drop_draws=[NEVER] * 4,
        )
        trip = round_trip(buy, unknown_sell, costs)
        self.assertEqual(trip.status, "unknown")
        self.assertIsNone(trip.net_return)
        self.assertIsNone(trip.lamports_in)
        self.assertEqual(trip.lamports_out, buy.lamports_spent)


class NegativeParameterTests(unittest.TestCase):
    def test_negative_or_inconsistent_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            NetworkCosts(priority_fee=-5)
        with self.assertRaises(ValueError):
            ExecutionParams(drop_probability=Fraction(3, 2))
        with self.assertRaises(ValueError):
            sell_with_retries(
                flat_path(),
                0,
                TOKENS,
                schedule(),
                ExecutionParams(),
                NetworkCosts(),
                drop_draws=[NEVER],
            )


if __name__ == "__main__":
    unittest.main()
