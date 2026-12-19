"""Gate A analysis, H2: floor price, state from a price, quiet floor, entries, exits, tickets.

Synthetic candles only; no study data is read.
"""

from __future__ import annotations

import math
import sys
import unittest
from fractions import Fraction
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _puerta_a_synth import (  # noqa: E402
    CREATION,
    candle,
    candle_meta,
    cohort_entry,
    floor_price,
)

from cryptolab.solana.execution.amm import (  # noqa: E402
    SwapError,
    buy_exact_quote_in,
    sell_exact_base_in,
)
from cryptolab.solana.execution.costs import NetworkCosts  # noqa: E402
from cryptolab.solana.execution.fees import FeeSchedule  # noqa: E402
from cryptolab.solana.study.analysis import h2  # noqa: E402
from cryptolab.solana.study.analysis.sale import feasible_sale_state  # noqa: E402

SCHEDULE = FeeSchedule.load_snapshot()
T0 = 1_780_000_020
DAY = 86_400
WEEK = "2026-W22"


def constants():
    return h2.floor_constants(cohort_entry("P", WEEK, t0=T0))


def series(rows: list[dict]) -> h2.Candles:
    return h2.Candles.from_frame(pd.DataFrame(rows))


PF = float(floor_price())  # lamports per raw unit


class ConstantsTests(unittest.TestCase):
    def test_floor_is_k0_over_10_30_and_about_4_28_percent_of_the_initial_price(self) -> None:
        c = constants()
        k0 = CREATION.effective_quote * CREATION.base_vault
        self.assertEqual(c.k0, k0)
        self.assertEqual(c.p_floor, Fraction(k0, 10**30))
        self.assertEqual(c.p_initial, Fraction(CREATION.effective_quote, CREATION.base_vault))
        self.assertAlmostEqual(float(c.p_floor / c.p_initial), 0.0428, places=3)

    def test_candle_price_is_sol_per_token_times_1000(self) -> None:
        self.assertEqual(h2.lamports_per_unit(0.5), Fraction(500))

    def test_null_virtual_quote_means_zero(self) -> None:
        entry = cohort_entry("P", WEEK, t0=T0)
        entry["virtual_quote_at_creation"] = None
        c = h2.floor_constants(entry)
        self.assertEqual(c.vq, 0)
        self.assertEqual(c.k0, CREATION.quote_vault * CREATION.base_vault)


class StateFromPriceTests(unittest.TestCase):
    def test_product_and_price_are_recovered(self) -> None:
        c = constants()
        for ratio in (1.0, 1.15, 1.7, 3.0, 23.0, 50.0):
            with self.subTest(ratio=ratio):
                p = Fraction(PF * ratio)
                s = h2.state_from_price(c, p)
                e = s.effective_quote
                self.assertLessEqual(e * s.base_vault, c.k0)
                self.assertGreater(e * s.base_vault, c.k0 - e)
                self.assertLess(abs(float(Fraction(e, s.base_vault) / p) - 1), 1e-9)
                self.assertEqual(s.quote_vault, max(0, e - c.vq))
                self.assertEqual(s.virtual_quote, e - s.quote_vault)


class QuietTests(unittest.TestCase):
    def test_quiet_needs_a_floor_close_that_ended_30_minutes_before(self) -> None:
        c = constants()
        s = series([candle(T0 + 300, PF * 1.10)])
        self.assertTrue(h2.is_quiet(s, c, T0 + 300 + 60 + 1_800))
        self.assertFalse(h2.is_quiet(s, c, T0 + 300 + 60 + 1_799))
        above = series([candle(T0 + 300, PF * 1.16)])
        self.assertFalse(h2.is_quiet(above, c, T0 + 10_000))
        busy = series([candle(T0 + 300, PF * 1.10), candle(T0 + 2_000, PF * 1.10)])
        self.assertFalse(h2.is_quiet(busy, c, T0 + 2_100))
        self.assertFalse(h2.is_quiet(series([]), c, T0 + 10_000))

    def test_boundary_1_15_is_exact(self) -> None:
        c = constants()
        exact = float(Fraction(115, 100) * c.p_floor)
        self.assertTrue(
            h2.is_quiet(series([candle(T0, exact)]), c, T0 + 5_000)
            == (Fraction(exact / 1000) * 1000 <= Fraction(115, 100) * c.p_floor)
        )


class H2aTests(unittest.TestCase):
    def test_enters_once_and_not_before_60_minutes(self) -> None:
        c = constants()
        s = series(
            [
                candle(T0, PF * 20),
                candle(T0 + 300, PF * 1.1),
                candle(T0 + 7_200, PF * 1.1),
                candle(T0 + 9_000, PF * 1.1),
            ]
        )
        entry = h2.h2a_entry(s, c, T0, observed_until=T0 + 14 * DAY)
        self.assertEqual(entry.time, T0 + 3_600)  # quiet since T0 + 2,160 but waits for 60 min
        self.assertEqual(entry.price_source, "close")
        self.assertEqual(entry.state, h2.buy_state(c, h2.lamports_per_unit(PF * 1.1 / 1000)))

    def test_waits_for_a_later_quiet_spell(self) -> None:
        c = constants()
        rows = [candle(T0 + 60 * k, PF * 1.1) for k in range(0, 90)]  # active for 90 minutes
        s = series(rows)
        entry = h2.h2a_entry(s, c, T0, observed_until=T0 + 14 * DAY)
        self.assertEqual(entry.time, T0 + 60 * 89 + 60 + 1_800)

    def test_no_entry_without_a_quiet_floor(self) -> None:
        c = constants()
        s = series([candle(T0 + 60 * k, PF * 3) for k in range(10)])
        self.assertIsNone(h2.h2a_entry(s, c, T0, observed_until=T0 + 14 * DAY))


class H2bTests(unittest.TestCase):
    def base_rows(self) -> list[dict]:
        return [candle(T0 + 300, PF * 1.1)]  # quiet from T0 + 2,160

    def test_buys_at_the_high_of_the_next_candle(self) -> None:
        c = constants()
        s = series(
            self.base_rows()
            + [candle(T0 + 2_400, PF * 1.5), candle(T0 + 2_460, PF * 1.6, high=PF * 2.4)]
        )
        entry = h2.h2b_entry(s, c)
        self.assertEqual(entry.time, T0 + 2_520)
        self.assertEqual(entry.price_source, "next_high")
        self.assertEqual(entry.state, h2.buy_state(c, h2.lamports_per_unit(PF * 2.4 / 1000)))

    def test_next_high_above_2_5_floor_means_no_entry(self) -> None:
        c = constants()
        s = series(
            self.base_rows()
            + [candle(T0 + 2_400, PF * 1.5), candle(T0 + 2_460, PF * 1.6, high=PF * 2.6)]
        )
        self.assertIsNone(h2.h2b_entry(s, c))
        self.assertEqual(h2.h2b_entry(s, c, explain=True), "next_high_above_limit")

    def test_trigger_needs_the_band_and_a_prior_quiet_instant(self) -> None:
        c = constants()
        early = series(
            [candle(T0 + 300, PF * 1.1), candle(T0 + 900, PF * 1.5), candle(T0 + 960, PF * 1.6)]
        )
        self.assertIsNone(h2.h2b_entry(early, c))  # the band candle came before any quiet
        above = series(
            self.base_rows() + [candle(T0 + 2_400, PF * 2.1), candle(T0 + 2_460, PF * 2.2)]
        )
        self.assertIsNone(h2.h2b_entry(above, c))

    def test_without_a_next_candle_buys_the_trigger_close_60_s_later(self) -> None:
        c = constants()
        s = series(
            self.base_rows()
            + [candle(T0 + 2_400, PF * 1.5), candle(T0 + 2_400 + 4 * DAY, PF * 1.6)]
        )
        entry = h2.h2b_entry(s, c)
        self.assertEqual(entry.time, T0 + 2_400 + 120)
        self.assertEqual(entry.price_source, "trigger_close")


class H2bEpisodeTests(unittest.TestCase):
    """Fix round 1: an episode starts quiet at the floor; the first close above 1.3x decides."""

    def test_a_candles_near_the_floor_are_skipped(self) -> None:
        c = constants()
        s = series(
            [candle(T0 + 300, PF * 1.1), candle(T0 + 2_400, PF * 1.1), candle(T0 + 2_460, PF * 1.6)]
        )
        entry = h2.h2b_entry(s, c)
        self.assertEqual(entry.time, T0 + 2_460 + 120)
        self.assertEqual(entry.price_source, "trigger_close")

    def test_b_band_close_on_the_way_down_is_not_a_trigger(self) -> None:
        c = constants()
        s = series(
            [
                candle(T0 + 300, PF * 1.1),
                candle(T0 + 2_400, PF * 2.4),
                candle(T0 + 2_460, PF * 1.7),
                candle(T0 + 2_520, PF * 1.6),
            ]
        )
        self.assertIsNone(h2.h2b_entry(s, c))
        self.assertEqual(h2.h2b_entry(s, c, explain=True), "no_trigger")

    def test_c_a_new_quiet_episode_can_trigger(self) -> None:
        c = constants()
        s = series(
            [
                candle(T0 + 300, PF * 1.1),
                candle(T0 + 2_400, PF * 2.4),
                candle(T0 + 2_460, PF * 1.7),
                candle(T0 + 2_520, PF * 1.1),
                candle(T0 + 6_000, PF * 1.5),
                candle(T0 + 6_060, PF * 1.6, high=PF * 2.0),
            ]
        )
        entry = h2.h2b_entry(s, c)
        self.assertEqual(entry.time, T0 + 6_060 + 60)
        self.assertEqual(entry.price_source, "next_high")
        self.assertEqual(entry.state, h2.buy_state(c, h2.lamports_per_unit(PF * 2.0 / 1000)))

    def test_d_a_failed_trigger_ends_the_search(self) -> None:
        c = constants()
        s = series(
            [
                candle(T0 + 300, PF * 1.1),
                candle(T0 + 2_400, PF * 1.5),
                candle(T0 + 2_460, PF * 1.6, high=PF * 2.6),
                candle(T0 + 2_520, PF * 1.1),
                candle(T0 + 6_000, PF * 1.5),
                candle(T0 + 6_060, PF * 1.6),
            ]
        )
        self.assertIsNone(h2.h2b_entry(s, c))
        self.assertEqual(h2.h2b_entry(s, c, explain=True), "next_high_above_limit")

    def test_e_never_quiet_at_the_floor(self) -> None:
        c = constants()
        s = series([candle(T0 + 60 * k, PF * 1.5) for k in range(5)])
        self.assertEqual(h2.h2b_entry(s, c, explain=True), "no_quiet")


class SensitivityTests(unittest.TestCase):
    PAIRS = [(1.1, 3.0), (1.1, 0.9), (2.0, 1.2), (1.15, 8.0), (2.4, 2.4), (1.0, 50.0)]

    def test_stress_never_beats_base_and_flow_never_trails_it(self) -> None:
        c = constants()
        for buy, sell in self.PAIRS:
            with self.subTest(buy=buy, sell=sell):
                b = h2.state_from_price(c, Fraction(PF * buy))
                s = h2.state_from_price(c, Fraction(PF * sell))
                base = h2.ticket(b, s, SCHEDULE)
                stress = h2.ticket(b, s, SCHEDULE, scenario="stress")
                flow = h2.ticket(b, s, SCHEDULE, scenario="flow_preserving")
                self.assertLess(stress["net_return"], base["net_return"]) if not base[
                    "sale_impossible"
                ] else self.assertLessEqual(stress["net_return"], base["net_return"])
                self.assertGreaterEqual(flow["net_return"], base["net_return"])

    def test_stress_accounting(self) -> None:
        from cryptolab.solana.execution.orders import _stress_surcharge

        c = constants()
        b = h2.state_from_price(c, Fraction(PF * 1.1))
        s = h2.state_from_price(c, Fraction(PF * 3))
        costs = NetworkCosts().scaled(Fraction(3, 2))
        fill = buy_exact_quote_in(b, 66_000_000, SCHEDULE)
        sale = sell_exact_base_in(s, fill.base, SCHEDULE)
        out = (
            66_000_000
            + costs.landed_success()
            + costs.token_account_rent
            + _stress_surcharge(fill, Fraction(3, 2))
        )
        back = (
            sale.quote
            - _stress_surcharge(sale, Fraction(3, 2))
            - costs.landed_success()
            + costs.token_account_rent
        )
        t = h2.ticket(b, s, SCHEDULE, scenario="stress")
        self.assertEqual((t["lamports_out"], t["lamports_in"]), (out, back))

    def test_flow_preserving_with_all_the_base_is_worth_zero(self) -> None:
        c = constants()
        b = h2.state_from_price(c, Fraction(PF * 1.1))
        tiny = h2.PoolState(quote_vault=10**12, base_vault=1_000, virtual_quote=0)
        t = h2.ticket(b, tiny, SCHEDULE, scenario="flow_preserving")
        self.assertTrue(t["sale_impossible"])
        self.assertEqual(t["lamports_in"], 0)

    def test_pool_tickets_carry_both_sensitivities(self) -> None:
        entry = cohort_entry("P", WEEK, t0=T0)
        frame = pd.DataFrame(PoolTicketsTests().rows())
        for t in h2.pool_tickets(entry, WEEK, frame, candle_meta("P", WEEK, T0), SCHEDULE):
            self.assertLess(t["net_return_stress"], t["net_return"])
            self.assertGreaterEqual(t["net_return_flow_preserving"], t["net_return"])

    def test_decision_ignores_the_sensitivities(self) -> None:
        rows = [
            {
                "pool": f"p{i}",
                "week": "2026-W22",
                "variant": "h2a",
                "status": "ticket",
                "net_return": v,
                "net_return_stress": -0.9,
                "net_return_flow_preserving": 5.0,
                "target": False,
                "days": 1.0,
                "sale_impossible": False,
                "lamports_out": 67_679_800,
                "cashback": False,
            }
            for i, v in enumerate([-0.2, -0.1, 0.05])
        ]
        m = h2.variant_metrics(pd.DataFrame(rows), ("2026-W22",), "h2a")
        self.assertEqual(m["decision"], "abandon")
        self.assertEqual((m["n_stress"], m["n_flow_preserving"]), (3, 3))
        self.assertAlmostEqual(m["mean_stress"], -0.9)
        self.assertAlmostEqual(m["mean_flow_preserving"], 5.0)
        flipped = pd.DataFrame(rows).assign(net_return_stress=5.0, net_return_flow_preserving=-0.9)
        self.assertEqual(h2.variant_metrics(flipped, ("2026-W22",), "h2a")["decision"], "abandon")


class FeasibleSaleTests(unittest.TestCase):
    """Fix round 2: the pessimistic sale never prices a pool holding more than supply - t."""

    def floor_state(self) -> h2.PoolState:
        return h2.state_from_price(constants(), constants().p_floor)

    def test_unchanged_when_feasible(self) -> None:
        state = h2.state_from_price(constants(), Fraction(PF * 3))
        self.assertIs(feasible_sale_state(state, 10**12), state)

    def test_capped_state_keeps_the_curve_and_can_be_sold(self) -> None:
        state = self.floor_state()
        tokens = 3_000_000_000_000
        self.assertGreater(state.base_vault + tokens, state.base_supply)
        capped = feasible_sale_state(state, tokens)
        self.assertEqual(capped.base_vault, state.base_supply - tokens)
        product = state.effective_quote * state.base_vault
        self.assertLessEqual(capped.effective_quote * capped.base_vault, product)
        self.assertGreater(capped.effective_quote * capped.base_vault, product - capped.base_vault)
        self.assertEqual(capped.virtual_quote, state.virtual_quote)
        with self.assertRaises(SwapError):
            sell_exact_base_in(state, tokens, SCHEDULE)
        sell_exact_base_in(capped, tokens, SCHEDULE)  # does not raise

    def test_tokens_at_or_above_supply_raise(self) -> None:
        with self.assertRaises(SwapError):
            feasible_sale_state(self.floor_state(), 10**15)


class FloorTicketTests(unittest.TestCase):
    def tickets(self):
        entry = cohort_entry("P", WEEK, t0=T0)
        frame = pd.DataFrame([candle(T0 + 300, PF)])
        return h2.pool_tickets(entry, WEEK, frame, candle_meta("P", WEEK, T0), SCHEDULE)

    def test_floor_round_trip_is_not_an_impossible_sale(self) -> None:
        t = self.tickets()[0]
        self.assertEqual((t["variant"], t["status"]), ("h2a", "ticket"))
        self.assertFalse(t["sale_impossible"])
        self.assertTrue(t["sale_capped"])
        self.assertGreater(t["net_return"], -0.08)
        self.assertLess(t["net_return"], -0.02)

    def test_floor_sensitivities_are_ordered(self) -> None:
        t = self.tickets()[0]
        self.assertLessEqual(t["net_return"], t["net_return_flow_preserving"])
        self.assertLessEqual(t["net_return_stress"], t["net_return"])

    def test_capped_count_is_reported(self) -> None:
        m = h2.variant_metrics(pd.DataFrame(self.tickets()), (WEEK,), "h2a")
        self.assertEqual(m["sale_capped"], 1)


class PriceAdjustmentTests(unittest.TestCase):
    def test_price_below_the_floor_rebuilds_the_floor_state(self) -> None:
        c = constants()
        below = h2.state_from_price(c, c.p_floor * Fraction(9, 10))
        self.assertEqual(below, h2.state_from_price(c, c.p_floor))
        self.assertLessEqual(below.base_vault, 10**15)
        self.assertLessEqual(h2.state_from_price(c, c.p_floor).base_vault, 10**15)

    def test_buy_and_sell_adjustments(self) -> None:
        c = constants()
        p = Fraction(PF * 3)

        def price(state):
            return Fraction(state.effective_quote, state.base_vault)

        self.assertAlmostEqual(float(price(h2.buy_state(c, p)) / p), 1.0125, places=8)
        self.assertAlmostEqual(float(price(h2.sell_state(c, p)) / p), 0.9875, places=8)
        self.assertEqual(h2.sell_state(c, c.p_floor), h2.state_from_price(c, c.p_floor))
        self.assertEqual(
            h2.buy_state(c, c.p_floor * Fraction(1, 2)),
            h2.state_from_price(c, c.p_floor * Fraction(10125, 20000)),
        )

    def test_time_exit_without_a_later_candle_uses_the_adjusted_entry_price(self) -> None:
        c = constants()
        entry = h2.Entry(time=T0, state=h2.buy_state(c, Fraction(PF * 3)), price_source="close")
        out = h2.exit_from(series([candle(T0 - 300, PF * 3)]), c, entry)
        self.assertFalse(out.target)
        self.assertEqual(out.state, h2.sell_state(c, h2.entry_price(entry)))


class ExitTests(unittest.TestCase):
    def test_target_sells_at_the_low_of_the_next_candle(self) -> None:
        c = constants()
        entry = h2.Entry(time=T0, state=h2.state_from_price(c, Fraction(PF)), price_source="close")
        p = h2.entry_price(entry)
        s = series(
            [
                candle(T0 + 600, float(p) * 1.9),
                candle(T0 + 660, float(p) * 2.01),
                candle(T0 + 720, float(p) * 2.5, low=float(p) * 1.7),
            ]
        )
        out = h2.exit_from(s, c, entry)
        self.assertTrue(out.target)
        self.assertEqual(out.time, T0 + 780)
        self.assertEqual(out.state, h2.sell_state(c, h2.lamports_per_unit(float(p) * 1.7 / 1000)))

    def test_target_without_a_next_candle_sells_at_that_close(self) -> None:
        c = constants()
        entry = h2.Entry(time=T0, state=h2.state_from_price(c, Fraction(PF)), price_source="close")
        p = float(h2.entry_price(entry))
        s = series([candle(T0 + 600, p * 2.2)])
        out = h2.exit_from(s, c, entry)
        self.assertTrue(out.target)
        self.assertEqual(out.time, T0 + 660)
        self.assertEqual(out.state, h2.sell_state(c, h2.lamports_per_unit(p * 2.2 / 1000)))

    def test_time_exit_after_three_days_at_the_last_close(self) -> None:
        c = constants()
        entry = h2.Entry(time=T0, state=h2.state_from_price(c, Fraction(PF)), price_source="close")
        p = float(h2.entry_price(entry))
        s = series(
            [
                candle(T0 - 100, p),
                candle(T0 + DAY, p * 1.5),
                candle(T0 + 3 * DAY - 61, p * 1.2),
                candle(T0 + 3 * DAY + 10, p * 5),
            ]
        )
        out = h2.exit_from(s, c, entry)
        self.assertFalse(out.target)
        self.assertEqual(out.time, T0 + 3 * DAY)
        self.assertEqual(out.state, h2.sell_state(c, h2.lamports_per_unit(p * 1.2 / 1000)))


class TicketTests(unittest.TestCase):
    def test_accounting_matches_the_brief(self) -> None:
        c = constants()
        costs = NetworkCosts()
        buy_state = h2.state_from_price(c, Fraction(PF * 1.1))
        sell_state = h2.state_from_price(c, Fraction(PF * 3))
        t = h2.ticket(buy_state, sell_state, SCHEDULE)
        fill = buy_exact_quote_in(buy_state, 66_000_000, SCHEDULE)
        out = 66_000_000 + costs.landed_success() + costs.token_account_rent
        back = (
            sell_exact_base_in(sell_state, fill.base, SCHEDULE).quote
            - costs.landed_success()
            + costs.token_account_rent
        )
        self.assertEqual(t["lamports_out"], out)
        self.assertEqual(t["lamports_in"], back)
        self.assertEqual(t["net_return"], float(Fraction(back - out, out)))
        self.assertFalse(t["sale_impossible"])

    def test_impossible_sale_is_worth_zero(self) -> None:
        c = constants()
        buy_state = h2.state_from_price(c, Fraction(PF * 1.1))
        # A vault genuinely drained while others still hold tokens (no cap applies).
        sell_state = h2.PoolState(
            quote_vault=0, base_vault=300_000_000_000_000, virtual_quote=40_000_000_000
        )
        t = h2.ticket(buy_state, sell_state, SCHEDULE)
        self.assertTrue(t["sale_impossible"])
        self.assertEqual(t["lamports_in"], 0)
        self.assertEqual(t["net_return"], -1.0)


class PoolTicketsTests(unittest.TestCase):
    def rows(self) -> list[dict]:
        return [
            candle(T0, PF * 20),
            candle(T0 + 300, PF * 1.1),
            candle(T0 + 5_000, PF * 1.5),
            candle(T0 + 5_060, PF * 1.6, high=PF * 2.0),
            candle(T0 + DAY, PF * 9, low=PF * 8),
            candle(T0 + DAY + 60, PF * 9, low=PF * 8),
        ]

    def test_one_ticket_per_variant_with_week_and_flags(self) -> None:
        entry = cohort_entry("P", WEEK, t0=T0, cashback=True)
        frame = pd.DataFrame(self.rows())
        tickets = h2.pool_tickets(entry, WEEK, frame, candle_meta("P", WEEK, T0), SCHEDULE)
        self.assertEqual([t["variant"] for t in tickets], ["h2a", "h2b"])
        self.assertTrue(all(t["status"] == "ticket" for t in tickets))
        self.assertTrue(all(t["target"] for t in tickets))
        self.assertTrue(all(t["cashback"] for t in tickets))

    def test_censored_when_observation_ends_before_entry_plus_three_days(self) -> None:
        entry = cohort_entry("P", WEEK, t0=T0)
        frame = pd.DataFrame(self.rows())
        meta = candle_meta("P", WEEK, T0, observed_until=T0 + 3_600 + 3 * DAY - 1)
        tickets = h2.pool_tickets(entry, WEEK, frame, meta, SCHEDULE)
        self.assertEqual(tickets[0]["status"], "censored")
        self.assertTrue(math.isnan(tickets[0]["net_return"]))

    def test_15s_candles_are_ignored(self) -> None:
        entry = cohort_entry("P", WEEK, t0=T0)
        frame = pd.DataFrame([candle(T0 + 300, PF * 1.1, kind="15s")])
        tickets = h2.pool_tickets(entry, WEEK, frame, candle_meta("P", WEEK, T0), SCHEDULE)
        self.assertEqual([t["status"] for t in tickets], ["no_entry", "no_entry"])


class VariantMetricsTests(unittest.TestCase):
    def test_metrics_leave_out_censored_and_trim_the_top_one_percent(self) -> None:
        rows = []
        for index, value in enumerate([0.5, -0.2, -0.1, 3.0]):
            rows.append(
                {
                    "pool": f"p{index}",
                    "week": "2026-W22" if index < 2 else "2026-W23",
                    "variant": "h2a",
                    "status": "ticket",
                    "net_return": value,
                    "target": value > 0,
                    "days": 1.5,
                    "sale_impossible": False,
                    "lamports_out": 67_679_800,
                    "cashback": False,
                }
            )
        rows.append(
            {
                "pool": "c",
                "week": "2026-W23",
                "variant": "h2a",
                "status": "censored",
                "net_return": math.nan,
                "target": False,
                "days": math.nan,
                "sale_impossible": False,
                "lamports_out": 67_679_800,
                "cashback": False,
            }
        )
        m = h2.variant_metrics(pd.DataFrame(rows), ("2026-W22", "2026-W23"), "h2a")
        self.assertEqual(m["tickets"], 4)
        self.assertEqual(m["censored"], 1)
        self.assertAlmostEqual(m["mean"], 0.8)
        self.assertAlmostEqual(m["mean_without_top_1pct"], (0.5 - 0.2 - 0.1) / 3)
        self.assertAlmostEqual(m["target_fraction"], 0.5)
        self.assertAlmostEqual(m["capital_days_per_ticket"], 1.5)
        self.assertEqual(m["simultaneous_tickets_2_65_sol"], 2_650_000_000 // 67_679_800)
        self.assertAlmostEqual(m["tickets_per_day_2_65_sol"], (2_650_000_000 // 67_679_800) / 1.5)
        self.assertLessEqual(m["bootstrap_p2_5"], m["bootstrap_p97_5"])
        self.assertIn(m["decision"], ("pass", "abandon"))


if __name__ == "__main__":
    unittest.main()
