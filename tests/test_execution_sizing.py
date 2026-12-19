"""Tests for the sandwich-safe sizing rule (no network)."""

from __future__ import annotations

import unittest
from dataclasses import replace
from fractions import Fraction

from cryptolab.solana.execution.amm import PoolState
from cryptolab.solana.execution.fees import FeeSchedule
from cryptolab.solana.execution.sizing import is_sandwich_safe, max_sandwich_safe_quote

FRESH = PoolState(
    quote_vault=67_405_853_768, base_vault=206_900_000_000_000, virtual_quote=17_584_505_288
)


def schedule() -> FeeSchedule:
    return FeeSchedule.load_snapshot()


class SizingTests(unittest.TestCase):
    def test_fresh_pool_bound_matches_the_closed_form(self) -> None:
        self.assertEqual(FRESH.effective_quote, 84_990_359_056)
        expected = Fraction(1, 2) * Fraction(125, 10_000) * 84_990_359_056
        self.assertEqual(max_sandwich_safe_quote(FRESH, schedule()), expected.__floor__())

    def test_returned_value_is_safe_and_one_more_is_not(self) -> None:
        for safety in (Fraction(1, 2), Fraction(1), Fraction(1, 3)):
            q = max_sandwich_safe_quote(FRESH, schedule(), safety)
            self.assertTrue(is_sandwich_safe(FRESH, q, schedule(), safety))
            self.assertFalse(is_sandwich_safe(FRESH, q + 1, schedule(), safety))

    def test_safe_quote_grows_with_safety(self) -> None:
        low = max_sandwich_safe_quote(FRESH, schedule(), Fraction(1, 4))
        high = max_sandwich_safe_quote(FRESH, schedule(), Fraction(1))
        self.assertLess(low, high)

    def test_bound_uses_the_tier_of_the_state(self) -> None:
        rich = replace(FRESH, quote_vault=FRESH.quote_vault * 1_000)
        rates = schedule().rates_for(rich.market_cap_lamports())
        expected = Fraction(rates.total_bps, 10_000) * rich.effective_quote / 2
        self.assertEqual(max_sandwich_safe_quote(rich, schedule()), expected.__floor__())

    def test_zero_safety_allows_nothing(self) -> None:
        self.assertEqual(max_sandwich_safe_quote(FRESH, schedule(), Fraction(0)), 0)
        self.assertFalse(is_sandwich_safe(FRESH, 1, schedule(), Fraction(0)))

    def test_negative_safety_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            max_sandwich_safe_quote(FRESH, schedule(), Fraction(-1))
        with self.assertRaises(ValueError):
            is_sandwich_safe(FRESH, 10, schedule(), Fraction(-1))


if __name__ == "__main__":
    unittest.main()
