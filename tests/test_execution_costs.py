"""Tests for the network cost model (no network)."""

from __future__ import annotations

import unittest
from dataclasses import FrozenInstanceError
from fractions import Fraction

from cryptolab.solana.execution.costs import NetworkCosts


class NetworkCostsTests(unittest.TestCase):
    def test_defaults(self) -> None:
        costs = NetworkCosts()
        self.assertEqual((costs.signature_fee, costs.priority_fee, costs.tip), (5_000, 100_000, 0))
        self.assertEqual(costs.token_account_rent, 1_574_800)
        self.assertTrue(costs.rent_recovered)

    def test_landed_costs(self) -> None:
        costs = NetworkCosts(signature_fee=5_000, priority_fee=100_000, tip=40_000)
        self.assertEqual(costs.landed_success(), 145_000)
        self.assertEqual(costs.landed_reverted(), 105_000)

    def test_tip_is_only_paid_on_success(self) -> None:
        costs = NetworkCosts(tip=1_000)
        self.assertEqual(costs.landed_success() - costs.landed_reverted(), 1_000)

    def test_scaled_rounds_up_and_leaves_signature_and_rent_alone(self) -> None:
        costs = NetworkCosts(priority_fee=100_001, tip=3)
        scaled = costs.scaled(Fraction(3, 2))
        self.assertEqual(scaled.priority_fee, 150_002)  # 150001.5 -> up
        self.assertEqual(scaled.tip, 5)  # 4.5 -> up
        self.assertEqual(scaled.signature_fee, costs.signature_fee)
        self.assertEqual(scaled.token_account_rent, costs.token_account_rent)
        self.assertEqual(scaled.rent_recovered, costs.rent_recovered)

    def test_scaled_by_zero_and_one(self) -> None:
        costs = NetworkCosts(tip=7)
        self.assertEqual(costs.scaled(Fraction(1)), costs)
        zero = costs.scaled(Fraction(0))
        self.assertEqual((zero.priority_fee, zero.tip), (0, 0))

    def test_negative_values_are_rejected(self) -> None:
        for field in ("signature_fee", "priority_fee", "tip", "token_account_rent"):
            with self.assertRaises(ValueError, msg=field):
                NetworkCosts(**{field: -1})
        with self.assertRaises(ValueError):
            NetworkCosts().scaled(Fraction(-1, 2))

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            NetworkCosts().tip = 5  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
