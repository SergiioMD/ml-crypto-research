"""Unit and property tests for the exact PumpSwap swap math (no network)."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from cryptolab.solana.execution.amm import (
    PoolState,
    SwapError,
    buy_exact_base_out,
    buy_exact_quote_in,
    sell_exact_base_in,
)
from cryptolab.solana.execution.fees import FeeRates, FeeSchedule, fee_amount

LAMPORTS = 1_000_000_000
# A standard graduated pool as created by migration (values seen on chain, 11-11-2026).
STANDARD = PoolState(
    quote_vault=67_405_853_768, base_vault=206_900_000_000_000, virtual_quote=17_584_505_288
)
CIRCULATING = 793_100_000_000_000


def schedule() -> FeeSchedule:
    return FeeSchedule.load_snapshot()


class PoolStateTests(unittest.TestCase):
    def test_effective_quote_adds_signed_virtual_reserves(self) -> None:
        self.assertEqual(STANDARD.effective_quote, 67_405_853_768 + 17_584_505_288)
        negative = PoolState(quote_vault=1_000, base_vault=10, virtual_quote=-300)
        self.assertEqual(negative.effective_quote, 700)

    def test_market_cap_uses_mint_supply_and_effective_reserves(self) -> None:
        expected = STANDARD.effective_quote * 1_000_000_000_000_000 // 206_900_000_000_000
        self.assertEqual(STANDARD.market_cap_lamports(), expected)
        burned = replace(STANDARD, base_supply=900_000_000_000_000)
        self.assertLess(burned.market_cap_lamports(), expected)

    def test_mayhem_pools_use_the_fixed_total_supply(self) -> None:
        mayhem = replace(STANDARD, base_supply=900_000_000_000_000, is_mayhem_mode=True)
        self.assertEqual(mayhem.market_cap_lamports(), STANDARD.market_cap_lamports())

    def test_market_cap_of_empty_pool_raises(self) -> None:
        with self.assertRaises(SwapError):
            replace(STANDARD, base_vault=0).market_cap_lamports()


class FeeScheduleTests(unittest.TestCase):
    def test_extremes_of_the_schedule(self) -> None:
        fees = schedule()
        self.assertEqual(fees.rates_for(0), FeeRates(lp_bps=2, protocol_bps=93, creator_bps=30))
        self.assertEqual(fees.rates_for(0).total_bps, 125)
        self.assertEqual(fees.rates_for(10**30).total_bps, 30)
        self.assertEqual(fees.rates_for(10**30), FeeRates(lp_bps=20, protocol_bps=5, creator_bps=5))

    def test_tier_boundaries_are_inclusive_at_the_threshold(self) -> None:
        fees = schedule()
        self.assertEqual(fees.rates_for(420 * LAMPORTS - 1).total_bps, 125)
        self.assertEqual(
            fees.rates_for(420 * LAMPORTS), FeeRates(lp_bps=20, protocol_bps=5, creator_bps=95)
        )
        self.assertEqual(fees.rates_for(1_470 * LAMPORTS - 1).total_bps, 120)
        self.assertEqual(fees.rates_for(1_470 * LAMPORTS).total_bps, 115)
        self.assertEqual(fees.rates_for(98_240 * LAMPORTS - 1).total_bps, 33)
        self.assertEqual(fees.rates_for(98_240 * LAMPORTS).total_bps, 30)

    def test_snapshot_matches_its_embedded_account_data(self) -> None:
        path = Path(__file__).resolve().parents[1] / "config" / "pumpswap_fee_schedule.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        self.assertGreater(document["source"]["slot"], 0)
        self.assertEqual(len(document["fee_tiers"]), 25)
        import base64

        from_account = FeeSchedule.from_account_data(
            base64.b64decode(document["source"]["data_base64"])
        )
        self.assertEqual(from_account.tiers, schedule().tiers)

    def test_load_snapshot_rejects_tampered_tiers(self) -> None:
        path = Path(__file__).resolve().parents[1] / "config" / "pumpswap_fee_schedule.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        document["fee_tiers"][3]["creator_fee_bps"] += 1
        with tempfile.TemporaryDirectory() as folder:
            tampered = Path(folder) / "schedule.json"
            tampered.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaises(ValueError):
                FeeSchedule.load_snapshot(tampered)

    def test_from_account_data_rejects_other_accounts(self) -> None:
        with self.assertRaises(ValueError):
            FeeSchedule.from_account_data(b"\0" * 200)

    def test_fee_amount_rounds_up(self) -> None:
        self.assertEqual(fee_amount(28_516, 2), 6)
        self.assertEqual(fee_amount(10_000, 2), 2)
        self.assertEqual(fee_amount(0, 95), 0)


class SwapPropertyTests(unittest.TestCase):
    def test_bigger_buys_get_worse_and_convexly_worse_prices(self) -> None:
        fees = schedule()
        sizes = [LAMPORTS // 10 * k for k in range(1, 40)]
        # Average price in lamports per token, as an exact fraction compared by cross-product.
        results = [buy_exact_quote_in(STANDARD, size, fees) for size in sizes]
        for smaller, larger in zip(results, results[1:]):
            self.assertGreater(larger.quote * smaller.base, smaller.quote * larger.base)
        # Convex impact: the marginal tokens per extra lamport keep falling.
        marginal = [b.base - a.base for a, b in zip(results, results[1:])]
        for first, second in zip(marginal, marginal[1:]):
            self.assertLessEqual(second, first)

    def test_bigger_sells_get_worse_prices(self) -> None:
        fees = schedule()
        sizes = [10**12 * k for k in range(1, 40)]
        results = [sell_exact_base_in(STANDARD, size, fees) for size in sizes]
        for smaller, larger in zip(results, results[1:]):
            self.assertLess(larger.quote * smaller.base, smaller.quote * larger.base)

    def test_round_trip_loses_at_least_the_fees(self) -> None:
        # The buy-side LP fee stays in the reserves, so an immediate seller recovers part of
        # it: since qo = E'b/B <= (E+net+lp)(net-1)/(E+net-1) <= net+lp, the guaranteed loss
        # is every fee that leaves the pool (protocol and creator, both sides) plus the
        # sell-side LP fee. The loss also exceeds the buy-side LP fee minus what the curve
        # gives back, so it is strictly more than the fees that leave the pool.
        fees = schedule()
        for variant in ("v1", "v2"):
            for quote_in in (10**6, LAMPORTS, 20 * LAMPORTS):
                buy = buy_exact_quote_in(STANDARD, quote_in, fees, variant=variant)
                sell = sell_exact_base_in(buy.state_after, buy.base, fees, variant=variant)
                leaving_pool = (
                    buy.protocol_fee
                    + buy.creator_fee
                    + sell.lp_fee
                    + sell.protocol_fee
                    + sell.creator_fee
                )
                self.assertLessEqual(sell.quote, quote_in - leaving_pool)
                self.assertLess(sell.quote, quote_in - leaving_pool + buy.lp_fee)

    def test_effective_constant_product_never_decreases(self) -> None:
        fees = schedule()
        state = STANDARD
        steps = [
            ("buy", 3 * LAMPORTS),
            ("sell", 5 * 10**13),
            ("base", 10**13),
            ("buy", 7),
            ("sell", 1),
            ("buy", 40 * LAMPORTS),
            ("sell", 3 * 10**14),
        ]
        for variant in ("v1", "v2"):
            state = STANDARD
            for kind, amount in steps:
                before = state.effective_quote * state.base_vault
                if kind == "buy":
                    state = buy_exact_quote_in(state, amount, fees, variant=variant).state_after
                elif kind == "base":
                    state = buy_exact_base_out(state, amount, fees, variant=variant).state_after
                else:
                    state = sell_exact_base_in(state, amount, fees, variant=variant).state_after
                self.assertGreaterEqual(state.effective_quote * state.base_vault, before)

    def test_selling_all_circulating_tokens_keeps_real_balance_non_negative(self) -> None:
        fees = schedule()
        for variant in ("v1", "v2"):
            result = sell_exact_base_in(STANDARD, CIRCULATING, fees, variant=variant)
            self.assertGreaterEqual(result.state_after.quote_vault, 0)
            self.assertGreaterEqual(result.state_after.real_quote, 0)
            self.assertGreater(result.quote, 0)

    def test_v1_and_v2_charge_the_same_and_reach_the_same_price(self) -> None:
        fees = schedule()
        one = buy_exact_quote_in(STANDARD, LAMPORTS, fees, variant="v1")
        two = buy_exact_quote_in(STANDARD, LAMPORTS, fees, variant="v2")
        self.assertEqual(
            (one.quote, one.base, one.lp_fee, one.protocol_fee, one.creator_fee),
            (two.quote, two.base, two.lp_fee, two.protocol_fee, two.creator_fee),
        )
        self.assertEqual(one.state_after.effective_quote, two.state_after.effective_quote)
        kept = two.protocol_fee - two.buyback_fee + two.creator_fee
        self.assertEqual(two.state_after.quote_vault - one.state_after.quote_vault, kept)
        self.assertEqual(two.state_after.virtual_quote, STANDARD.virtual_quote - kept)
        self.assertEqual(two.state_after.creator_fees, two.creator_fee)
        self.assertEqual(two.state_after.protocol_fees, two.protocol_fee - two.buyback_fee)

    def test_buy_spends_exactly_the_budget(self) -> None:
        fees = schedule()
        for quote_in in (1_000, 123_456_789, 58_500_000_000):
            result = buy_exact_quote_in(STANDARD, quote_in, fees)
            self.assertEqual(result.quote, quote_in)
            self.assertEqual(
                result.quote_swapped + result.lp_fee + result.protocol_fee + result.creator_fee,
                quote_in,
            )

    def test_pool_without_coin_creator_charges_no_creator_fee(self) -> None:
        fees = schedule()
        state = replace(STANDARD, has_coin_creator=False)
        self.assertEqual(buy_exact_quote_in(state, LAMPORTS, fees).creator_fee, 0)
        self.assertEqual(sell_exact_base_in(state, 10**12, fees).creator_fee, 0)

    def test_pool_creator_fee_override_replaces_the_tier_rate(self) -> None:
        fees = schedule()
        state = replace(STANDARD, creator_fee_bps=100)
        result = sell_exact_base_in(state, 10**12, fees)
        self.assertEqual(result.rates.creator_bps, 100)
        self.assertEqual(result.rates.lp_bps, 2)


class InvalidInputTests(unittest.TestCase):
    def test_non_positive_or_non_integer_amounts_raise(self) -> None:
        fees = schedule()
        for bad in (0, -1, 1.5, True, "10"):
            with self.subTest(bad=bad):
                with self.assertRaises(SwapError):
                    buy_exact_quote_in(STANDARD, bad, fees)  # type: ignore[arg-type]
                with self.assertRaises(SwapError):
                    sell_exact_base_in(STANDARD, bad, fees)  # type: ignore[arg-type]
                with self.assertRaises(SwapError):
                    buy_exact_base_out(STANDARD, bad, fees)  # type: ignore[arg-type]

    def test_empty_pool_raises(self) -> None:
        fees = schedule()
        for state in (
            replace(STANDARD, base_vault=0),
            PoolState(quote_vault=0, base_vault=10**12, virtual_quote=0),
        ):
            with self.assertRaises(SwapError):
                buy_exact_quote_in(state, LAMPORTS, fees)
            with self.assertRaises(SwapError):
                sell_exact_base_in(state, 10**6, fees)

    def test_buying_the_whole_base_reserve_raises(self) -> None:
        with self.assertRaises(SwapError):
            buy_exact_base_out(STANDARD, STANDARD.base_vault, schedule())

    def test_budget_too_small_for_the_fees_raises(self) -> None:
        with self.assertRaises(SwapError):
            buy_exact_quote_in(STANDARD, 1, schedule())

    def test_sell_beyond_the_real_quote_balance_raises(self) -> None:
        # A pool whose price rests mostly on virtual reserves cannot pay out more than it holds.
        thin = PoolState(quote_vault=1 * LAMPORTS, base_vault=10**14, virtual_quote=50 * LAMPORTS)
        with self.assertRaises(SwapError):
            sell_exact_base_in(thin, 10**15, schedule())

    def test_sell_cannot_spend_fees_waiting_in_the_vault(self) -> None:
        state = PoolState(
            quote_vault=2 * LAMPORTS,
            base_vault=10**14,
            virtual_quote=50 * LAMPORTS - LAMPORTS,
            creator_fees=LAMPORTS,
        )
        self.assertEqual(state.real_quote, LAMPORTS)
        # About 1.48 SOL leaves the reserves: more than the real 1 SOL, less than the vault.
        with self.assertRaises(SwapError):
            sell_exact_base_in(state, 3 * 10**12, schedule())
        without_fees = replace(state, creator_fees=0)
        result = sell_exact_base_in(without_fees, 3 * 10**12, schedule())
        self.assertGreater(result.quote_swapped - result.lp_fee, LAMPORTS)

    def test_unknown_variant_raises(self) -> None:
        with self.assertRaises(SwapError):
            buy_exact_quote_in(STANDARD, LAMPORTS, schedule(), variant="v3")  # type: ignore


if __name__ == "__main__":
    unittest.main()
