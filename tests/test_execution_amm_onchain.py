"""Exact reproduction of real PumpSwap swaps (versioned sample, no network).

The sample is ``tests/fixtures/pumpswap_swaps.json``, written by
``scripts/fetch_pumpswap_fixtures.py`` from full mainnet transactions. Each record holds
the instruction and its arguments, the pool state the program priced against and the
``BuyEvent``/``SellEvent`` the program emitted. Event fields used as ground truth:

* buy (exact base out): ``quote_amount_in`` is the swap amount, ``user_quote_amount_in``
  what the user paid (swap amount plus the three fees).
* buy_exact_quote_in: ``quote_amount_in`` is the whole budget the user paid,
  ``user_quote_amount_in`` the part that went into the swap (budget minus fees).
* sell: ``quote_amount_out`` is the gross swap output, ``user_quote_amount_out`` what the
  user received.
"""

from __future__ import annotations

import json
import unittest
from collections import Counter
from functools import cache
from pathlib import Path
from typing import Any

from cryptolab.solana.execution.amm import (
    PoolState,
    SwapResult,
    buy_exact_base_out,
    buy_exact_quote_in,
    sell_exact_base_in,
)
from cryptolab.solana.execution.fees import FeeSchedule

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "pumpswap_swaps.json"
ZERO_KEY = "11111111111111111111111111111111"
# Actions between two swaps that do not change reserves or fee buckets.
STATE_NEUTRAL = {"extend_account"}


@cache
def fixture() -> dict[str, Any]:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def pre_state(record: dict[str, Any]) -> PoolState:
    pool = fixture()["pools"][record["pool"]]
    pre = record["pre"]
    return PoolState(
        quote_vault=pre["quote_vault"],
        base_vault=pre["base_vault"],
        virtual_quote=pre["virtual_quote"],
        base_supply=pre["base_supply"],
        creator_fees=pre["creator_fees"],
        has_coin_creator=pool["coin_creator"] != ZERO_KEY,
        creator_fee_bps=pool["creator_fee_bps"],
        is_mayhem_mode=pool["is_mayhem_mode"],
    )


@cache
def fee_schedule() -> FeeSchedule:
    return FeeSchedule.load_snapshot()


def simulate(record: dict[str, Any]) -> SwapResult:
    schedule = fee_schedule()
    buyback = fixture()["global_config"]["buyback_basis_points"]
    state, args, variant = pre_state(record), record["args"], record["variant"]
    if record["instruction"] == "buy_exact_quote_in":
        return buy_exact_quote_in(
            state, args["spendable_quote_in"], schedule, variant=variant, buyback_bps=buyback
        )
    if record["instruction"] == "buy":
        return buy_exact_base_out(
            state, args["base_amount_out"], schedule, variant=variant, buyback_bps=buyback
        )
    return sell_exact_base_in(
        state, args["base_amount_in"], schedule, variant=variant, buyback_bps=buyback
    )


def actual(record: dict[str, Any]) -> dict[str, int]:
    """What the chain did, in the module's terms."""
    event = record["event"]
    common = {
        "lp_fee": event["lp_fee"],
        "protocol_fee": event["protocol_fee"],
        "creator_fee": event["coin_creator_fee"],
        "buyback_fee": event["buyback_fee"],
        "lp_bps": event["lp_fee_basis_points"],
        "protocol_bps": event["protocol_fee_basis_points"],
        "creator_bps": event["coin_creator_fee_basis_points"],
    }
    if record["instruction"] == "buy_exact_quote_in":
        return {
            "quote": event["quote_amount_in"],
            "quote_swapped": event["user_quote_amount_in"],
            "base": event["base_amount_out"],
            **common,
        }
    if record["instruction"] == "buy":
        return {
            "quote": event["user_quote_amount_in"],
            "quote_swapped": event["quote_amount_in"],
            "base": event["base_amount_out"],
            **common,
        }
    return {
        "quote": event["user_quote_amount_out"],
        "quote_swapped": event["quote_amount_out"],
        "base": event["base_amount_in"],
        **common,
    }


def predicted(result: SwapResult) -> dict[str, int]:
    return {
        "quote": result.quote,
        "quote_swapped": result.quote_swapped,
        "base": result.base,
        "lp_fee": result.lp_fee,
        "protocol_fee": result.protocol_fee,
        "creator_fee": result.creator_fee,
        "buyback_fee": result.buyback_fee,
        "lp_bps": result.rates.lp_bps,
        "protocol_bps": result.rates.protocol_bps,
        "creator_bps": result.rates.creator_bps,
    }


def label(record: dict[str, Any]) -> str:
    return f"{record['instruction']}_{record['variant']}"


class SampleRequirementsTests(unittest.TestCase):
    def test_sample_covers_what_the_brief_requires(self) -> None:
        swaps = fixture()["swaps"]
        self.assertGreaterEqual(len(swaps), 300)
        self.assertGreaterEqual(len({r["pool"] for r in swaps}), 6)
        classes = Counter(label(r) for r in swaps)
        for name in (
            "buy_v1",
            "buy_v2",
            "buy_exact_quote_in_v1",
            "buy_exact_quote_in_v2",
            "sell_v1",
            "sell_v2",
        ):
            self.assertGreater(classes[name], 0, name)
        tiers = {
            sum(predicted(simulate(r))[k] for k in ("lp_bps", "protocol_bps", "creator_bps"))
            for r in swaps
        }
        self.assertGreaterEqual(len(tiers), 3)
        self.assertIn(30, tiers)  # a high-capitalisation pool
        self.assertGreaterEqual(longest_consecutive_run(), 150)
        self.assertLess(FIXTURE.stat().st_size, 1_500_000)


def consecutive_pairs() -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], Counter[str]]:
    """Adjacent swaps of each sequence, and the count of pairs split by unmodelled actions."""
    by_sequence: dict[str, list[dict[str, Any]]] = {}
    for record in fixture()["swaps"]:
        by_sequence.setdefault(record["sequence"], []).append(record)
    pairs, skipped = [], Counter()
    for records in by_sequence.values():
        records.sort(key=lambda r: r["position"])
        for previous, current in zip(records, records[1:]):
            if current["position"] != previous["position"] + 1:
                skipped["not adjacent (duplicate removed)"] += 1
                continue
            unmodelled = [kind for kind in current["gap_before"] if kind not in STATE_NEUTRAL]
            if unmodelled:
                skipped["+".join(sorted(set(unmodelled)))] += 1
                continue
            pairs.append((previous, current))
    return pairs, skipped


def longest_consecutive_run() -> int:
    pairs, _ = consecutive_pairs()
    best, run, last = 1, 1, None
    for previous, current in pairs:
        run = run + 1 if last is previous else 2
        best, last = max(best, run), current
    return best


class ExactReproductionTests(unittest.TestCase):
    def test_every_swap_reproduces_exactly(self) -> None:
        mismatches: Counter[str] = Counter()
        totals: Counter[str] = Counter()
        examples: list[str] = []
        for record in fixture()["swaps"]:
            totals[label(record)] += 1
            got, want = predicted(simulate(record)), actual(record)
            if got != want:
                mismatches[label(record)] += 1
                if len(examples) < 5:
                    diff = {k: (got[k], want[k]) for k in want if got[k] != want[k]}
                    examples.append(f"{record['signature'][:12]} {label(record)} {diff}")
        self.assertEqual(
            sum(mismatches.values()),
            0,
            f"mismatches {dict(mismatches)} of {dict(totals)}: {examples}",
        )

    def test_state_after_matches_the_vault_balances_of_the_transaction(self) -> None:
        checked, failures = 0, []
        for record in fixture()["swaps"]:
            balances = record.get("vaults_tx")
            if not balances:
                continue
            checked += 1
            pre = (balances["quote_pre"], balances["base_pre"])
            after = simulate(record).state_after
            post = (balances["quote_post"], balances["base_post"])
            if pre != (record["pre"]["quote_vault"], record["pre"]["base_vault"]) or post != (
                after.quote_vault,
                after.base_vault,
            ):
                failures.append(record["signature"][:12])
        self.assertGreater(checked, 300)
        self.assertEqual(failures, [])


class StateEvolutionTests(unittest.TestCase):
    def test_state_after_equals_the_next_swap_state_before(self) -> None:
        pairs, skipped = consecutive_pairs()
        self.assertGreaterEqual(len(pairs), 300)
        failures = []
        for previous, current in pairs:
            after, expected = simulate(previous).state_after, pre_state(current)
            fields = ("quote_vault", "base_vault", "virtual_quote", "base_supply", "creator_fees")
            if any(getattr(after, f) != getattr(expected, f) for f in fields):
                failures.append(f"{previous['signature'][:12]}->{current['signature'][:12]}")
        self.assertEqual(failures, [])
        # Pairs split by actions this module does not model are excluded explicitly; they
        # are few and of known kinds only.
        self.assertLessEqual(
            set(skipped),
            {
                "boost_buy_and_burn",
                "multi_hop_swap",
                "boost_buy_and_burn+multi_hop_swap",
                "sweep_creator_fee",
                "sweep_protocol_fee",
                "create_pool",
            },
        )
        self.assertLess(sum(skipped.values()), len(pairs) // 10)


if __name__ == "__main__":
    unittest.main()
