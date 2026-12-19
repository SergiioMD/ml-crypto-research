"""PumpSwap decoding on real recorded transactions (tests/fixtures/puerta_a)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from cryptolab.solana.chain.codec import Reader, b58decode, b58encode
from cryptolab.solana.chain.pumpswap import (
    amm_actions,
    decode_create_pool_args,
    init_boost_events,
    pool_actions,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "puerta_a"


def load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class CodecTests(unittest.TestCase):
    def test_base58_round_trip_with_leading_zeros(self) -> None:
        for data in (b"", b"\0\0\x01\x02", bytes(range(32))):
            self.assertEqual(b58decode(b58encode(data)), data)
        self.assertEqual(b58encode(bytes(32)), "1" * 32)

    def test_reader_flags_reads_past_the_end(self) -> None:
        reader = Reader(b"\x01\x00", 0)
        self.assertEqual(reader.uint(2), 1)
        self.assertFalse(reader.overrun)
        self.assertEqual(reader.uint(8), 0)
        self.assertTrue(reader.overrun)


class TwoPoolTransactionTests(unittest.TestCase):
    def test_only_the_requested_pool_events_are_extracted(self) -> None:
        tx = load("two_pools_multi_hop.json")["transaction"]
        swaps = [a for a in amm_actions(tx) if a["type"] == "swap"]
        pools = [a["pool"] for a in swaps]
        self.assertEqual(len(set(pools)), 2)
        for pool in set(pools):
            mine = [a for a in pool_actions(tx, pool) if a["type"] == "swap"]
            self.assertEqual(len(mine), pools.count(pool))
            self.assertTrue(all(a["pool"] == pool and a["event"]["pool"] == pool for a in mine))
            # Emitted inside multi_hop_swap: no swap arguments of their own.
            self.assertTrue(
                all(a["context"] == "multi_hop_swap" and a["args"] is None for a in mine)
            )

    def test_several_swaps_of_one_pool_keep_execution_order(self) -> None:
        fixture = load("same_pool_two_swaps.json")
        tx, pool = fixture["transaction"], fixture["pool"]
        mine = [a for a in pool_actions(tx, pool) if a["type"] == "swap"]
        self.assertEqual(len(mine), 2)
        self.assertTrue(
            all(a["context"] is None and a["instruction"] == "buy_exact_quote_in" for a in mine)
        )
        # The second swap priced against the state the first one left: its quote reserves
        # are larger by what the first one added.
        first, second = (a["event"] for a in mine)
        self.assertGreater(second["pool_quote_token_reserves"], first["pool_quote_token_reserves"])
        self.assertLess(second["pool_base_token_reserves"], first["pool_base_token_reserves"])
        self.assertEqual(
            first["pool_base_token_reserves"] - first["base_amount_out"],
            second["pool_base_token_reserves"],
        )
        self.assertEqual(
            [a["args"]["spendable_quote_in"] for a in mine],
            [a["event"]["quote_amount_in"] for a in mine],
        )

    def test_other_pool_gets_nothing(self) -> None:
        fixture = load("same_pool_two_swaps.json")
        self.assertEqual(
            pool_actions(fixture["transaction"], "11111111111111111111111111111111"), []
        )


class MigrationDecodingTests(unittest.TestCase):
    def test_create_pool_arguments_and_init_boost_event(self) -> None:
        tx = load("migration_standard.json")["transaction"]
        actions = [a for a in amm_actions(tx) if a["type"] == "action"]
        names = [a["name"] for a in actions]
        self.assertIn("create_pool", names)
        create = actions[names.index("create_pool")]
        args = decode_create_pool_args(create["data"])
        self.assertTrue(args["has_is_mayhem_mode"])
        self.assertFalse(args["is_mayhem_mode"])
        (boost,) = init_boost_events(tx)
        self.assertEqual(boost["pool"], create["accounts"][0])
        self.assertGreater(boost["virtual_quote_reserves"], 0)


if __name__ == "__main__":
    unittest.main()
