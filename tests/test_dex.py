import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from cryptolab.afml.collect_dex import admit_profiles, choose_first_pool, collect_once, flatten
from cryptolab.afml.dex_dataset import build

A = "A" * 32
B = "B" * 32
PAIR = "C" * 32


class DexTests(unittest.TestCase):
    def test_discovery_does_not_evict_tokens_missing_from_latest_profiles(self):
        cohort = {}
        admit_profiles(cohort, [dict(chainId="solana", tokenAddress=A)], 100, 1)
        deferred = admit_profiles(cohort, [dict(chainId="solana", tokenAddress=B)], 200, 1)
        self.assertEqual(list(cohort), [A])
        self.assertEqual(cohort[A]["first_seen_ms"], 100)
        self.assertEqual(deferred, [B])

    def test_selects_only_base_token_pool_and_does_not_invent_missing_metrics(self):
        wrong = dict(
            chainId="solana",
            pairAddress="D" * 32,
            baseToken=dict(address=B),
            liquidity=dict(usd=1e9),
        )
        correct = dict(
            chainId="solana", pairAddress=PAIR, baseToken=dict(address=A), liquidity=dict(usd=2000)
        )
        self.assertIs(choose_first_pool(A, [wrong, correct]), correct)
        row = flatten(A, dict(pair_address=PAIR, first_seen_ms=100), correct, 200, "observed")
        self.assertIsNone(row["price_usd"])
        self.assertIsNone(row["holder_concentration"])
        self.assertFalse(row["execution_verified"])
        self.assertIsNone(row["buy_transaction_fraction"])

    def test_missing_pool_is_persisted_and_fixed_pool_is_not_switched(self):
        stage = [0]

        def fake(route):
            if route == "/token-profiles/latest/v1":
                payload = [dict(chainId="solana", tokenAddress=A)] if stage[0] == 0 else []
            elif route.startswith("/tokens/"):
                payload = [
                    dict(
                        chainId="solana",
                        pairAddress=PAIR,
                        baseToken=dict(address=A),
                        liquidity=dict(usd=1000),
                    )
                ]
            else:
                payload = (
                    {
                        "pairs": [
                            dict(
                                chainId="solana",
                                pairAddress=PAIR,
                                baseToken=dict(address=A),
                                priceUsd="1",
                            )
                        ]
                    }
                    if stage[0] == 0
                    else {"pairs": None}
                )
            return dict(received_ms=100 + stage[0] * 100, payload=payload)

        with tempfile.TemporaryDirectory() as name:
            first = collect_once(name, fetcher=fake)
            stage[0] = 1
            second = collect_once(name, fetcher=fake)
            cohort = json.loads((Path(name) / "cohort.json").read_text())
            rows = [
                json.loads(line)
                for line in (Path(name) / "observations.jsonl").read_text().splitlines()
            ]
        self.assertEqual(first["present"], 1)
        self.assertEqual(second["cohort_size"], 1)
        self.assertEqual(second["present"], 0)
        self.assertEqual(cohort[A]["pair_address"], PAIR)
        self.assertEqual(rows[1]["status"], "pool_missing")
        self.assertNotIn("price_usd", rows[1])

    def test_forward_outcome_never_replaces_missing_quote_with_later_survivor(self):
        data = pd.DataFrame(
            [
                dict(
                    token_address=A,
                    pair_address=PAIR,
                    observed_ms=t,
                    status=status,
                    price_usd=price,
                )
                for t, status, price in [
                    (0, "observed", 1.0),
                    (1000, "pool_missing", np.nan),
                    (1100, "observed", 2.0),
                ]
            ]
        )
        result = build(data, horizon_ms=1000, tolerance_ms=200)
        first = result.iloc[0]
        self.assertEqual(first.label_status, "future_pool_missing")
        self.assertTrue(np.isnan(first.gross_mark_return))
        self.assertEqual(first.label_available_ms, 1000)

    def test_future_marks_have_availability_clock_and_incomplete_tail(self):
        data = pd.DataFrame(
            [
                dict(
                    token_address=A,
                    pair_address=PAIR,
                    observed_ms=t,
                    status="observed",
                    price_usd=price,
                )
                for t, price in [(0, 1.0), (1100, 1.1)]
            ]
        )
        result = build(data, horizon_ms=1000, tolerance_ms=200)
        self.assertAlmostEqual(result.gross_mark_return.iloc[0], 0.1)
        self.assertEqual(result.label_available_ms.iloc[0], 1100)
        self.assertEqual(result.label_status.iloc[1], "pending_or_unobserved")
        self.assertFalse(result.executable_return.any())


if __name__ == "__main__":
    unittest.main()
