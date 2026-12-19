"""Research panel variables: values on hand-made pools and the prefix-invariance test.

All pools are synthetic (exact AMM swaps from tests/_puerta_a_synth.py); no study data is read.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _puerta_a_synth import CREATOR, M, SwapBuilder, T, slot_by  # noqa: E402

from cryptolab.solana.execution.fees import FeeSchedule  # noqa: E402
from cryptolab.solana.research import features, outcomes  # noqa: E402

SOL = 1_000_000_000
MIN = 60_000
SCHEDULE = FeeSchedule.load_snapshot()


def fill_reserves(
    builder: SwapBuilder, wallet_sol: int = 10 * SOL, wallets: dict[str, int] | None = None
) -> None:
    """Give every row the operator's balances before the swap, as the events report them."""
    base: dict[str, int] = {}
    quote: dict[str, int] = {}
    for row in builder.rows:
        user = row["user"]
        quote.setdefault(user, (wallets or {}).get(user, wallet_sol))
        paid = max(row["quote_amount"], row["user_quote_amount"])
        if row["kind"] == "buy" and quote[user] < paid:
            quote[user] = paid  # topped up before the buy
        if row["kind"] == "sell" and base.get(user, 0) < row["base_amount"]:
            base[user] = row["base_amount"]  # tokens held from before the migration
        row["user_base_token_reserves"] = base.get(user, 0)
        row["user_quote_token_reserves"] = quote[user]
        if row["kind"] == "buy":
            base[user] = base.get(user, 0) + row["base_amount"]
            quote[user] -= max(row["quote_amount"], row["user_quote_amount"])
        else:
            base[user] = base.get(user, 0) - row["base_amount"]
            quote[user] += row["user_quote_amount"]


def busy_pool(name: str = "BUSY") -> SwapBuilder:
    """Twenty minutes of mixed activity: snipers, a creator, rotators, a whale."""
    b = SwapBuilder(pool=name)
    b.swap(T(M), "buy", SOL // 2, user="SNIPE1")  # migration slot
    b.swap(T(M + 1), "buy", SOL // 4, user="SNIPE2")
    b.swap(20_000, "buy", 3 * SOL, user="WHALE")
    b.swap(25_000, "buy", SOL // 20, user="SMALL")
    b.swap(40_000, "sell", 50_000_000_000, user="SNIPE1")
    b.swap(70_000, "buy", SOL, user=CREATOR)
    b.swap(95_000, "buy", SOL // 10, user="A")
    b.swap(95_000, "buy", SOL // 10, user="B")
    b.swap(130_000, "sell", 100_000_000_000, user="WHALE")
    b.swap(170_000, "sell", 20_000_000_000, user=CREATOR)
    for k in range(10):
        b.swap(
            200_000 + 30_000 * k,
            "buy" if k % 3 else "sell",
            SOL // 5 if k % 3 else 5_000_000_000,
            user=f"R{k % 4}",
        )
    b.swap(9 * MIN, "buy", SOL // 3, user="LATE")
    b.swap(14 * MIN, "sell", 30_000_000_000, user="WHALE")
    b.swap(19 * MIN, "buy", SOL, user="LATE2")
    return b


def pool_of(
    builder: SwapBuilder, *, meta: dict[str, Any] | None = None, entry: dict[str, Any] | None = None
) -> features.PoolInput:
    fill_reserves(builder)
    return features.pool_input(
        meta or builder.meta(),
        builder.table(),
        week="2026-W22",
        entry=entry or {"is_cashback_coin": False, "creator": None},
    )


def same(a: dict[str, float], b: dict[str, float]) -> list[str]:
    """Keys whose values differ (NaN equals NaN)."""
    out = []
    for key in sorted(set(a) | set(b)):
        x, y = a.get(key), b.get(key)
        if x is None or y is None:
            out.append(key)
        elif isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y):
            continue
        elif x != y:
            out.append(key)
    return out


class PrefixInvarianceTests(unittest.TestCase):
    """Truncating, or rewriting, the operations after t never changes the row at t."""

    def test_truncation_and_rewritten_future_leave_every_variable_unchanged(self) -> None:
        for t_min in (1, 2, 3, 5, 10, 15):
            t = t_min * MIN
            full_builder = busy_pool()
            full = pool_of(full_builder)
            reference = features.features_at(full, t, SCHEDULE)

            truncated_builder = busy_pool()
            truncated_builder.rows = [r for r in truncated_builder.rows if r["slot"] <= slot_by(t)]
            truncated = pool_of(truncated_builder)
            self.assertEqual(
                same(reference, features.features_at(truncated, t, SCHEDULE)),
                [],
                f"truncated at {t_min} min",
            )

            rewritten_builder = busy_pool()
            rewritten_builder.rows = [r for r in rewritten_builder.rows if r["slot"] <= slot_by(t)]
            # A different future: a creator dump, a whale and new snipers-looking wallets.
            self._rebase(rewritten_builder)
            rewritten_builder.swap(t + 400, "sell", 40_000_000_000, user=CREATOR)
            rewritten_builder.swap(t + 5_000, "buy", 20 * SOL, user="NEWWHALE")
            rewritten_builder.swap(t + 6_000, "sell", 90_000_000_000_000, user="NEWWHALE")
            rewritten_builder.swap(t + 3 * MIN, "buy", SOL, user="SNIPE1")
            rewritten = pool_of(rewritten_builder)
            changed = features.features_at(rewritten, t, SCHEDULE)
            self.assertEqual(same(reference, changed), [], f"rewritten after {t_min} min")

            # The outcomes do see the future: the test would notice a leak into x_.
            y_full = outcomes.outcomes_at(full, t, SCHEDULE)
            y_rewritten = outcomes.outcomes_at(rewritten, t, SCHEDULE)
            self.assertNotEqual(same(y_full, y_rewritten), [])

    @staticmethod
    def _rebase(builder: SwapBuilder) -> None:
        """Recompute the builder's running state from its kept rows (exact AMM replay)."""
        from cryptolab.solana.execution.amm import buy_exact_quote_in, sell_exact_base_in

        state = builder.creation
        for row in builder.rows:
            fn = buy_exact_quote_in if row["kind"] == "buy" else sell_exact_base_in
            state = fn(state, row["arg_amount"], builder.replay, variant="v1").state_after
        builder.state = state

    def test_actions_after_t_are_dropped(self) -> None:
        b = busy_pool("ACT")
        meta = b.meta()
        # An unmodelled action right after t would end the coverage of the full path there.
        meta["actions"] = [
            {
                "slot": slot_by(2 * MIN) + 3,
                "after_seq": 7,
                "name": "sweep_protocol_fee",
                "part_of_creation": False,
            }
        ]
        with_action = pool_of(b, meta=meta)
        kept_meta, kept_rows = features.prefix(with_action.meta, with_action.frame, 2 * MIN)
        self.assertEqual(kept_meta["actions"], [])
        self.assertEqual(len(kept_rows), 8)
        without = pool_of(busy_pool("ACT"))
        self.assertEqual(
            same(
                features.features_at(with_action, 2 * MIN, SCHEDULE),
                features.features_at(without, 2 * MIN, SCHEDULE),
            ),
            [],
        )

    def test_no_variable_depends_on_outcome_columns(self) -> None:
        pool = pool_of(busy_pool())
        x = features.features_at(pool, 5 * MIN, SCHEDULE)
        self.assertTrue(all(key.startswith("x_") for key in x))


class ValueTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pool = pool_of(busy_pool())

    def test_flow_counts_and_volumes(self) -> None:
        x = features.features_at(self.pool, 2 * MIN, SCHEDULE)
        # Up to 120 s: buys SNIPE1, SNIPE2, WHALE, SMALL, CREATOR, A, B; one sell (SNIPE1).
        self.assertEqual(x["x_n_buys_all"], 7)
        self.assertEqual(x["x_n_sells_all"], 1)
        self.assertAlmostEqual(x["x_vol_buy_all"], 0.5 + 0.25 + 3 + 0.05 + 1 + 0.1 + 0.1, places=6)
        self.assertAlmostEqual(x["x_imb_n_all"], (7 - 1) / 8)
        self.assertAlmostEqual(x["x_rate_all"], 8 / 2)
        # Last 30 s (90 s, 120 s]: A and B only.
        self.assertEqual(x["x_n_buys_30s"], 2)
        self.assertEqual(x["x_n_sells_30s"], 0)
        self.assertAlmostEqual(x["x_rate_30s"], 2 / 0.5)
        self.assertAlmostEqual(x["x_imb_vol_30s"], 1.0)

    def test_sizes(self) -> None:
        x = features.features_at(self.pool, 2 * MIN, SCHEDULE)
        self.assertAlmostEqual(x["x_buy_max_all"], 3.0, places=6)
        self.assertAlmostEqual(x["x_buy_med_all"], 0.25, places=6)
        self.assertAlmostEqual(x["x_large_frac_all"], 1 / 8)
        self.assertAlmostEqual(x["x_small_frac_all"], 2 / 8)  # SMALL and the 0.02 SOL sell
        self.assertGreater(x["x_top_share_all"], 0.5)

    def test_wallets_snipers_holdings_and_creator(self) -> None:
        x = features.features_at(self.pool, 2 * MIN, SCHEDULE)
        self.assertEqual(x["x_buyers_all"], 7)
        self.assertEqual(x["x_sellers_all"], 1)
        self.assertEqual(x["x_new_wallets_30s"], 2)
        self.assertEqual(x["x_sniper_n"], 2)  # SNIPE1 and SNIPE2 in the first slots
        self.assertAlmostEqual(x["x_sniper_sold_frac"], 0.5)
        self.assertLess(x["x_sniper_kept_frac"], 1.0)
        self.assertAlmostEqual(x["x_buyers_kept_frac"], 6 / 7)
        self.assertEqual(x["x_creator_traded"], 1.0)
        self.assertEqual(x["x_creator_sold"], 0.0)
        self.assertAlmostEqual(x["x_creator_net_sol"], 1.0, places=6)
        self.assertGreater(x["x_hhi"], 0)
        self.assertLessEqual(x["x_top5_share"], x["x_top10_share"])
        later = features.features_at(self.pool, 3 * MIN, SCHEDULE)
        self.assertEqual(later["x_creator_sold"], 1.0)
        self.assertAlmostEqual(
            later["x_creator_min_since_last"], (3 * MIN - T(slot_by(170_000))) / MIN
        )

    def test_rotators(self) -> None:
        x = features.features_at(self.pool, 2 * MIN, SCHEDULE)
        # SNIPE1 bought and sold: its two trades over the window volume.
        sell_sol = x["x_vol_sell_all"]
        self.assertAlmostEqual(
            x["x_rotator_vol_frac_all"],
            (0.5 + sell_sol) / (x["x_vol_buy_all"] + sell_sol),
            places=6,
        )

    def test_price_state_and_context(self) -> None:
        x = features.features_at(self.pool, 2 * MIN, SCHEDULE)
        self.assertEqual(x["x_state_known"], 1.0)
        self.assertGreater(x["x_price_rel"], 1.0)  # net buying since the migration
        self.assertGreaterEqual(x["x_price_max_rel"], x["x_price_rel"])
        self.assertLessEqual(x["x_drawdown"], 0.0)
        self.assertGreater(x["x_vol_all"], 0.0)
        self.assertIn(
            x["x_fee_bps"],
            {t.rates.lp_bps + t.rates.protocol_bps + t.rates.creator_bps for t in SCHEDULE.tiers},
        )
        self.assertEqual(x["x_cashback"], 0.0)
        self.assertEqual(x["x_mig_hour_utc"], (1_790_000_000 // 3600) % 24)

    def test_slippage_slack(self) -> None:
        b = SwapBuilder(pool="SLACK")
        b.swap(10_000, "buy", SOL, user="A")
        b.swap(20_000, "buy", SOL, user="B")
        fill_reserves(b)
        b.rows[0]["arg_limit"] = b.rows[0]["base_amount"] * 100 // 105  # 5 % slack
        b.rows[1]["arg_limit"] = b.rows[1]["base_amount"] * 100 // 150  # 50 % slack
        pool = features.pool_input(b.meta(), b.table(), week="2026-W22", entry={})
        x = features.features_at(pool, MIN, SCHEDULE)
        self.assertAlmostEqual(x["x_slack_frac_gt10_all"], 0.5)
        self.assertAlmostEqual(x["x_slack_med_all"], (0.05 + 0.5) / 2, places=3)

    def test_wealth(self) -> None:
        b = SwapBuilder(pool="RICH")
        b.swap(10_000, "buy", SOL, user="A")
        b.swap(20_000, "buy", SOL, user="B")
        fill_reserves(b, wallets={"A": 10 * SOL, "B": SOL + SOL // 100})
        pool = features.pool_input(b.meta(), b.table(), week="2026-W22", entry={})
        x = features.features_at(pool, MIN, SCHEDULE)
        self.assertAlmostEqual(x["x_spend_gt50_frac_all"], 0.5)
        self.assertAlmostEqual(x["x_exact_wrap_frac_all"], 0.5)
        self.assertAlmostEqual(x["x_wallet_sol_med_all"], (10 + 1.01) / 2, places=6)

    def test_empty_pool(self) -> None:
        pool = pool_of(SwapBuilder(pool="EMPTY"))
        x = features.features_at(pool, 5 * MIN, SCHEDULE)
        self.assertEqual(x["x_n_buys_all"], 0)
        self.assertTrue(math.isnan(x["x_imb_n_all"]))
        self.assertEqual(x["x_price_rel"], 1.0)

    def test_every_variable_is_documented(self) -> None:
        x = features.features_at(self.pool, 5 * MIN, SCHEDULE)
        self.assertEqual(sorted(x), sorted(features.VARIABLES))
        for name, text in features.VARIABLES.items():
            self.assertTrue(text, name)

    def test_snipers_are_the_first_three_slots(self) -> None:
        b = SwapBuilder(pool="SN")
        b.swap(T(M), "buy", SOL // 10, user="S0")
        b.swap(T(M + 2), "buy", SOL // 10, user="S2")
        b.swap(T(M + 3), "buy", SOL // 10, user="S3")
        pool = pool_of(b)
        self.assertEqual(features.features_at(pool, MIN, SCHEDULE)["x_sniper_n"], 2)


if __name__ == "__main__":
    unittest.main()
