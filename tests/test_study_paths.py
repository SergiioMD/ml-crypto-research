"""State paths built from exact swaps: end-of-slot convention, no future information."""

from __future__ import annotations

import unittest
from dataclasses import replace

from cryptolab.solana.execution.amm import (
    PoolState,
    buy_exact_base_out,
    buy_exact_quote_in,
    sell_exact_base_in,
)
from cryptolab.solana.execution.fees import FeeRates, FeeSchedule, FeeTier
from cryptolab.solana.study.paths import build_state_path, simulate_row, slot_time_ms

M = 500_000_000  # migration slot
N = 18_104  # slots elapsed in the 7,800 real seconds of the window (a May-2026 pool)
RATES = FeeRates(20, 5, 95)
SCHEDULE = FeeSchedule([FeeTier(0, RATES)])
CREATION = PoolState(
    quote_vault=67_410_000_000,
    base_vault=206_900_000_000_000,
    virtual_quote=17_584_505_288,
    base_supply=1_000_000_000_000_000,
)
CALLS = {
    "buy": buy_exact_base_out,
    "buy_exact_quote_in": buy_exact_quote_in,
    "sell": sell_exact_base_in,
}


def T(slot: int, n: int = N) -> int:
    """End of ``slot`` in wall-clock milliseconds since the migration slot started."""
    return (slot - M + 1) * 7_800_000 // n


class Builder:
    """Synthetic swaps produced with the exact AMM, so every pre-state is consistent."""

    def __init__(self) -> None:
        self.state = CREATION
        self.rows: list[dict] = []
        self.actions: list[dict] = []
        self.history: list[tuple[int, PoolState]] = []  # (slot, state after the item)

    def swap(
        self,
        slot: int,
        instruction: str,
        amount: int,
        *,
        modelled: bool = True,
        variant: str = "v1",
    ) -> dict:
        result = CALLS[instruction](
            self.state, amount, SCHEDULE, variant=variant, buyback_bps=5_000
        )
        kept = variant == "v2"
        row = {
            "seq": len(self.rows),
            "slot": slot,
            "tx_index": len(self.rows),
            "block_time": 1_790_000_000 + (slot - M) * 2 // 5,
            "signature": f"sig{len(self.rows)}",
            "kind": "sell" if instruction == "sell" else "buy",
            "instruction": instruction if modelled else "multi_hop_swap",
            "variant": variant if modelled else None,
            "has_args": modelled,
            "arg_amount": amount if modelled else 0,
            "arg_limit": 0,
            "quote_vault": self.state.quote_vault,
            "base_vault": self.state.base_vault,
            "virtual_quote": self.state.virtual_quote,
            "base_supply": self.state.base_supply,
            "creator_fees": self.state.creator_fees,
            "protocol_fees": self.state.protocol_fees,
            "protocol_fees_known": True,
            "lp_fee_bps": RATES.lp_bps,
            "protocol_fee_bps": RATES.protocol_bps,
            "coin_creator_fee_bps": RATES.creator_bps,
            "buyback_fee_bps": 5_000,
            "fees_kept": kept,
        }
        self.rows.append(row)
        self.state = result.state_after
        self.history.append((slot, self.state))
        return row

    def action(self, slot: int, name: str, new_state: PoolState) -> None:
        self.actions.append(
            {
                "slot": slot,
                "after_seq": len(self.rows) - 1,
                "name": name,
                "signature": f"act{len(self.actions)}",
                "tx_index": 999,
            }
        )
        self.state = new_state
        self.history.append((slot, self.state))

    def meta(
        self, *, complete: bool = True, coverage_end_slot: int | None = None, n: int | None = N
    ) -> dict:
        last = max([M] + [r["slot"] for r in self.rows] + [a["slot"] for a in self.actions])
        return {
            "pool": "POOL",
            "migration": {
                "slot": M,
                "block_time": 1_790_000_000,
                "signature": "mig",
                "quote_reserve_after_migration": CREATION.quote_vault,
                "base_reserve_after_migration": CREATION.base_vault,
                "virtual_quote_at_creation": CREATION.virtual_quote,
                "coin_creator": "CREATOR",
                "creator_fee_bps": 0,
                "is_mayhem_mode": False,
            },
            "window": {
                "start_slot": M,
                "window_end_slot_lower_bound": None if n is None else M + n,
            },
            "window_complete": complete,
            "coverage_end_slot": coverage_end_slot if coverage_end_slot is not None else last + 20,
            "actions": self.actions,
        }

    def truth(self, time_ms: int) -> PoolState:
        """State after every item of the slots that had ended by ``time_ms``."""
        state = CREATION
        for slot, after in self.history:
            if T(slot) <= time_ms:
                state = after
        return state


def core(state: PoolState) -> tuple:
    return (
        state.quote_vault,
        state.base_vault,
        state.virtual_quote,
        state.base_supply,
        state.creator_fees,
        state.protocol_fees,
    )


class EndOfSlotTests(unittest.TestCase):
    def setUp(self) -> None:
        b = Builder()
        b.swap(M + 2, "buy_exact_quote_in", 2_000_000_000)
        b.swap(M + 2, "buy", 3_000_000_000_000, variant="v2")
        b.swap(M + 5, "sell", 1_000_000_000_000)
        b.swap(M + 9, "buy_exact_quote_in", 500_000_000, variant="v2")
        self.b = b
        self.path = build_state_path(b.meta(), b.rows)

    def test_points_are_dated_at_the_end_of_each_active_slot(self) -> None:
        times = [p.time_ms for p in self.path._points]
        self.assertEqual(times, [T(M), T(M + 2), T(M + 5), T(M + 9)])
        rows = self.b.rows
        self.assertEqual(core(self.path.state_at(T(M + 2) - 1)), core(CREATION))
        self.assertEqual(
            core(self.path.state_at(T(M + 2))),
            (
                rows[2]["quote_vault"],
                rows[2]["base_vault"],
                rows[2]["virtual_quote"],
                rows[2]["base_supply"],
                rows[2]["creator_fees"],
                rows[2]["protocol_fees"],
            ),
        )

    def test_no_state_reflects_a_slot_that_had_not_ended(self) -> None:
        end = T(self.b.meta()["coverage_end_slot"])
        for time_ms in range(T(M), end, 50):
            with self.subTest(time_ms=time_ms):
                self.assertEqual(core(self.path.state_at(time_ms)), core(self.b.truth(time_ms)))
        self.assertIsNone(self.path.state_at(T(M) - 1))
        self.assertIsNone(self.path.state_at(end))

    def test_last_slot_uses_the_exact_amm_state_after_its_last_swap(self) -> None:
        self.assertEqual(core(self.path.state_at(T(M + 9))), core(self.b.state))

    def test_pool_flags_come_from_the_migration_metadata(self) -> None:
        state = self.path.state_at(T(M + 9))
        self.assertTrue(state.has_coin_creator)
        self.assertFalse(state.is_mayhem_mode)


class CoverageTests(unittest.TestCase):
    def test_complete_window_covers_until_the_end_slot(self) -> None:
        b = Builder()
        b.swap(M + 3, "buy_exact_quote_in", 1_000_000_000)
        path = build_state_path(b.meta(coverage_end_slot=M + 100), b.rows)
        self.assertEqual(path._coverage, ((T(M), T(M + 100)),))

    def test_incomplete_download_stops_where_the_data_stops(self) -> None:
        b = Builder()
        b.swap(M + 3, "buy_exact_quote_in", 1_000_000_000)
        b.swap(M + 7, "buy_exact_quote_in", 1_000_000_000)
        meta = b.meta(complete=False, coverage_end_slot=M + 7)
        path = build_state_path(meta, b.rows)
        self.assertEqual(path._coverage, ((T(M), T(M + 7)),))
        # The last slot may be partial: no state is given at or after its end.
        self.assertIsNone(path.state_at(T(M + 7)))
        self.assertEqual(core(path.state_at(T(M + 7) - 1)), core(b.truth(T(M + 6))))

    def test_creation_only(self) -> None:
        b = Builder()
        path = build_state_path(b.meta(coverage_end_slot=M + 50), [])
        self.assertEqual(core(path.state_at(T(M))), core(CREATION))
        self.assertEqual(path._coverage, ((T(M), T(M + 50)),))


class UnmodelledActionTests(unittest.TestCase):
    def test_unmodelled_action_does_not_break_the_points(self) -> None:
        b = Builder()
        b.swap(M + 2, "buy_exact_quote_in", 2_000_000_000, variant="v2")
        # A creator-fee sweep in its own slot: the vault and the fee bucket drop.
        swept = replace(
            b.state, quote_vault=b.state.quote_vault - b.state.creator_fees, creator_fees=0
        )
        b.action(M + 4, "sweep_creator_fee", swept)
        b.swap(M + 6, "sell", 1_000_000_000_000)
        # A swap emitted inside multi_hop_swap (no arguments) followed by a modelled one.
        b.swap(M + 8, "buy_exact_quote_in", 700_000_000, modelled=False)
        b.swap(M + 8, "buy_exact_quote_in", 300_000_000)
        b.swap(M + 11, "sell", 2_000_000_000_000)
        path = build_state_path(b.meta(), b.rows)
        end = T(b.meta()["coverage_end_slot"])
        for time_ms in range(T(M), end, 50):
            with self.subTest(time_ms=time_ms):
                self.assertEqual(core(path.state_at(time_ms)), core(b.truth(time_ms)))

    def test_unknown_state_becomes_a_coverage_gap(self) -> None:
        b = Builder()
        b.swap(M + 2, "buy_exact_quote_in", 2_000_000_000)
        b.swap(M + 3, "buy_exact_quote_in", 1_000_000_000, modelled=False)  # last of slot
        b.action(
            M + 5,
            "deposit",
            replace(
                b.state,
                quote_vault=b.state.quote_vault + 10**9,
                base_vault=b.state.base_vault + 10**12,
            ),
        )
        b.swap(M + 7, "sell", 1_000_000_000_000)
        path = build_state_path(b.meta(), b.rows)
        self.assertIsNone(path.state_at(T(M + 3)))
        self.assertIsNone(path.state_at(T(M + 5) - 1))
        self.assertEqual(core(path.state_at(T(M + 5))), core(b.truth(T(M + 5))))
        self.assertEqual(core(path.state_at(T(M + 3) - 1)), core(b.truth(T(M + 2))))


class WallClockTests(unittest.TestCase):
    """The time base is wall-clock: the window's slots span its 7,800 real seconds."""

    def test_mid_window_slot_maps_to_half_of_the_window(self) -> None:
        time_ms = slot_time_ms(M + 9_052, M, 18_104)
        self.assertLessEqual(abs(time_ms - 3_900_000), 7_800_000 // 18_104 + 1)
        self.assertNotEqual(time_ms, 3_621_200)  # the old fixed 400 ms clock

    def test_strictly_increasing_over_consecutive_slots(self) -> None:
        for n in (18_104, 19_500):
            times = [slot_time_ms(M + k, M, n) for k in range(n + 2)]
            self.assertTrue(all(b > a for a, b in zip(times, times[1:])), n)

    def test_last_slot_of_a_completed_window_sits_at_about_7_800_000_ms(self) -> None:
        for n in (18_104, 19_500):
            b = Builder()
            b.swap(M + 3, "buy_exact_quote_in", 1_000_000_000)
            b.swap(M + n - 1, "buy_exact_quote_in", 1_000_000_000)
            path = build_state_path(b.meta(coverage_end_slot=M + n, n=n), b.rows)
            last = path._points[-1].time_ms
            self.assertLessEqual(abs(last - 7_800_000), 7_800_000 // n + 1, n)
            self.assertLessEqual(abs(path._coverage[-1][1] - 7_800_000), 7_800_000 // n + 1, n)

    def test_missing_or_non_positive_slot_count_raises(self) -> None:
        b = Builder()
        b.swap(M + 3, "buy_exact_quote_in", 1_000_000_000)
        for n in (None, 0, -5):
            with self.subTest(n=n), self.assertRaises(ValueError):
                build_state_path(b.meta(n=n), b.rows)
        meta = b.meta()
        del meta["window"]
        with self.assertRaises(ValueError):
            build_state_path(meta, b.rows)
        with self.assertRaises(ValueError):
            slot_time_ms(M, M, 0)


class SimulateRowTests(unittest.TestCase):
    def test_uses_the_applied_rates_of_the_event(self) -> None:
        b = Builder()
        row = b.swap(M + 1, "buy", 1_000_000_000_000, variant="v2")
        result = simulate_row(row, is_mayhem_mode=False)
        self.assertEqual(core(result.state_after), core(b.state))


if __name__ == "__main__":
    unittest.main()
