"""Synthetic Gate A pools for the analysis tests: swaps made with the exact AMM, candles,
cohort and manifest documents. Every value is invented; nothing reads the study data.
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from cryptolab.solana.execution.amm import PoolState, buy_exact_quote_in, sell_exact_base_in
from cryptolab.solana.execution.fees import FeeRates, FeeSchedule, FeeTier
from cryptolab.solana.study.candles import SCHEMA as CANDLE_SCHEMA
from cryptolab.solana.study.cohort import WEEKS, week_bounds
from cryptolab.solana.study.swaps import ROW_SCHEMA

M = 500_000_000  # migration slot
N = 18_000  # slots in the 7,800 s window
RATES = FeeRates(20, 5, 95)
REPLAY = FeeSchedule([FeeTier(0, RATES)])
CREATION = PoolState(
    quote_vault=67_410_000_000, base_vault=206_900_000_000_000, virtual_quote=17_584_505_288
)
CREATOR = "CREATOR111"


def T(slot: int) -> int:
    """End of ``slot`` in ms since the migration (paths.slot_time_ms)."""
    return (slot - M + 1) * 7_800_000 // N


def slot_by(ms: int) -> int:
    """Last slot whose end is at or before ``ms``."""
    slot = M + (ms * N) // 7_800_000 - 1
    while T(slot + 1) <= ms:
        slot += 1
    while T(slot) > ms:
        slot -= 1
    return slot


class SwapBuilder:
    """Swaps of one pool, each priced with the exact AMM against the running state."""

    def __init__(
        self,
        pool: str = "POOL",
        creation: PoolState = CREATION,
        coin_creator: str | None = CREATOR,
        rates: FeeRates = RATES,
    ) -> None:
        self.pool = pool
        self.rates = rates
        self.replay = FeeSchedule([FeeTier(0, rates)])
        self.creation = creation
        self.state = creation
        self.coin_creator = coin_creator
        self.rows: list[dict[str, Any]] = []

    def swap(self, ms: int, side: str, amount: int, user: str = "U1") -> None:
        """A buy of ``amount`` lamports or a sell of ``amount`` raw tokens ending by ``ms``."""
        slot = slot_by(ms)
        if self.rows and slot < self.rows[-1]["slot"]:
            raise ValueError("swaps must be added in time order")
        if side == "buy":
            result = buy_exact_quote_in(self.state, amount, self.replay, variant="v1")
            instruction = "buy_exact_quote_in"
        else:
            result = sell_exact_base_in(self.state, amount, self.replay, variant="v1")
            instruction = "sell"
        row = {name: 0 for name in ROW_SCHEMA.names}
        row.update(
            {
                "seq": len(self.rows),
                "slot": slot,
                "tx_index": len(self.rows),
                "position_in_tx": 0,
                "block_time": 1_790_000_000 + ms // 1000,
                "signature": f"{self.pool}-sig{len(self.rows)}",
                "kind": side,
                "instruction": instruction,
                "variant": "v1",
                "ix_name": instruction,
                "user": user,
                "has_args": True,
                "arg_amount": amount,
                "arg_limit": 0,
                "base_amount": result.base,
                "quote_amount": result.quote if side == "buy" else result.quote_swapped,
                "user_quote_amount": result.quote_swapped if side == "buy" else result.quote,
                "lp_fee_bps": self.rates.lp_bps,
                "protocol_fee_bps": self.rates.protocol_bps,
                "coin_creator_fee_bps": self.rates.creator_bps,
                "buyback_fee_bps": 5_000,
                "fees_kept": False,
                "coin_creator": self.coin_creator or "",
                "quote_vault": self.state.quote_vault,
                "base_vault": self.state.base_vault,
                "virtual_quote": self.state.virtual_quote,
                "base_supply": self.state.base_supply,
                "creator_fees": self.state.creator_fees,
                "protocol_fees": self.state.protocol_fees,
                "protocol_fees_known": True,
                "base_supply_from_event": True,
                "creator_fees_from_event": True,
                "event_missing": "",
            }
        )
        self.rows.append(row)
        self.state = result.state_after

    def table(self) -> pa.Table:
        return pa.Table.from_pylist(self.rows, schema=ROW_SCHEMA)

    def meta(self, week: str = "2026-W22") -> dict[str, Any]:
        return {
            "pool": self.pool,
            "week": week,
            "rank": 1,
            "migration": {
                "signature": f"{self.pool}-mig",
                "slot": M,
                "block_time": 1_790_000_000,
                "coin_creator": self.coin_creator,
                "creator_fee_bps": 0,
                "is_mayhem_mode": False,
                "quote_reserve_after_migration": self.creation.quote_vault,
                "base_reserve_after_migration": self.creation.base_vault,
                "virtual_quote_at_creation": self.creation.virtual_quote,
            },
            "window": {
                "start_slot": M,
                "end_block_time": 1_790_007_800,
                "window_end_slot_lower_bound": M + N,
            },
            "window_complete": True,
            "coverage_end_slot": M + N,
            "actions": [],
            "counts": {
                "transactions": len(self.rows),
                "transactions_failed": 0,
                "swap_rows": len(self.rows),
            },
            "qa_ok": True,
        }


def cohort_entry(
    pool: str,
    week: str,
    *,
    rank: int = 1,
    part_a: bool = True,
    cashback: bool = False,
    coin_creator: str | None = CREATOR,
    creation: PoolState = CREATION,
    t0: int | None = None,
) -> dict[str, Any]:
    start, _ = week_bounds(week)
    return {
        "pool": pool,
        "rank": rank,
        "part_a": part_a,
        "slot": M,
        "block_time": t0 if t0 is not None else start + 3_600 * rank,
        "coin_creator": coin_creator,
        "creator_fee_bps": 0,
        "is_cashback_coin": cashback,
        "is_mayhem_mode": False,
        "quote_reserve_after_migration": creation.quote_vault,
        "base_reserve_after_migration": creation.base_vault,
        "virtual_quote_at_creation": creation.virtual_quote,
        "window_end_slot_lower_bound": M + N,
    }


def cohort_document(pools_by_week: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    weeks = {}
    for week in WEEKS:
        pools = pools_by_week.get(week, [])
        weeks[week] = {
            "population": 1_000 + 10 * WEEKS.index(week),
            "classified": 120,
            "standard": len(pools),
            "status": "complete",
            "pools": pools,
        }
    return {"seed": 20261111, "weeks": weeks}


def manifest_document() -> dict[str, Any]:
    return {
        "seed": 20261111,
        "weeks": {
            week: {
                "classified_rows": 120,
                "classes": {"migration_standard": 100, "migration_nonstandard": 15, "noop": 5},
            }
            for week in WEEKS
        },
    }


def floor_price(creation: PoolState = CREATION) -> Fraction:
    """Lamports per raw unit with the whole supply in the pool: k0 / 10**30."""
    return Fraction(creation.effective_quote * creation.base_vault, 10**30)


def initial_price(creation: PoolState = CREATION) -> Fraction:
    return Fraction(creation.effective_quote, creation.base_vault)


def candle(
    ts: int, close: float, *, high: float | None = None, low: float | None = None, kind: str = "1m"
) -> dict[str, Any]:
    """A candle with prices given in lamports per raw unit (stored as SOL per token)."""
    hi = close if high is None else high
    lo = close if low is None else low
    return {
        "kind": kind,
        "ts": ts,
        "open": close / 1000,
        "high": hi / 1000,
        "low": lo / 1000,
        "close": close / 1000,
        "volume": 1.0,
    }


def candle_table(rows: list[dict[str, Any]]) -> pa.Table:
    return pa.Table.from_pylist(
        sorted(rows, key=lambda r: (r["kind"], r["ts"])), schema=CANDLE_SCHEMA
    )


def candle_meta(
    pool: str, week: str, t0: int, *, observed_until: int | None = None, state: str = "complete"
) -> dict[str, Any]:
    fin = observed_until if observed_until is not None else t0 + 14 * 86_400
    return {
        "pool": pool,
        "week": week,
        "t0": t0,
        "fin": fin,
        "observed_until": fin,
        "second_end": t0 + 14_400,
        "minute_state": state,
        "minute_truncated": state == "truncated",
        "minute_complete": state == "complete",
        "second_complete": True,
        "minute_series_from": t0,
        "status": "complete",
    }


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")


def write_table(path: Path, table: pa.Table) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
