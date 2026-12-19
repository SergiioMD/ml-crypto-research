"""Exact pool-state paths from the downloaded swaps: ``build_state_path(meta, swaps)``.

Time base (wall clock): with ``n = window_end_slot_lower_bound - migration_slot``, the
number of slots that elapsed in the 7,800 real seconds of the window,
``time_ms = ((slot - migration_slot + 1) * 7_800_000) // n``, i.e. the **end** of the
slot, because a slot's resulting state is only known once the slot has ended. Each pool's
slots are thus spread evenly over its real window, whatever the era's slot duration, so
ages, horizons and latencies in real minutes and milliseconds apply directly. One point
per slot with pool activity (plus the migration slot):

* the state at the end of slot ``s`` is the pre-state (from the event) of the first swap of
  the next active slot, when that slot starts with a swap: exact even if unmodelled actions
  happened inside ``s``;
* otherwise (no later activity, or the next active slot starts with a non-swap action) it is
  the state after the last item of ``s``: the AMM post-state of its last swap
  (:mod:`cryptolab.solana.execution.amm`, with the fee rates the event reports), or the creation
  balances for the migration transaction. If that item is not modelled (a swap emitted
  inside ``multi_hop_swap`` or a non-swap action) the state is unknown and the coverage has
  a gap until the next known point.

Coverage ends at ``time_ms(coverage_end_slot)``: the downloaded
window's last slot, or the last slot with data if the download is incomplete (that slot
may be partial, so its own end-of-slot point is excluded).

With this convention ``state_at(t)`` never reflects a swap of a slot that had not ended at
``t``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from cryptolab.solana.chain.pumpswap import ZERO_KEY
from cryptolab.solana.execution.amm import (
    TOTAL_TOKEN_SUPPLY,
    PoolState,
    SwapError,
    SwapResult,
    buy_exact_base_out,
    buy_exact_quote_in,
    sell_exact_base_in,
)
from cryptolab.solana.execution.fees import FeeRates, FeeSchedule, FeeTier
from cryptolab.solana.execution.orders import PathPoint, StatePath

WINDOW_MS = 7_800_000  # the 130-minute window of part A, in real milliseconds
MODELLED = {
    "buy": buy_exact_base_out,
    "buy_exact_quote_in": buy_exact_quote_in,
    "sell": sell_exact_base_in,
}
# Non-swap actions that do not change reserves or fee buckets.
STATE_NEUTRAL_ACTIONS = frozenset({"extend_account", "reference_only"})


def slot_time_ms(slot: int, migration_slot: int, window_slots: int) -> int:
    """End of ``slot`` in wall-clock ms; ``window_slots`` slots span the 7,800 s window.

    Integer arithmetic; strictly increasing in ``slot`` while ``window_slots`` is below
    7,800,000 (a slot would have to last under a millisecond to break it).
    """
    if window_slots <= 0:
        raise ValueError("the window must span a positive number of slots")
    return (slot - migration_slot + 1) * WINDOW_MS // window_slots


def window_slots(meta: Mapping[str, Any]) -> int:
    """Slots elapsed in the window: ``window_end_slot_lower_bound - migration_slot``."""
    bound = (meta.get("window") or {}).get("window_end_slot_lower_bound")
    if bound is None:
        raise ValueError("meta has no window_end_slot_lower_bound")
    n = int(bound) - int(meta["migration"]["slot"])
    if n <= 0:
        raise ValueError("the window must span a positive number of slots")
    return n


def is_modelled(row: Mapping[str, Any]) -> bool:
    """True when the AMM module can replay this swap from its own arguments."""
    return (
        bool(row["has_args"]) and row["instruction"] in MODELLED and row["variant"] in ("v1", "v2")
    )


def row_pre_state(
    row: Mapping[str, Any],
    *,
    has_coin_creator: bool = True,
    creator_fee_bps: int = 0,
    is_mayhem_mode: bool = False,
) -> PoolState:
    """Pool state the program priced this swap against (from its event)."""
    return PoolState(
        quote_vault=int(row["quote_vault"]),
        base_vault=int(row["base_vault"]),
        virtual_quote=int(row["virtual_quote"]),
        base_supply=int(row["base_supply"]),
        protocol_fees=int(row["protocol_fees"]) if row["protocol_fees_known"] else 0,
        creator_fees=int(row["creator_fees"]),
        has_coin_creator=has_coin_creator,
        creator_fee_bps=creator_fee_bps,
        is_mayhem_mode=is_mayhem_mode,
    )


def simulate_row(row: Mapping[str, Any], *, is_mayhem_mode: bool) -> SwapResult:
    """Replay a modelled swap with the AMM at the rates the event reports.

    Uses a one-tier schedule with the applied basis points, so the replay checks the state
    arithmetic and does not depend on the fee schedule in force at the time. Raises
    :class:`ValueError` for unmodelled rows and :class:`SwapError` if the AMM rejects it.
    """
    if not is_modelled(row):
        raise ValueError("swap is not modelled")
    rates = FeeRates(
        int(row["lp_fee_bps"]), int(row["protocol_fee_bps"]), int(row["coin_creator_fee_bps"])
    )
    state = row_pre_state(row, is_mayhem_mode=is_mayhem_mode)
    return MODELLED[row["instruction"]](
        state,
        int(row["arg_amount"]),
        FeeSchedule([FeeTier(0, rates)]),
        variant=row["variant"],
        buyback_bps=int(row["buyback_fee_bps"]),
    )


def records(swaps: Any) -> list[dict[str, Any]]:
    """Rows as dicts from a list, a pyarrow Table or a pandas DataFrame, ordered by ``seq``."""
    if hasattr(swaps, "to_pylist"):
        rows = swaps.to_pylist()
    elif hasattr(swaps, "to_dict"):
        rows = swaps.to_dict("records")
    else:
        rows = [dict(row) for row in swaps]
    return sorted(rows, key=lambda row: int(row["seq"]))


def creation_state(migration: Mapping[str, Any], flags: Mapping[str, Any]) -> PoolState:
    """Balances at the end of the migration transaction (supply assumed untouched)."""
    virtual = migration.get("virtual_quote_at_creation")
    return PoolState(
        quote_vault=int(migration["quote_reserve_after_migration"]),
        base_vault=int(migration["base_reserve_after_migration"]),
        virtual_quote=int(virtual or 0),
        base_supply=TOTAL_TOKEN_SUPPLY,
        **flags,
    )


def _flags(migration: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "has_coin_creator": migration.get("coin_creator") not in (None, ZERO_KEY),
        "creator_fee_bps": int(migration.get("creator_fee_bps") or 0),
        "is_mayhem_mode": bool(migration.get("is_mayhem_mode")),
    }


def timeline(
    rows: Sequence[Mapping[str, Any]], actions: Iterable[Mapping[str, Any]]
) -> list[tuple[int, str, Any]]:
    """Creation, swaps and non-neutral actions in execution order as (slot, type, item)."""
    by_position: dict[int, list[Mapping[str, Any]]] = {}
    for action in actions:
        if action["name"] not in STATE_NEUTRAL_ACTIONS and not action.get("part_of_creation"):
            by_position.setdefault(int(action["after_seq"]), []).append(action)
    items: list[tuple[int, str, Any]] = [(-1, "creation", None)]
    items += [(int(action["slot"]), "action", action) for action in by_position.get(-1, [])]
    for row in rows:
        items.append((int(row["slot"]), "swap", row))
        items += [
            (int(action["slot"]), "action", action)
            for action in by_position.get(int(row["seq"]), [])
        ]
    return items


def build_state_path(meta: Mapping[str, Any], swaps: Any) -> StatePath:
    """Exact :class:`StatePath` of one pool from its ``meta.json`` and swap rows."""
    migration = meta["migration"]
    first_slot = int(migration["slot"])
    flags = _flags(migration)
    rows = records(swaps)
    items = [
        (first_slot if slot < 0 else slot, kind, item)
        for slot, kind, item in timeline(rows, meta.get("actions") or [])
    ]
    n = window_slots(meta)
    coverage_end = slot_time_ms(int(meta["coverage_end_slot"]), first_slot, n)

    slots: list[int] = []
    by_slot: dict[int, list[tuple[str, Any]]] = {}
    for slot, kind, item in items:
        if slot not in by_slot:
            slots.append(slot)
            by_slot[slot] = []
        by_slot[slot].append((kind, item))

    def after(kind: str, item: Any) -> PoolState | None:
        if kind == "creation":
            return creation_state(migration, flags)
        if kind == "swap" and is_modelled(item):
            try:
                result = simulate_row(item, is_mayhem_mode=flags["is_mayhem_mode"])
            except SwapError:
                return None
            state = result.state_after
            return PoolState(
                quote_vault=state.quote_vault,
                base_vault=state.base_vault,
                virtual_quote=state.virtual_quote,
                base_supply=state.base_supply,
                protocol_fees=state.protocol_fees if item["protocol_fees_known"] else 0,
                creator_fees=state.creator_fees,
                **flags,
            )
        return None

    points: list[PathPoint] = []
    coverage: list[tuple[int, int]] = []
    open_start: int | None = None
    for position, slot in enumerate(slots):
        time_ms = slot_time_ms(slot, first_slot, n)
        if time_ms >= coverage_end:
            break
        following = by_slot[slots[position + 1]] if position + 1 < len(slots) else None
        if following is not None and following[0][0] == "swap":
            state: PoolState | None = row_pre_state(following[0][1], **flags)
        else:
            state = after(*by_slot[slot][-1])
        if state is None:
            if open_start is not None:
                coverage.append((open_start, time_ms))
                open_start = None
            continue
        if open_start is None:
            open_start = time_ms
        points.append(PathPoint(time_ms, state))
    if open_start is not None and open_start < coverage_end:
        coverage.append((open_start, coverage_end))
    return StatePath(points, coverage)
