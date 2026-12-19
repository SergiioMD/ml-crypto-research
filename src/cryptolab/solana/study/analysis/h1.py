"""H1, survivors (part A): rule features at the decision age, simulated cells, cell metrics.

A pool's :class:`StatePath` is built once (:func:`prepare_pool`) and reused by every cell.
Rule features read only swap rows whose end of slot (the path's ``time_ms``) is ``<= t``
and path states at or before ``t``; the trade itself goes through
:mod:`cryptolab.solana.execution.orders` with the deterministic draws of :func:`stats.draw`.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from cryptolab.solana.chain.pumpswap import ZERO_KEY
from cryptolab.solana.execution.amm import SwapError
from cryptolab.solana.execution.costs import NetworkCosts
from cryptolab.solana.execution.fees import FeeSchedule
from cryptolab.solana.execution.orders import (
    ExecutionParams,
    SellSequence,
    StatePath,
    execute_buy,
    round_trip,
    sell_with_retries,
)
from cryptolab.solana.execution.sizing import is_sandwich_safe
from cryptolab.solana.study.analysis import stats
from cryptolab.solana.study.analysis.sale import FeasiblePath, is_capped
from cryptolab.solana.study.paths import WINDOW_MS, build_state_path, window_slots

MINUTE_MS = 60_000
SANDWICH_SAFETY = Fraction(1, 2)
# Columns of a swaps parquet that the analysis needs (build_state_path + rule features).
SWAP_COLUMNS = (
    "seq",
    "slot",
    "kind",
    "user",
    "instruction",
    "variant",
    "has_args",
    "arg_amount",
    "quote_amount",
    "user_quote_amount",
    "quote_vault",
    "base_vault",
    "virtual_quote",
    "base_supply",
    "creator_fees",
    "protocol_fees",
    "protocol_fees_known",
    "lp_fee_bps",
    "protocol_fee_bps",
    "coin_creator_fee_bps",
    "buyback_fee_bps",
)
SCENARIOS: dict[str, tuple[ExecutionParams, NetworkCosts, str]] = {
    "base": (ExecutionParams(), NetworkCosts(), "price_taking"),
    "stress": (ExecutionParams().stressed(), NetworkCosts().scaled(Fraction(3, 2)), "price_taking"),
    "flow_preserving": (ExecutionParams(), NetworkCosts(), "flow_preserving"),
}
COUNTED = ("closed", "unsold")
OP_COLUMNS = (
    "pool",
    "week",
    "cashback",
    "age_min",
    "horizon_min",
    "rule",
    "scenario",
    "status",
    "buy_status",
    "sell_status",
    "net_return",
    "lamports_out",
    "net_lamports",
    "decision_ms",
    "landing_ms",
    "base_received",
    "sale_capped",
    "buyers",
)


@dataclass(frozen=True)
class PartAPool:
    """One part-A pool ready for every cell: its path and the row arrays the rules need."""

    pool: str
    week: str
    cashback: bool
    coin_creator: str | None
    path: StatePath
    time_ms: np.ndarray  # end of slot of each swap row, ms since the migration
    is_buy: np.ndarray
    is_sell: np.ndarray
    user: np.ndarray
    paid: np.ndarray  # lamports paid by each buy, fees included (0 for sells)


def prepare_pool(meta: Mapping[str, Any], table: Any, *, week: str, cashback: bool) -> PartAPool:
    """Build the pool's exact path once and the arrays for the rule features.

    ``table`` is a pyarrow Table of swap rows (at least :data:`SWAP_COLUMNS`). The lamports
    paid by a buy are ``max(quote_amount, user_quote_amount)``: the two event fields hold the
    total paid and the amount swapped, in an order that depends on the instruction, and the
    total is always the larger.
    """
    frame = table.to_pandas() if hasattr(table, "to_pandas") else pd.DataFrame(table)
    if len(frame):
        frame = frame.sort_values("seq", kind="stable").reset_index(drop=True)
    path = build_state_path(meta, table)
    migration_slot = int(meta["migration"]["slot"])
    n = window_slots(meta)
    slots = frame["slot"].to_numpy(dtype=np.int64) if len(frame) else np.zeros(0, np.int64)
    time_ms = (slots - migration_slot + 1) * WINDOW_MS // n
    kind = frame["kind"].to_numpy(dtype=object) if len(frame) else np.zeros(0, object)
    is_buy = kind == "buy"
    if len(frame):
        paid = np.maximum(
            frame["quote_amount"].to_numpy(dtype=np.int64),
            frame["user_quote_amount"].to_numpy(dtype=np.int64),
        )
        user = frame["user"].to_numpy(dtype=object)
    else:
        paid, user = np.zeros(0, np.int64), np.zeros(0, object)
    paid = np.where(is_buy, paid, 0)
    return PartAPool(
        pool=str(meta["pool"]),
        week=week,
        cashback=bool(cashback),
        coin_creator=meta["migration"].get("coin_creator"),
        path=path,
        time_ms=time_ms,
        is_buy=is_buy,
        is_sell=kind == "sell",
        user=user,
        paid=paid,
    )


@dataclass(frozen=True)
class AgeFeatures:
    """What the rules know at the decision age (rows with end of slot ``<= t`` only)."""

    known: bool
    operable: bool
    r1: bool
    r2: bool
    r4: bool
    r5: bool
    buyers: int


def _first_effective(path: StatePath) -> int | None:
    points = path._points  # the first point of the path is the migration state
    return points[0].state.effective_quote if points else None


@lru_cache(maxsize=1)
def snapshot_schedule() -> FeeSchedule:
    """The versioned fee snapshot, loaded once."""
    return FeeSchedule.load_snapshot()


def features(pool: PartAPool, age: int, schedule: FeeSchedule | None = None) -> AgeFeatures:
    """Operability and R1, R2, R4, R5 and the distinct-buyer count (R3) at ``age`` minutes."""
    schedule = schedule or snapshot_schedule()
    t = age * MINUTE_MS
    state = pool.path.state_at(t)
    known = state is not None
    operable = False
    r1 = r2 = False
    if known:
        try:
            operable = is_sandwich_safe(state, stats.H1_SIZE, schedule, SANDWICH_SAFETY)
        except SwapError:
            operable = False
        first = _first_effective(pool.path)
        r1 = first is not None and state.effective_quote >= first
        lookback = 30_000 if age == 2 else 60_000
        prior = pool.path.state_at(t - lookback)
        r2 = prior is not None and state.effective_quote > prior.effective_quote
    mask = pool.time_ms <= t
    buys = mask & pool.is_buy
    buyers = int(len(set(pool.user[buys].tolist())))
    if buys.any():
        totals = pd.Series(pool.paid[buys]).groupby(pool.user[buys]).sum()
        total = int(totals.sum())
        top3 = int(totals.nlargest(3).sum())
        r4 = total > 0 and 2 * top3 <= total
    else:
        r4 = False
    creator = pool.coin_creator
    if creator in (None, "", ZERO_KEY):
        r5 = True
    else:
        r5 = not bool(np.any(mask & pool.is_sell & (pool.user == creator)))
    return AgeFeatures(
        known=known,
        operable=bool(operable),
        r1=bool(r1),
        r2=bool(r2),
        r4=bool(r4),
        r5=bool(r5),
        buyers=buyers,
    )


def rule_holds(
    f: AgeFeatures, rule: str, thresholds: Mapping[int, float | None] | None, age: int | None = None
) -> bool:
    """Whether ``rule`` holds. With ``thresholds=None`` R3 is treated as true (gated later).

    ``thresholds`` maps the age to the R3 threshold; a missing or None threshold fails R3.
    The age is the only key when ``age`` is not given.
    """
    if rule == "R0":
        return True
    if rule == "R1":
        return f.r1
    if rule == "R2":
        return f.r2
    if rule == "R4":
        return f.r4
    if rule == "R5":
        return f.r5
    if rule in ("R3", "R6"):
        if thresholds is None:
            r3 = True
        else:
            key = age if age is not None else (next(iter(thresholds)) if thresholds else None)
            threshold = thresholds.get(key) if key is not None else None
            r3 = threshold is not None and f.buyers >= threshold
        if rule == "R3":
            return r3
        return f.r1 and f.r2 and r3 and f.r4 and f.r5
    raise ValueError(f"unknown rule {rule!r}")


def simulate_trade(
    pool: PartAPool, age: int, horizon: int, rule: str, scenario: str, schedule: FeeSchedule
) -> dict[str, Any]:
    """Buy at ``age`` minutes, sell ``horizon`` minutes after landing; one round trip."""
    params, costs, counterfactual = SCENARIOS[scenario]

    def d(kind: str, k: int) -> Fraction:
        return stats.draw(pool.pool, age, horizon, rule, kind, k)

    t = age * MINUTE_MS
    buy = execute_buy(
        pool.path,
        t,
        stats.H1_SIZE,
        schedule,
        params,
        costs,
        drop_draw=d("buy_drop", 0),
        sandwich_draw=d("buy_sandwich", 0),
    )
    sale_capped = False
    if buy.status == "filled":
        # The pessimistic sale is priced against a feasible state (deviations 9 and 10);
        # flow_preserving already shifts the state and is always feasible.
        sale_path = (
            pool.path
            if counterfactual == "flow_preserving"
            else FeasiblePath(pool.path, buy.base_received)
        )
        sell = sell_with_retries(
            sale_path,
            buy.landing_ms + horizon * MINUTE_MS,
            buy.base_received,
            schedule,
            params,
            costs,
            drop_draws=[d("sell_drop", k) for k in range(1 + params.sell_retries)],
            counterfactual=counterfactual,
        )
        sell_status = sell.status
        filled = [a for a in sell.attempts if a.status == "filled"]
        if filled:
            observed = pool.path.state_at(filled[0].landing_ms)
            sale_capped = observed is not None and is_capped(observed, buy.base_received)
    else:
        sell = SellSequence((), "unsold", 0, 0)  # not read: the buy did not fill
        sell_status = None
    trip = round_trip(buy, sell, costs)
    return {
        "pool": pool.pool,
        "week": pool.week,
        "cashback": pool.cashback,
        "age_min": age,
        "horizon_min": horizon,
        "rule": rule,
        "scenario": scenario,
        "status": trip.status,
        "buy_status": buy.status,
        "sell_status": sell_status,
        "net_return": float(trip.net_return) if trip.net_return is not None else math.nan,
        "lamports_out": trip.lamports_out,
        "net_lamports": trip.net_lamports,
        "decision_ms": t,
        "landing_ms": buy.landing_ms,
        "base_received": buy.base_received,
        "sale_capped": sale_capped,
    }


def pool_operations(
    pool: PartAPool,
    schedule: FeeSchedule,
    *,
    combos: Iterable[tuple[int, int, str]] = stats.COMBINATIONS,
    thresholds: Mapping[int, float | None] | None = None,
    scenarios: Sequence[str] = tuple(SCENARIOS),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Simulated operations (one per candidate cell and scenario) and per-age features.

    With ``thresholds=None`` (discovery) R3 and R6 are simulated whenever their other
    conditions hold and carry ``buyers``; :func:`gate_r3` applies the threshold afterwards.
    """
    combos = list(combos)
    ops: list[dict[str, Any]] = []
    feats: list[dict[str, Any]] = []
    for age in sorted({combo[0] for combo in combos}):
        f = features(pool, age, schedule)
        feats.append(
            {
                "pool": pool.pool,
                "week": pool.week,
                "cashback": pool.cashback,
                "age_min": age,
                "known": f.known,
                "operable": f.operable,
                "r1": f.r1,
                "r2": f.r2,
                "r4": f.r4,
                "r5": f.r5,
                "buyers": f.buyers,
            }
        )
        if not f.operable:
            continue
        age_thresholds = None if thresholds is None else {age: thresholds.get(age)}
        for combo_age, horizon, rule in combos:
            if combo_age != age or not rule_holds(f, rule, age_thresholds, age):
                continue
            for scenario in scenarios:
                op = simulate_trade(pool, age, horizon, rule, scenario, schedule)
                op["buyers"] = f.buyers
                ops.append(op)
    return ops, feats


def operations_frame(ops: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(list(ops), columns=list(OP_COLUMNS))
    frame["net_lamports"] = frame["net_lamports"].astype("Int64")
    return frame


def r3_thresholds(feats: pd.DataFrame) -> dict[int, float | None]:
    """Median distinct-buyer count by age over the pools with a known state at ``t``."""
    out: dict[int, float | None] = {}
    for age in stats.AGES:
        if len(feats):
            values = feats[(feats["age_min"] == age) & feats["known"].astype(bool)]["buyers"]
        else:
            values = []
        out[age] = float(statistics.median(list(values))) if len(values) else None
    return out


def gate_r3(frame: pd.DataFrame, thresholds: Mapping[int, float | None]) -> pd.DataFrame:
    """Drop R3 and R6 operations whose buyer count is below the age's threshold."""
    if not len(frame):
        return frame
    limit = frame["age_min"].map(lambda age: thresholds.get(int(age)))
    gated = frame["rule"].isin(["R3", "R6"])
    passes = limit.notna() & (frame["buyers"] >= limit.fillna(math.inf))
    return frame[~gated | passes].reset_index(drop=True)


def cell_metrics(
    frame: pd.DataFrame, weeks: Sequence[str], label: str, weights: Mapping[str, float]
) -> dict[str, Any]:
    """Every pre-registered figure of one cell from its operations (all scenarios).

    Executed = ``closed`` + ``unsold`` (both count in the mean; an ``unsold`` is an
    impossible sale). ``not_entered`` and ``unknown`` are counted and left out. Execution
    rate = executed / (executed + not_entered).
    """
    frame = frame.reindex(columns=list(OP_COLUMNS)) if not len(frame.columns) else frame
    base = frame[frame["scenario"] == "base"]
    counted = base[base["status"].isin(COUNTED)]
    values = counted["net_return"].astype(float).tolist()
    executed = len(values)
    not_entered = base[base["status"] == "not_entered"]
    out: dict[str, Any] = {
        "candidates": int(len(base)),
        "executed": executed,
        "not_entered": int(len(not_entered)),
        "not_entered_by_status": {
            str(k): int(v) for k, v in not_entered["buy_status"].value_counts().sort_index().items()
        },
        "unknown": int((base["status"] == "unknown").sum()),
        "unsold": int((base["status"] == "unsold").sum()),
        "sale_capped": int(base["sale_capped"].fillna(False).astype(bool).sum())
        if "sale_capped" in base.columns
        else 0,
        "execution_rate": (
            executed / (executed + len(not_entered)) if executed + len(not_entered) else None
        ),
    }
    out.update({key: value for key, value in stats.describe(values).items() if key != "n"})
    by_week = {
        week: counted[counted["week"] == week]["net_return"].astype(float).tolist()
        for week in weeks
    }
    boot = stats.bootstrap_summary(by_week, weeks, label, (5, 95))
    out["bootstrap_p5"] = boot[5] if boot else None
    out["bootstrap_p95"] = boot[95] if boot else None
    out["mean_without_top3"] = stats.mean_without_top(values, 3)
    out["mean_by_week"] = {
        week: {"n": len(v), "mean": stats.mean(v)} for week, v in by_week.items()
    }
    out["weighted_mean"] = weighted_mean(out["mean_by_week"], weights)
    for scenario in ("stress", "flow_preserving"):
        sub = frame[(frame["scenario"] == scenario) & frame["status"].isin(COUNTED)]
        sub_values = sub["net_return"].astype(float).tolist()
        out[f"n_{scenario}"] = len(sub_values)
        out[f"mean_{scenario}"] = stats.mean(sub_values)
    cash = counted["cashback"].astype(bool)
    out["n_without_cashback"] = int((~cash).sum())
    out["mean_without_cashback"] = stats.mean(counted[~cash]["net_return"].astype(float).tolist())
    out["n_cashback_only"] = int(cash.sum())
    out["mean_cashback_only"] = stats.mean(counted[cash]["net_return"].astype(float).tolist())
    return out


def weighted_mean(
    by_week: Mapping[str, Mapping[str, Any]], weights: Mapping[str, float]
) -> float | None:
    """Weekly means weighted by the week's population, over weeks with trades."""
    pairs = [
        (weights[week], item["mean"])
        for week, item in by_week.items()
        if item["n"] and week in weights and weights[week]
    ]
    total = sum(weight for weight, _ in pairs)
    return sum(weight * value for weight, value in pairs) / total if total else None
