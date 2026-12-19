"""H2, tickets at the floor (part B, 1 min candles): entries, exits and ticket accounting.

Prices are lamports per raw unit: ``p = SOL per token * 1000``. With ``E0`` the effective
quote and ``B0`` the base reserve after migration, ``k0 = E0 * B0`` and the floor is
``k0 / 10**30`` (the whole supply, 10^15 units, inside the pool). A price is turned into a
pool state on the same curve (:func:`state_from_price`). Searches over candles are vectorised
on floats; every comparison whose float result lies within 1e-9 of the bound is redone
exactly with :class:`~fractions.Fraction`, so the outcome equals an exact comparison.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
import pandas as pd

from cryptolab.solana.chain.pumpswap import ZERO_KEY
from cryptolab.solana.execution.amm import (
    PoolState,
    SwapError,
    buy_exact_quote_in,
    sell_exact_base_in,
)
from cryptolab.solana.execution.costs import NetworkCosts
from cryptolab.solana.execution.fees import FeeSchedule
from cryptolab.solana.execution.orders import _counterfactual_state, _stress_surcharge
from cryptolab.solana.study.analysis import stats
from cryptolab.solana.study.analysis.sale import feasible_sale_state, is_capped

FLOOR_DENOMINATOR = 10**30
AT_FLOOR = Fraction(115, 100)
BAND_LOW, BAND_HIGH = Fraction(13, 10), Fraction(2)
MAX_ENTRY = Fraction(5, 2)
TARGET = 2
QUIET_S = 1_800
CANDLE_S = 60
MIN_AGE_S = 3_600
WINDOW_S = 259_200  # three days
CAPITAL_LAMPORTS = 2_650_000_000
NEVER = 2**62
VARIANTS = ("h2a", "h2b")
TICKET_COLUMNS = (
    "pool",
    "week",
    "cashback",
    "variant",
    "status",
    "reason",
    "entry_time",
    "entry_source",
    "exit_time",
    "exit_source",
    "target",
    "days",
    "net_return",
    "lamports_out",
    "lamports_in",
    "sale_impossible",
    "sale_capped",
    "net_return_stress",
    "net_return_flow_preserving",
)


@dataclass(frozen=True)
class FloorConstants:
    k0: int
    vq: int
    e0: int
    b0: int
    p_floor: Fraction
    p_initial: Fraction
    has_coin_creator: bool
    creator_fee_bps: int


def floor_constants(entry: Mapping[str, Any]) -> FloorConstants:
    """Curve constants of a cohort pool (``virtual_quote_at_creation`` None means 0)."""
    vq = int(entry.get("virtual_quote_at_creation") or 0)
    e0 = int(entry["quote_reserve_after_migration"]) + vq
    b0 = int(entry["base_reserve_after_migration"])
    k0 = e0 * b0
    return FloorConstants(
        k0=k0,
        vq=vq,
        e0=e0,
        b0=b0,
        p_floor=Fraction(k0, FLOOR_DENOMINATOR),
        p_initial=Fraction(e0, b0),
        has_coin_creator=entry.get("coin_creator") not in (None, "", ZERO_KEY),
        creator_fee_bps=int(entry.get("creator_fee_bps") or 0),
    )


def lamports_per_unit(sol_per_token: float) -> Fraction:
    """Exact lamports per raw unit of a candle price given in SOL per token."""
    return Fraction(float(sol_per_token)) * 1000


FEE_ADJUSTMENT = Fraction(125, 10_000)


def state_from_price(c: FloorConstants, p: Fraction) -> PoolState:
    """State on the pool's curve at price ``max(p, p_floor)``.

    ``E = ceil(sqrt(k0 * p))`` and ``B = k0 // E``. A candle price can be below the
    physical floor (it includes the fee of the trade that printed it), so the price is
    clamped at the floor; rounding the root up keeps ``B <= 10**15`` there and
    ``k0 - E < E * B <= k0`` everywhere.
    """
    p = max(Fraction(p), c.p_floor)
    target = (c.k0 * p).__ceil__()
    effective = math.isqrt(target)
    if effective * effective < target:
        effective += 1
    effective = max(1, effective)
    base = c.k0 // effective
    quote_vault = max(0, effective - c.vq)
    return PoolState(
        quote_vault=quote_vault,
        base_vault=base,
        virtual_quote=effective - quote_vault,
        has_coin_creator=c.has_coin_creator,
        creator_fee_bps=c.creator_fee_bps,
    )


def buy_state(c: FloorConstants, p: Fraction) -> PoolState:
    """State we buy against: candle price raised by 125 bps (fee distortion), clamped."""
    return state_from_price(c, Fraction(p) * (1 + FEE_ADJUSTMENT))


def sell_state(c: FloorConstants, p: Fraction) -> PoolState:
    """State we sell against: candle price lowered by 125 bps, clamped at the floor."""
    return state_from_price(c, Fraction(p) * (1 - FEE_ADJUSTMENT))


def _compare(values_sol: np.ndarray, bound: Fraction, op: str) -> np.ndarray:
    """Exact ``values * 1000 <= bound`` (``le``) or ``>= bound`` (``ge``), vectorised."""
    approx = np.asarray(values_sol, dtype=float) * 1000.0
    limit = float(bound)
    mask = approx <= limit if op == "le" else approx >= limit
    near = np.flatnonzero(np.abs(approx - limit) <= 1e-9 * abs(limit))
    for index in near:
        exact = lamports_per_unit(values_sol[index])
        mask[index] = exact <= bound if op == "le" else exact >= bound
    return mask


@dataclass(frozen=True)
class Candles:
    """A pool's 1 min candles sorted by ``ts`` (prices in SOL per token, as stored)."""

    ts: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, kind: str = "1m") -> Candles:
        if not len(frame) or "ts" not in frame.columns:
            empty = np.zeros(0)
            return cls(np.zeros(0, np.int64), empty, empty, empty)
        if "kind" in frame.columns:
            frame = frame[frame["kind"] == kind]
        frame = frame.sort_values("ts", kind="stable")
        return cls(
            frame["ts"].to_numpy(dtype=np.int64),
            frame["high"].to_numpy(dtype=float),
            frame["low"].to_numpy(dtype=float),
            frame["close"].to_numpy(dtype=float),
        )

    def __len__(self) -> int:
        return len(self.ts)


def is_quiet(s: Candles, c: FloorConstants, instant: int) -> bool:
    """The last candle before ``instant`` closed at <= 1.15 floor and ended 1,800 s before."""
    index = int(np.searchsorted(s.ts, instant, side="left")) - 1
    if index < 0:
        return False
    return int(s.ts[index]) + CANDLE_S <= instant - QUIET_S and bool(
        _compare(s.close[index : index + 1], AT_FLOOR * c.p_floor, "le")[0]
    )


def _quiet_intervals(s: Candles, c: FloorConstants) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each candle i: quiet instants are ``[ts_i + 1,860, ts_{i+1}]`` if it closed low."""
    floor = _compare(s.close, AT_FLOOR * c.p_floor, "le")
    start = s.ts + CANDLE_S + QUIET_S
    end = np.append(s.ts[1:], NEVER)
    return floor & (start <= end), start, end


@dataclass(frozen=True)
class Entry:
    time: int
    state: PoolState
    price_source: str


@dataclass(frozen=True)
class Exit:
    time: int
    state: PoolState
    target: bool
    price_source: str


def entry_price(entry: Entry) -> Fraction:
    """Price of the state bought against: ``effective_quote / base_vault``."""
    return Fraction(entry.state.effective_quote, entry.state.base_vault)


def h2a_entry(s: Candles, c: FloorConstants, t0: int, *, observed_until: int) -> Entry | None:
    """First instant ``>= t0 + 3,600`` quiet at the floor; buy against the last close."""
    if not len(s):
        return None
    valid, start, end = _quiet_intervals(s, c)
    instant = np.maximum(start, t0 + MIN_AGE_S)
    hits = np.flatnonzero(valid & (instant <= end))
    if not len(hits):
        return None
    index = int(hits[0])
    when = int(instant[index])
    if when >= observed_until:
        return None  # the quiet instant is past what was observed
    return Entry(when, buy_state(c, lamports_per_unit(s.close[index])), "close")


def h2b_entry(s: Candles, c: FloorConstants, *, explain: bool = False) -> Entry | str | None:
    """Episodes: each starts at a quiet-at-the-floor instant (no age requirement).

    Candles after it closing ``<= 1.3 * p_floor`` are skipped. The first close above
    ``1.3 * p_floor`` decides the episode: ``<= 2.0 * p_floor`` is the trigger; above it the
    episode is void and the search resumes at the next quiet instant after that candle. The
    first trigger decides the pool: the next candle, if within 3 days of the trigger, is
    bought at its high when that high is ``<= 2.5 * p_floor`` (no entry otherwise, and no
    later trigger is sought); without one, the trigger close is bought 60 s after the
    trigger candle ended. With ``explain`` a reason string replaces ``None``.
    """

    def none(reason: str) -> str | None:
        return reason if explain else None

    if not len(s):
        return none("no_candles")
    valid, _, _ = _quiet_intervals(s, c)
    quiet = np.flatnonzero(valid)
    if not len(quiet):
        return none("no_quiet")
    above_low = ~_compare(s.close, BAND_LOW * c.p_floor, "le")
    within_high = _compare(s.close, BAND_HIGH * c.p_floor, "le")
    deciding = np.flatnonzero(above_low)
    j: int | None = None
    after = -1  # the next episode starts from a quiet candle index > after
    while True:
        starts = quiet[quiet > after]
        if not len(starts):
            break
        i = int(starts[0])  # quiet instants follow candle i; candles after it are j > i
        later = deciding[deciding > i]
        if not len(later):
            break
        k = int(later[0])
        if within_high[k]:
            j = k
            break
        after = k  # void episode: the price jumped over the band
    if j is None:
        return none("no_trigger")
    if j + 1 < len(s) and int(s.ts[j + 1]) - int(s.ts[j]) <= WINDOW_S:
        if not _compare(s.high[j + 1 : j + 2], MAX_ENTRY * c.p_floor, "le")[0]:
            return none("next_high_above_limit")
        return Entry(
            int(s.ts[j + 1]) + CANDLE_S, buy_state(c, lamports_per_unit(s.high[j + 1])), "next_high"
        )
    return Entry(
        int(s.ts[j]) + 2 * CANDLE_S, buy_state(c, lamports_per_unit(s.close[j])), "trigger_close"
    )


def exit_from(s: Candles, c: FloorConstants, entry: Entry) -> Exit:
    """Target: first close >= 2x the entry price among candles starting in the 3-day window,
    sold at the next candle's low (or that close if none follows in the window). Otherwise
    the last close of a candle starting before the window ends, at entry + 3 days."""
    end = entry.time + WINDOW_S
    lo = int(np.searchsorted(s.ts, entry.time, side="left"))
    hi = int(np.searchsorted(s.ts, end, side="left"))
    hits = np.flatnonzero(_compare(s.close[lo:hi], TARGET * entry_price(entry), "ge"))
    if len(hits):
        k = lo + int(hits[0])
        if k + 1 < hi:
            return Exit(
                int(s.ts[k + 1]) + CANDLE_S,
                sell_state(c, lamports_per_unit(s.low[k + 1])),
                True,
                "next_low",
            )
        return Exit(
            int(s.ts[k]) + CANDLE_S,
            sell_state(c, lamports_per_unit(s.close[k])),
            True,
            "target_close",
        )
    if hi <= lo:  # no candle after the entry: the entry price, sell-adjusted
        return Exit(end, sell_state(c, entry_price(entry)), False, "entry_price")
    return Exit(end, sell_state(c, lamports_per_unit(s.close[hi - 1])), False, "last_close")


SCENARIOS = ("base", "stress", "flow_preserving")
STRESS_FEES = Fraction(3, 2)


def ticket(
    buy_state: PoolState,
    sell_state: PoolState,
    schedule: FeeSchedule,
    costs: NetworkCosts | None = None,
    *,
    scenario: str = "base",
) -> dict[str, Any]:
    """One static round trip of 66,000,000 lamports; no latency and no dropped transaction.

    Out: budget + landed cost + token account rent. In: sell proceeds - landed cost + rent.
    A :class:`SwapError` on the sell makes it worth 0 (the rent is not recovered). A
    :class:`SwapError` on the buy propagates (the caller records no entry).

    Sensitivities (reported only): ``stress`` scales the network costs by 3/2 on both legs
    and adds the pool-fee surcharge ``ceil(fees * 1/2)`` to the buy's outlay and subtracts it
    from the sale (as :mod:`cryptolab.solana.execution.orders`); ``flow_preserving`` prices the sale
    against the state shifted as if our tokens were still outside the pool (the orders
    counterfactual), worth 0 if they are not less than its base reserve.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}")
    costs = costs or (
        NetworkCosts().scaled(STRESS_FEES) if scenario == "stress" else NetworkCosts()
    )
    multiplier = STRESS_FEES if scenario == "stress" else Fraction(1)
    fill = buy_exact_quote_in(buy_state, stats.H2_SIZE, schedule)
    out = (
        stats.H2_SIZE
        + costs.landed_success()
        + costs.token_account_rent
        + _stress_surcharge(fill, multiplier)
    )
    capped = is_capped(sell_state, fill.base)
    try:
        if scenario == "flow_preserving":
            state = _counterfactual_state(sell_state, fill.base, "flow_preserving")
        else:  # pessimistic sale against a feasible state (deviations 9 and 10)
            state = feasible_sale_state(sell_state, fill.base)
        sale = sell_exact_base_in(state, fill.base, schedule)
        back = (
            sale.quote
            - _stress_surcharge(sale, multiplier)
            - costs.landed_success()
            + costs.token_account_rent
        )
        impossible = False
    except SwapError:
        back, impossible = 0, True
    return {
        "lamports_out": out,
        "lamports_in": back,
        "net_lamports": back - out,
        "net_return": float(Fraction(back - out, out)),
        "base_bought": fill.base,
        "sale_impossible": impossible,
        "sale_capped": capped,
    }


def data_problem(meta: Mapping[str, Any] | None) -> str | None:
    """Why a pool's candles cannot be used for H2, or None."""
    if meta is None:
        return "no_candles_file"
    if meta.get("status") != "complete":
        return "download_error"
    state = meta.get("minute_state")
    if state == "unavailable_180d":
        return "unavailable_180d"
    if state == "truncated" or meta.get("minute_truncated"):
        return "minute_series_truncated"
    return None


def pool_tickets(
    entry: Mapping[str, Any],
    week: str,
    frame: pd.DataFrame | None,
    meta: Mapping[str, Any] | None,
    schedule: FeeSchedule,
) -> list[dict[str, Any]]:
    """One record per variant: ``ticket``, ``censored``, ``no_entry``, ``buy_impossible``
    or ``excluded_data``."""
    c = floor_constants(entry)
    common = {"pool": entry["pool"], "week": week, "cashback": bool(entry.get("is_cashback_coin"))}
    problem = data_problem(meta)
    records: list[dict[str, Any]] = []
    s = Candles.from_frame(frame if frame is not None else pd.DataFrame())
    for variant in VARIANTS:
        record: dict[str, Any] = {
            **common,
            "variant": variant,
            "status": "no_entry",
            "reason": None,
            "entry_time": None,
            "entry_source": None,
            "exit_time": None,
            "exit_source": None,
            "target": False,
            "days": math.nan,
            "net_return": math.nan,
            "lamports_out": None,
            "lamports_in": None,
            "sale_impossible": False,
            "sale_capped": False,
            "net_return_stress": math.nan,
            "net_return_flow_preserving": math.nan,
        }
        records.append(record)
        if problem:
            record.update(status="excluded_data", reason=problem)
            continue
        observed_until = int(meta["observed_until"])
        if variant == "h2a":
            found: Any = h2a_entry(s, c, int(meta["t0"]), observed_until=observed_until)
            reason = "no_quiet_after_60_min"
        else:
            found = h2b_entry(s, c, explain=True)
            reason = found if isinstance(found, str) else None
        if not isinstance(found, Entry):
            record["reason"] = reason
            continue
        record.update(entry_time=found.time, entry_source=found.price_source)
        if observed_until < found.time + WINDOW_S:
            record.update(status="censored", reason="observed_until_before_entry_plus_3_days")
            continue
        out = exit_from(s, c, found)
        try:
            result = ticket(found.state, out.state, schedule)
        except SwapError:
            record.update(status="buy_impossible", reason="buy_swap_error")
            continue
        record.update(
            status="ticket",
            exit_time=out.time,
            exit_source=out.price_source,
            target=out.target,
            days=(out.time - found.time) / 86_400,
            net_return=result["net_return"],
            lamports_out=result["lamports_out"],
            lamports_in=result["lamports_in"],
            sale_impossible=result["sale_impossible"],
            sale_capped=result["sale_capped"],
        )
        for scenario in ("stress", "flow_preserving"):
            record[f"net_return_{scenario}"] = ticket(
                found.state, out.state, schedule, scenario=scenario
            )["net_return"]
    return records


def variant_metrics(frame: pd.DataFrame, weeks: Sequence[str], label: str) -> dict[str, Any]:
    """Pre-registered figures and decision of one H2 variant (tickets only in the mean)."""
    frame = frame.reindex(columns=list(dict.fromkeys([*frame.columns, *TICKET_COLUMNS])))
    tickets = frame[frame["status"] == "ticket"] if len(frame) else frame
    values = tickets["net_return"].astype(float).tolist() if len(frame) else []
    out: dict[str, Any] = {"tickets": len(values)}
    out["status_counts"] = (
        {str(k): int(v) for k, v in frame["status"].value_counts().sort_index().items()}
        if len(frame)
        else {}
    )
    out["censored"] = int(out["status_counts"].get("censored", 0))
    out["no_entry_reasons"] = (
        {
            str(k): int(v)
            for k, v in frame[
                frame["status"].isin(["no_entry", "excluded_data", "buy_impossible"])
            ]["reason"]
            .value_counts()
            .sort_index()
            .items()
        }
        if len(frame)
        else {}
    )
    out.update({key: value for key, value in stats.describe(values).items() if key != "n"})
    out["p2_5"] = stats.percentile(values, 2.5)
    out["p97_5"] = stats.percentile(values, 97.5)
    out["sale_impossible"] = int(tickets["sale_impossible"].astype(bool).sum()) if values else 0
    out["sale_capped"] = (
        int(tickets["sale_capped"].fillna(False).astype(bool).sum()) if values else 0
    )
    out["target_fraction"] = float(tickets["target"].astype(bool).mean()) if values else None
    days = tickets["days"].astype(float).tolist() if values else []
    out["capital_days_per_ticket"] = stats.mean(days)
    by_week = {
        week: tickets[tickets["week"] == week]["net_return"].astype(float).tolist()
        if values
        else []
        for week in weeks
    }
    boot = stats.bootstrap_summary(by_week, weeks, label, (2.5, 97.5))
    out["bootstrap_p2_5"] = boot[2.5] if boot else None
    out["bootstrap_p97_5"] = boot[97.5] if boot else None
    out["top_removed"] = stats.top_one_percent_count(len(values)) if values else 0
    out["mean_without_top_1pct"] = (
        stats.mean_without_top(values, out["top_removed"]) if values else None
    )
    out["mean_by_week"] = {
        week: {"n": len(v), "mean": stats.mean(v)} for week, v in by_week.items()
    }
    cost = (
        int(tickets["lamports_out"].iloc[0])
        if values
        else stats.H2_SIZE + NetworkCosts().landed_success() + NetworkCosts().token_account_rent
    )
    out["lamports_out_per_ticket"] = cost
    out["simultaneous_tickets_2_65_sol"] = CAPITAL_LAMPORTS // cost
    mean_days = out["capital_days_per_ticket"]
    out["tickets_per_day_2_65_sol"] = (
        out["simultaneous_tickets_2_65_sol"] / mean_days if mean_days else None
    )
    if values:
        cash = tickets["cashback"].astype(bool)
        out["mean_without_cashback"] = stats.mean(
            tickets[~cash]["net_return"].astype(float).tolist()
        )
        out["n_without_cashback"] = int((~cash).sum())
    else:
        out["mean_without_cashback"], out["n_without_cashback"] = None, 0
    for scenario in ("stress", "flow_preserving"):  # reported only, never decide
        sub = tickets[f"net_return_{scenario}"].astype(float).dropna().tolist() if values else []
        out[f"n_{scenario}"] = len(sub)
        out[f"mean_{scenario}"] = stats.mean(sub)
    out["decision"] = stats.h2_decision(
        mean=out["mean"], p2_5=out["bootstrap_p2_5"], trimmed_mean=out["mean_without_top_1pct"]
    )
    return out
