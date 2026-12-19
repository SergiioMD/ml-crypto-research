"""Outcomes (prefix ``y_``) of a decision at age ``t``: they use the future by design.

They are read from the pool's full exact path (:func:`cryptolab.solana.study.paths.build_state_path`
on every row) and never feed a variable. Horizons ``h`` in minutes; every outcome of
``(t, h)`` is NaN, with ``y_censor_h`` saying why, when:

* ``no_state_t``: the state at ``t`` is unknown (collector gap or unmodelled action);
* ``beyond_window``: ``t + h`` is at or past the end of the observed window (130 min, or
  earlier when the download is incomplete: ``coverage_end_slot``);
* ``no_state_t_h``: the state at ``t + h`` is unknown (price outcomes only).

Round trip (``y_net_h``): 0.25 SOL bought at ``t`` and sold ``h`` minutes after the buy
lands (the convention of :mod:`cryptolab.solana.study.analysis.h1`), with the frozen simulator
(:mod:`cryptolab.solana.execution.orders`) made deterministic: drop probability 0 (no lost
transactions), every draw 0. Pool fees from the versioned fee table; network costs
``NetworkCosts()``; the sale is priced against the observed state made feasible for our
tokens (:class:`cryptolab.solana.study.analysis.sale.FeasiblePath`, ``price_taking``).

Stress (``y_net_stress_h``): ``ExecutionParams().stressed()`` (latency x2, pool fees x3/2,
sandwich probability 1/10) with the drop probability set to 0 and the sandwich draw fixed
at 0, so a buy that is not sandwich-safe is always sandwiched (pessimistic, deterministic);
network costs ``NetworkCosts().scaled(3/2)`` as in the H1 stress scenario.

``y_net_h`` is NaN when the buy does not fill (``y_buy_ok`` = 0) or the sale's state is
unknown; an ``unsold`` position (no sale possible) counts with its loss, as in H1.
"""

from __future__ import annotations

import math
from dataclasses import replace
from fractions import Fraction
from typing import Any

from cryptolab.solana.execution.costs import NetworkCosts
from cryptolab.solana.execution.fees import FeeSchedule
from cryptolab.solana.execution.orders import (
    ExecutionParams,
    SellSequence,
    execute_buy,
    round_trip,
    sell_with_retries,
)
from cryptolab.solana.research.features import MINUTE_MS, PoolInput
from cryptolab.solana.study.analysis.sale import FeasiblePath

HORIZONS = (1, 5, 15, 30, 60)
SIZE_LAMPORTS = 250_000_000
DRAW = Fraction(0)
NAN = math.nan
SCENARIOS: dict[str, tuple[ExecutionParams, NetworkCosts]] = {
    "base": (replace(ExecutionParams(), drop_probability=Fraction(0)), NetworkCosts()),
    "stress": (
        replace(ExecutionParams().stressed(), drop_probability=Fraction(0)),
        NetworkCosts().scaled(Fraction(3, 2)),
    ),
}


def _outcome_table() -> dict[str, str]:
    v = {
        "y_buy_ok": "1 if the 0.25 SOL buy at t fills (base scenario), 0 if not, NaN if "
        "the state is unknown",
        "y_buy_ok_stress": "same for the stress scenario",
        "y_buy_status": "buy status of the base scenario (filled, reverted, rejected, unknown)",
    }
    for h in HORIZONS:
        v[f"y_ratio_{h}"] = f"effective price at t+{h} min over the price at t, minus 1"
        v[f"y_max_{h}"] = f"highest effective price in (t, t+{h}] over the price at t, minus 1"
        v[f"y_min_{h}"] = f"lowest effective price in (t, t+{h}] over the price at t, minus 1"
        v[f"y_net_{h}"] = (
            f"net return of the deterministic 0.25 SOL round trip, sold {h} min after the buy lands"
        )
        v[f"y_net_stress_{h}"] = f"same as y_net_{h} under the deterministic stress scenario"
        v[f"y_censor_{h}"] = "why the outcomes are NaN: '', no_state_t, beyond_window, no_state_t_h"
        v[f"y_status_{h}"] = (
            "round-trip status, base (closed, unsold, not_entered, unknown, censored)"
        )
        v[f"y_status_stress_{h}"] = "round-trip status, stress"
    return v


OUTCOMES: dict[str, str] = _outcome_table()


def _price(state) -> float:
    return state.effective_quote / state.base_vault


def _trip(
    pool: PoolInput, t_ms: int, buy, h: int, scenario: str, schedule: FeeSchedule
) -> tuple[float, str]:
    params, costs = SCENARIOS[scenario]
    if buy.status != "filled":
        sell = SellSequence((), "unsold", 0, 0)
    else:
        sell = sell_with_retries(
            FeasiblePath(pool.full_path(), buy.base_received),
            buy.landing_ms + h * MINUTE_MS,
            buy.base_received,
            schedule,
            params,
            costs,
            drop_draws=[DRAW] * (1 + params.sell_retries),
            counterfactual="price_taking",
        )
    trip = round_trip(buy, sell, costs)
    if buy.status != "filled" or trip.net_return is None:
        return NAN, trip.status
    return float(trip.net_return), trip.status


def outcomes_at(pool: PoolInput, t_ms: int, schedule: FeeSchedule) -> dict[str, Any]:
    """Every ``y_`` column of the decision at ``t_ms`` (reads the whole future)."""
    path = pool.full_path()
    end = pool.coverage_end_ms
    state = path.state_at(t_ms)
    y: dict[str, Any] = {}
    buys = {}
    for scenario, (params, costs) in SCENARIOS.items():
        buys[scenario] = execute_buy(
            path, t_ms, SIZE_LAMPORTS, schedule, params, costs, drop_draw=DRAW, sandwich_draw=DRAW
        )
    for scenario, column in (("base", "y_buy_ok"), ("stress", "y_buy_ok_stress")):
        status = buys[scenario].status
        y[column] = NAN if status == "unknown" else float(status == "filled")
    y["y_buy_status"] = buys["base"].status
    p_t = _price(state) if state is not None else NAN
    points = path._points  # read-only: the full path's states over time
    for h in HORIZONS:
        end_h = t_ms + h * MINUTE_MS
        cell = {f"y_{name}_{h}": NAN for name in ("ratio", "max", "min", "net", "net_stress")}
        cell[f"y_status_{h}"] = cell[f"y_status_stress_{h}"] = "censored"
        if state is None:
            reason = "no_state_t"
        elif end_h >= end:
            reason = "beyond_window"
        else:
            reason = ""
            later = path.state_at(end_h)
            if later is None:
                reason = "no_state_t_h"
            else:
                inside = [_price(p.state) for p in points if t_ms < p.time_ms <= end_h]
                cell[f"y_ratio_{h}"] = _price(later) / p_t - 1
                cell[f"y_max_{h}"] = max([p_t] + inside) / p_t - 1
                cell[f"y_min_{h}"] = min([p_t] + inside) / p_t - 1
            for scenario, suffix in (("base", ""), ("stress", "_stress")):
                value, status = _trip(pool, t_ms, buys[scenario], h, scenario, schedule)
                cell[f"y_net{suffix}_{h}"] = value
                cell[f"y_status{suffix}_{h}"] = status
        cell[f"y_censor_{h}"] = reason
        y.update(cell)
    return y
