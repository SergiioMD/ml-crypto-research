"""Descriptive statistics (no hypothesis, no threshold): floor fractions, time to the floor,
peaks over the initial price (1 min candles, part B) and activity and candle error (part A).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from cryptolab.solana.study.analysis import stats
from cryptolab.solana.study.analysis.h1 import PartAPool
from cryptolab.solana.study.analysis.h2 import (
    AT_FLOOR,
    CANDLE_S,
    Candles,
    _compare,
    data_problem,
    floor_constants,
)
from cryptolab.solana.study.paths import slot_time_ms, window_slots

HORIZONS_S = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "60m": 3_600,
    "6h": 21_600,
    "24h": 86_400,
    "72h": 259_200,
    "14d": 1_209_600,
}
PEAKS = {"2x": 2, "5x": 5, "10x": 10}
RATE_WINDOWS_MIN = {"5m": 5, "30m": 30, "130m": 130}
SECOND_CANDLE_S = 15


def candle_pool_summary(
    entry: Mapping[str, Any], frame: pd.DataFrame | None, meta: Mapping[str, Any] | None
) -> dict[str, Any]:
    """One pool from its 1 min candles.

    At instant ``t0 + h`` the price is the close of the last candle that had ended
    (``ts + 60 <= instant``), or the initial price ``E0 / B0`` before the first candle; the
    pool is at the floor when that price is ``<= 1.15 * p_floor``. ``None`` (censored) when
    the instant is after ``observed_until``. Pools whose 1 min series is unusable (missing,
    error, older than 180 days, truncated) get only a ``status``.
    """
    record: dict[str, Any] = {
        "pool": entry["pool"],
        "status": data_problem(meta) or "ok",
        "cashback": bool(entry.get("is_cashback_coin")),
    }
    if record["status"] != "ok":
        return record
    c = floor_constants(entry)
    s = Candles.from_frame(frame if frame is not None else pd.DataFrame())
    t0, observed_until = int(meta["t0"]), int(meta["observed_until"])
    floor = _compare(s.close, AT_FLOOR * c.p_floor, "le")
    initial_at_floor = c.p_initial <= AT_FLOOR * c.p_floor
    ends = s.ts + CANDLE_S
    at_floor: dict[str, bool | None] = {}
    for label, seconds in HORIZONS_S.items():
        instant = t0 + seconds
        if instant > observed_until:
            at_floor[label] = None
            continue
        index = int(np.searchsorted(ends, instant, side="right")) - 1
        at_floor[label] = bool(floor[index]) if index >= 0 else bool(initial_at_floor)
    record["at_floor"] = at_floor
    hits = np.flatnonzero(floor)
    record["time_to_floor_s"] = int(ends[hits[0]] - t0) if len(hits) else None
    record["observed_s"] = observed_until - t0
    record["peak_above"] = {
        label: bool(_compare(s.high, m * c.p_initial, "ge").any()) for label, m in PEAKS.items()
    }
    return record


def _floor_block(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    usable = [r for r in records if r["status"] == "ok"]
    block: dict[str, Any] = {
        "pools": len(records),
        "usable": len(usable),
        "excluded": dict(
            sorted(Counter(r["status"] for r in records if r["status"] != "ok").items())
        ),
    }
    block["at_floor"] = {}
    for label in HORIZONS_S:
        known = [r["at_floor"][label] for r in usable if r["at_floor"][label] is not None]
        block["at_floor"][label] = {
            "known": len(known),
            "at_floor": int(sum(known)),
            "censored": len(usable) - len(known),
            "fraction": sum(known) / len(known) if known else None,
        }
    times = [r["time_to_floor_s"] / 60 for r in usable if r["time_to_floor_s"] is not None]
    block["time_to_floor"] = {
        "reached": len(times),
        "not_reached_while_observed": len(usable) - len(times),
        "minutes": {f"p{q}": stats.percentile(times, q) for q in (10, 25, 50, 75, 90)},
    }
    block["peak_above"] = {
        label: {
            "pools": int(sum(r["peak_above"][label] for r in usable)),
            "fraction": (
                sum(r["peak_above"][label] for r in usable) / len(usable) if usable else None
            ),
        }
        for label in PEAKS
    }
    return block


def aggregate_candles(records: Sequence[Mapping[str, Any]], weeks: Sequence[str]) -> dict[str, Any]:
    """Floor fractions, time to floor and peaks by week and in total (censored apart)."""
    return {
        "total": _floor_block(records),
        "by_week": {
            week: _floor_block([r for r in records if r.get("week") == week]) for week in weeks
        },
    }


def part_a_pool_summary(
    pool: PartAPool, meta: Mapping[str, Any], candles: pd.DataFrame | None, t0: int
) -> dict[str, Any]:
    """Swaps per minute in the first 5, 30 and 130 minutes and 15 s candle-close errors.

    A rate is ``None`` when the pool's coverage ends before the window does. The error of a
    15 s candle is ``|close - exact| / exact`` with the exact price ``effective_quote /
    base_vault`` of the path at the candle's end; candles at unknown instants are skipped.
    """
    n = window_slots(meta)
    migration_slot = int(meta["migration"]["slot"])
    coverage_end = slot_time_ms(int(meta["coverage_end_slot"]), migration_slot, n)
    rates: dict[str, float | None] = {}
    for label, minutes in RATE_WINDOWS_MIN.items():
        limit = minutes * 60_000
        if coverage_end < limit:
            rates[label] = None
            continue
        rates[label] = int((pool.time_ms <= limit).sum()) / minutes
    errors: list[float] = []
    if candles is not None and len(candles):
        second = candles[candles["kind"] == "15s"]
        for ts, close in zip(
            second["ts"].to_numpy(dtype=np.int64), second["close"].to_numpy(dtype=float)
        ):
            instant = (int(ts) + SECOND_CANDLE_S - t0) * 1000
            if instant < 0 or instant > 7_800_000:
                continue
            state = pool.path.state_at(instant)
            if state is None or state.base_vault <= 0:
                continue
            exact = state.effective_quote / state.base_vault
            errors.append(abs(close * 1000 - exact) / exact)
    counts = meta.get("counts") or {}
    return {
        "pool": pool.pool,
        "cashback": pool.cashback,
        "ops_per_min": rates,
        "candle_errors": errors,
        "transactions": int(counts.get("transactions", 0)),
        "transactions_failed": int(counts.get("transactions_failed", 0)),
        "window_complete": bool(meta.get("window_complete")),
        "qa_ok": bool(meta.get("qa_ok")),
    }


def _part_a_block(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    block: dict[str, Any] = {
        "pools": len(records),
        "window_complete": sum(r["window_complete"] for r in records),
        "qa_ok": sum(r["qa_ok"] for r in records),
    }
    block["ops_per_min"] = {}
    for label in RATE_WINDOWS_MIN:
        values = [r["ops_per_min"][label] for r in records if r["ops_per_min"][label] is not None]
        block["ops_per_min"][label] = {
            "pools": len(values),
            "mean": stats.mean(values),
            "median": stats.percentile(values, 50),
            "p90": stats.percentile(values, 90),
        }
    errors = [e for r in records for e in r["candle_errors"]]
    block["candle_error"] = {
        "candles": len(errors),
        "median": stats.percentile(errors, 50),
        "p90": stats.percentile(errors, 90),
        "p99": stats.percentile(errors, 99),
    }
    transactions = sum(r["transactions"] for r in records)
    failed = sum(r["transactions_failed"] for r in records)
    block["failed_transactions"] = {
        "transactions": transactions,
        "failed": failed,
        "note": "the download filters failed transactions server-side: the share cannot be measured",
    }
    return block


def aggregate_part_a(records: Sequence[Mapping[str, Any]], weeks: Sequence[str]) -> dict[str, Any]:
    return {
        "total": _part_a_block(records),
        "by_week": {
            week: _part_a_block([r for r in records if r.get("week") == week]) for week in weeks
        },
    }
