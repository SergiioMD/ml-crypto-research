"""Constants, deterministic draws, week-block bootstrap, summaries and decision rules."""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from hashlib import sha256
from typing import Any

import numpy as np

from cryptolab.solana.study.cohort import WEEKS

SEED = 20261111
H1_SIZE = 250_000_000
H2_SIZE = 66_000_000
DISCOVERY_WEEKS = WEEKS[:14]  # 2026-W22 .. 2026-W35 (25-05 to 30-08)
CONFIRMATION_WEEKS = WEEKS[14:]  # 2026-W36 .. 2026-W44 (31-08 to 01-11)
AGES = (2, 5, 15, 60)
HORIZONS = (5, 30, 60)
RULES = ("R0", "R1", "R2", "R3", "R4", "R5", "R6")
COMBINATIONS = tuple((age, horizon, rule) for age in AGES for horizon in HORIZONS for rule in RULES)
MIN_EXECUTED_DISCOVERY = 60
MIN_EXECUTED_CONFIRMATION = 40
BOOTSTRAP_RESAMPLES = 2_000
DRAW_KINDS = ("buy_drop", "buy_sandwich", "sell_drop")
PERCENTILES = (5, 25, 75, 95)


def draw(pool: str, age: int, horizon: int, rule: str, kind: str, k: int) -> Fraction:
    """Deterministic draw in [0, 1) from ``20261111|pool|age|horizon|rule|kind|k``."""
    if kind not in DRAW_KINDS:
        raise ValueError(f"unknown draw kind {kind!r}")
    key = f"{SEED}|{pool}|{age}|{horizon}|{rule}|{kind}|{k}"
    return Fraction(int.from_bytes(sha256(key.encode("utf-8")).digest()[:8], "big"), 2**64)


def percentile(values: Sequence[float], q: float) -> float | None:
    """Percentile ``q`` (0..100) with linear interpolation (numpy default); None if empty."""
    if len(values) == 0:
        return None
    return float(np.percentile(np.asarray(values, dtype=float), q))


def bootstrap_means(
    by_week: Mapping[str, Sequence[float]],
    weeks: Sequence[str],
    label: str,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> list[float]:
    """Means of ``resamples`` week-block resamples.

    Each resample draws ``len(weeks)`` weeks with replacement (``random.Random`` seeded with
    ``20261111|bootstrap|{label}``) and pools their trades; a resample without trades is
    drawn again. Empty when there is no trade at all.
    """
    weeks = list(weeks)
    sums = {week: float(sum(by_week.get(week, ()))) for week in weeks}
    counts = {week: len(by_week.get(week, ())) for week in weeks}
    if not weeks or sum(counts.values()) == 0:
        return []
    rng = random.Random(f"{SEED}|bootstrap|{label}")
    means: list[float] = []
    for _ in range(resamples):
        while True:
            picks = rng.choices(weeks, k=len(weeks))
            count = sum(counts[week] for week in picks)
            if count:
                break
        means.append(sum(sums[week] for week in picks) / count)
    return means


def bootstrap_summary(
    by_week: Mapping[str, Sequence[float]], weeks: Sequence[str], label: str, qs: Iterable[float]
) -> dict[float, float] | None:
    """Requested percentiles of the bootstrap means; None when there is no trade."""
    means = bootstrap_means(by_week, weeks, label)
    if not means:
        return None
    return {q: percentile(means, q) for q in qs}


def mean(values: Sequence[float]) -> float | None:
    return float(sum(values) / len(values)) if len(values) else None


def mean_without_top(values: Sequence[float], count: int) -> float | None:
    """Mean after removing the ``count`` largest values; None if nothing is left."""
    if len(values) <= count:
        return None
    return mean(sorted(values)[: len(values) - count])


def top_one_percent_count(n: int) -> int:
    """1 % of ``n`` rounded up, at least 1."""
    return max(1, math.ceil(n / 100))


def describe(values: Sequence[float]) -> dict[str, Any]:
    """Count, mean, median, percentiles 5/25/75/95 and probability of a return below -0.5."""
    values = [float(v) for v in values]
    out: dict[str, Any] = {"n": len(values), "mean": mean(values), "median": percentile(values, 50)}
    for q in PERCENTILES:
        out[f"p{q}"] = percentile(values, q)
    out["prob_below_minus_half"] = sum(v < -0.5 for v in values) / len(values) if values else None
    return out


def select_combination(
    rows: Sequence[Mapping[str, Any]], minimum: int = MIN_EXECUTED_DISCOVERY
) -> Mapping[str, Any] | None:
    """Highest bootstrap p5 among the rows with at least ``minimum`` executed trades.

    Ties go to the first row in (age, horizon, rule) order; None if no row qualifies.
    """
    order = {combo: index for index, combo in enumerate(COMBINATIONS)}
    eligible = [
        row for row in rows if row["executed"] >= minimum and row.get("bootstrap_p5") is not None
    ]
    if not eligible:
        return None
    return sorted(
        eligible,
        key=lambda row: (
            -row["bootstrap_p5"],
            order.get((row["age_min"], row["horizon_min"], row["rule"]), len(order)),
        ),
    )[0]


def h1_decision(*, selected: bool, executed: int, mean: float | None) -> str:
    """Pre-registered H1 decision from the confirmation mean."""
    if not selected:
        return "not_evaluable"
    if executed < MIN_EXECUTED_CONFIRMATION or mean is None:
        return "inconclusive"
    if mean > 0:
        return "continue"
    if mean >= -0.025:
        return "reduced_scope"
    return "abandon"


def h2_decision(*, mean: float | None, p2_5: float | None, trimmed_mean: float | None) -> str:
    """``pass`` if mean > 0, bootstrap p2.5 > -0.01 and the mean without the top 1 % > 0."""
    if mean is None or p2_5 is None or trimmed_mean is None:
        return "abandon"
    return "pass" if mean > 0 and p2_5 > -0.01 and trimmed_mean > 0 else "abandon"
