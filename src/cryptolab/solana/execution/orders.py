"""Simulated order execution over an observed pool-state path. Nothing is ever signed or sent.

A decision taken at ``decision_ms`` is quoted against the state known at that instant and
filled against the state known ``latency_ms`` later, with slippage protection, random
failures and sell retries. The module is deterministic (the caller supplies every random draw),
uses no information after the landing time, and is pessimistic by default: a pool state that
was not observed is "unknown" (censored), never replaced by another state.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Literal

from cryptolab.solana.execution.amm import (
    PoolState,
    SwapError,
    SwapResult,
    buy_exact_quote_in,
    sell_exact_base_in,
)
from cryptolab.solana.execution.costs import NetworkCosts
from cryptolab.solana.execution.fees import BPS_DENOMINATOR, FeeSchedule
from cryptolab.solana.execution.sizing import is_sandwich_safe


@dataclass(frozen=True)
class PathPoint:
    """Pool state in force from ``time_ms`` until the next point."""

    time_ms: int
    state: PoolState


class StatePath:
    """Observed pool states over time, with the intervals where the observation is reliable."""

    def __init__(self, points: Sequence[PathPoint], coverage: Sequence[tuple[int, int]]) -> None:
        times = [point.time_ms for point in points]
        if any(later <= earlier for earlier, later in zip(times, times[1:])):
            raise ValueError("path points must be strictly increasing in time")
        previous_end: int | None = None
        for start, end in coverage:
            if end <= start:
                raise ValueError("coverage intervals must have start < end")
            if previous_end is not None and start < previous_end:
                raise ValueError("coverage intervals must be sorted and not overlap")
            previous_end = end
        self._points = tuple(points)
        self._times = tuple(times)
        self._coverage = tuple((int(start), int(end)) for start, end in coverage)
        self._starts = tuple(start for start, _ in self._coverage)

    def _interval_start(self, time_ms: int) -> int | None:
        """Start of the coverage interval ``[start, end)`` containing ``time_ms``, if any."""
        index = bisect_right(self._starts, time_ms) - 1
        if index >= 0 and time_ms < self._coverage[index][1]:
            return self._coverage[index][0]
        return None

    def state_at(self, time_ms: int) -> PoolState | None:
        """State of the last point ``p`` with ``interval_start <= p.time_ms <= time_ms``.

        ``[interval_start, interval_end)`` is the coverage interval containing ``time_ms``.
        ``None`` (unknown) when ``time_ms`` is in no interval or no such point exists: a point
        observed before the interval started is stale after the collector gap and is never
        used, and neither is a later point.
        """
        start = self._interval_start(time_ms)
        if start is None:
            return None
        index = bisect_right(self._times, time_ms) - 1
        if index < 0 or self._times[index] < start:
            return None
        return self._points[index].state


def _fraction(name: str, value: object) -> Fraction:
    if isinstance(value, float) or not isinstance(value, (int, Fraction)):
        raise ValueError(f"{name} must be an int or a Fraction, got {type(value).__name__}")
    return Fraction(value)


@dataclass(frozen=True)
class ExecutionParams:
    """Latency, slippage tolerance, failure odds and retry policy of the simulated bot."""

    latency_ms: int = 1_600  # decision to block (4 slots)
    slippage_bps: int = 200  # tolerance on the quote computed at decision time
    drop_probability: Fraction = Fraction(1, 10)  # the transaction reaches no block
    sandwich_probability: Fraction = Fraction(0)  # only acts if the buy is not "safe"
    pool_fee_multiplier: Fraction = Fraction(1)  # 3/2 in the stress scenario
    sell_retries: int = 3
    retry_delay_ms: int = 800
    retry_extra_slippage_bps: int = 300  # tolerance added on every sell retry

    def __post_init__(self) -> None:
        for name in ("drop_probability", "sandwich_probability", "pool_fee_multiplier"):
            object.__setattr__(self, name, _fraction(name, getattr(self, name)))
        for name in (
            "latency_ms",
            "slippage_bps",
            "sell_retries",
            "retry_delay_ms",
            "retry_extra_slippage_bps",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative int")
        if self.slippage_bps > 10_000:
            raise ValueError("slippage_bps cannot exceed 10_000")
        for name in ("drop_probability", "sandwich_probability"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.pool_fee_multiplier < 1:
            raise ValueError("pool_fee_multiplier must be at least 1")

    def stressed(self) -> ExecutionParams:
        """Stress scenario: latency x2, drop x3/2 (capped at 1), sandwich 1/10, pool fees x3/2.

        The sandwich probability and the fee multiplier never go below what is already set.
        """
        return replace(
            self,
            latency_ms=self.latency_ms * 2,
            drop_probability=min(Fraction(1), self.drop_probability * Fraction(3, 2)),
            sandwich_probability=max(self.sandwich_probability, Fraction(1, 10)),
            pool_fee_multiplier=max(self.pool_fee_multiplier, Fraction(3, 2)),
        )


BuyStatus = Literal["filled", "reverted", "dropped", "rejected", "unknown"]


@dataclass(frozen=True)
class BuyOutcome:
    """Result of one simulated buy. ``lamports_spent`` is everything that left the wallet."""

    status: BuyStatus
    decision_ms: int
    landing_ms: int
    base_received: int
    lamports_spent: int  # budget + network costs + stress surcharge + rent (if opened)
    rent_locked: int  # part of lamports_spent that is token account rent
    swap: SwapResult | None  # the swap that was filled, if any
    sandwiched: bool


def _check_draw(name: str, draw: Fraction) -> Fraction:
    draw = _fraction(name, draw)
    if not 0 <= draw < 1:
        raise ValueError(f"{name} must be in [0, 1)")
    return draw


def _ceil_div(numerator: int, denominator: int) -> int:
    return -(-numerator // denominator)


def _stress_surcharge(swap: SwapResult, multiplier: Fraction) -> int:
    """Extra pool fees of the stress scenario: ceil(fees * (multiplier - 1))."""
    extra = (swap.lp_fee + swap.protocol_fee + swap.creator_fee) * (multiplier - 1)
    return _ceil_div(extra.numerator, extra.denominator)


def _min_out(expected: int, slippage_bps: int) -> int:
    return expected * (BPS_DENOMINATOR - min(slippage_bps, BPS_DENOMINATOR)) // BPS_DENOMINATOR


def execute_buy(
    path: StatePath,
    decision_ms: int,
    quote_in: int,
    schedule: FeeSchedule,
    params: ExecutionParams,
    costs: NetworkCosts,
    *,
    drop_draw: Fraction,
    sandwich_draw: Fraction,
    open_token_account: bool = True,
) -> BuyOutcome:
    """Simulate spending ``quote_in`` lamports decided at ``decision_ms``.

    Steps: quote at the decision state (``rejected`` if the swap is invalid, nothing sent);
    land ``latency_ms`` later; ``unknown`` if either state was not observed; ``dropped`` if
    ``drop_draw < drop_probability``; ``reverted`` if the swap fails or yields fewer tokens
    than ``min_base_out``; if ``sandwich_draw < sandwich_probability`` and the budget is not
    sandwich-safe the tokens received are exactly ``min_base_out``. No state after the
    landing time is read.
    """
    drop_draw = _check_draw("drop_draw", drop_draw)
    sandwich_draw = _check_draw("sandwich_draw", sandwich_draw)
    landing_ms = decision_ms + params.latency_ms

    def outcome(
        status: BuyStatus,
        *,
        base: int = 0,
        spent: int = 0,
        rent: int = 0,
        swap: SwapResult | None = None,
        sandwiched: bool = False,
    ) -> BuyOutcome:
        return BuyOutcome(status, decision_ms, landing_ms, base, spent, rent, swap, sandwiched)

    decision = path.state_at(decision_ms)
    if decision is None:
        return outcome("unknown")
    try:
        expected = buy_exact_quote_in(decision, quote_in, schedule).base
    except SwapError:
        return outcome("rejected")
    min_base_out = _min_out(expected, params.slippage_bps)
    landing = path.state_at(landing_ms)
    if landing is None:
        return outcome("unknown")
    if drop_draw < params.drop_probability:
        return outcome("dropped")
    try:
        fill = buy_exact_quote_in(landing, quote_in, schedule)
    except SwapError:
        return outcome("reverted", spent=costs.landed_reverted())
    if fill.base < min_base_out:
        return outcome("reverted", spent=costs.landed_reverted())
    sandwiched = sandwich_draw < params.sandwich_probability and not is_sandwich_safe(
        landing, quote_in, schedule, safety=Fraction(1)
    )
    rent = costs.token_account_rent if open_token_account else 0
    spent = (
        quote_in
        + costs.landed_success()
        + _stress_surcharge(fill, params.pool_fee_multiplier)
        + rent
    )
    return outcome(
        "filled",
        base=min_base_out if sandwiched else fill.base,
        spent=spent,
        rent=rent,
        swap=fill,
        sandwiched=sandwiched,
    )


Counterfactual = Literal["price_taking", "flow_preserving"]
SellStatus = Literal["filled", "reverted", "dropped", "rejected", "unknown"]


@dataclass(frozen=True)
class SellOutcome:
    """Result of one simulated sell attempt. Lamports are net of network costs."""

    status: SellStatus
    decision_ms: int
    landing_ms: int
    base_sold: int
    lamports_received: int  # swap proceeds - stress surcharge - network costs; may be negative
    swap: SwapResult | None


def _counterfactual_state(state: PoolState, base_in: int, mode: str) -> PoolState:
    """State a sell is priced against under the chosen counterfactual.

    ``price_taking`` uses the observed state as is (the rest of the market would have moved
    the price there without us). ``flow_preserving`` moves along the same curve as if our
    tokens were still outside the pool: ``base' = B - base_in`` and
    ``effective' = E * B // (B - base_in)``, the difference going to ``quote_vault``.
    """
    if mode == "price_taking":
        return state
    if base_in >= state.base_vault:
        raise SwapError("cannot shift the pool by its whole base reserve")
    base = state.base_vault - base_in
    effective = state.effective_quote * state.base_vault // base
    return replace(
        state, base_vault=base, quote_vault=state.quote_vault + effective - state.effective_quote
    )


def execute_sell(
    path: StatePath,
    decision_ms: int,
    base_in: int,
    schedule: FeeSchedule,
    params: ExecutionParams,
    costs: NetworkCosts,
    *,
    drop_draw: Fraction,
    extra_slippage_bps: int = 0,
    counterfactual: Counterfactual = "price_taking",
) -> SellOutcome:
    """Simulate selling ``base_in`` tokens decided at ``decision_ms`` (one attempt).

    Same sequence as :func:`execute_buy` with ``min_quote_out`` derived from
    ``slippage_bps + extra_slippage_bps`` (capped at 10_000) and no sandwich. Both the quote
    and the fill use the ``counterfactual`` state. Lamports received are the swap proceeds
    minus the stress surcharge and the landed network cost; they are negative when only
    costs were paid.
    """
    if counterfactual not in ("price_taking", "flow_preserving"):
        raise ValueError(f"unknown counterfactual {counterfactual!r}")
    if extra_slippage_bps < 0:
        raise ValueError("extra_slippage_bps cannot be negative")
    drop_draw = _check_draw("drop_draw", drop_draw)
    landing_ms = decision_ms + params.latency_ms

    def outcome(
        status: SellStatus, *, sold: int = 0, received: int = 0, swap: SwapResult | None = None
    ) -> SellOutcome:
        return SellOutcome(status, decision_ms, landing_ms, sold, received, swap)

    decision = path.state_at(decision_ms)
    if decision is None:
        return outcome("unknown")
    try:
        expected = sell_exact_base_in(
            _counterfactual_state(decision, base_in, counterfactual), base_in, schedule
        ).quote
    except SwapError:
        return outcome("rejected")
    min_quote_out = _min_out(expected, params.slippage_bps + extra_slippage_bps)
    landing = path.state_at(landing_ms)
    if landing is None:
        return outcome("unknown")
    if drop_draw < params.drop_probability:
        return outcome("dropped")
    reverted = outcome("reverted", received=-costs.landed_reverted())
    try:
        fill = sell_exact_base_in(
            _counterfactual_state(landing, base_in, counterfactual), base_in, schedule
        )
    except SwapError:
        return reverted
    if fill.quote < min_quote_out:
        return reverted
    received = (
        fill.quote - _stress_surcharge(fill, params.pool_fee_multiplier) - costs.landed_success()
    )
    return outcome("filled", sold=base_in, received=received, swap=fill)


@dataclass(frozen=True)
class SellSequence:
    """Result of a sell with retries. Lamports add up every attempt, failed ones included."""

    attempts: tuple[SellOutcome, ...]
    status: Literal["filled", "unknown", "unsold"]
    lamports_received: int
    base_sold: int


def sell_with_retries(
    path: StatePath,
    decision_ms: int,
    base_in: int,
    schedule: FeeSchedule,
    params: ExecutionParams,
    costs: NetworkCosts,
    *,
    drop_draws: Sequence[Fraction],
    counterfactual: Counterfactual = "price_taking",
) -> SellSequence:
    """Sell with up to ``1 + sell_retries`` attempts.

    Attempt ``k`` decides at ``decision_ms + k * (latency_ms + retry_delay_ms)`` with
    ``k * retry_extra_slippage_bps`` extra tolerance and stops at the first ``filled`` or
    ``unknown``. One drop draw per attempt is required.
    """
    count = 1 + params.sell_retries
    if len(drop_draws) < count:
        raise ValueError(f"{count} drop draws are required, got {len(drop_draws)}")
    attempts: list[SellOutcome] = []
    status: Literal["filled", "unknown", "unsold"] = "unsold"
    for k in range(count):
        attempt = execute_sell(
            path,
            decision_ms + k * (params.latency_ms + params.retry_delay_ms),
            base_in,
            schedule,
            params,
            costs,
            drop_draw=drop_draws[k],
            extra_slippage_bps=k * params.retry_extra_slippage_bps,
            counterfactual=counterfactual,
        )
        attempts.append(attempt)
        if attempt.status in ("filled", "unknown"):
            status = attempt.status
            break
    return SellSequence(
        tuple(attempts),
        status,
        sum(attempt.lamports_received for attempt in attempts),
        sum(attempt.base_sold for attempt in attempts),
    )


@dataclass(frozen=True)
class RoundTrip:
    """Buy followed by a sell, in lamports. ``None`` means unknown, never a made-up value."""

    status: Literal["closed", "not_entered", "unsold", "unknown"]
    lamports_out: int  # everything that left the wallet on the buy
    lamports_in: int | None  # sell proceeds net of costs, plus the rent recovered
    net_lamports: int | None
    net_return: Fraction | None  # net_lamports / lamports_out


def round_trip(buy: BuyOutcome, sell: SellSequence, costs: NetworkCosts) -> RoundTrip:
    """Combine a buy and its sell sequence into one result.

    * Buy not filled: ``not_entered`` (net = minus what was paid, no return) or ``unknown``.
    * Sell filled: ``closed``; the rent is recovered when ``costs.rent_recovered`` and the
      whole position was sold (the account closes).
    * Sell unsold: the tokens are worth 0, the rent stays locked, only costs are counted.
    * Sell unknown: ``unknown``; no value is invented.
    """
    out = buy.lamports_spent
    if buy.status == "unknown":
        return RoundTrip("unknown", out, None, None, None)
    if buy.status != "filled":
        return RoundTrip("not_entered", out, 0, -out, None)
    if sell.status == "unknown":
        return RoundTrip("unknown", out, None, None, None)
    if sell.base_sold > buy.base_received:
        raise ValueError("cannot sell more tokens than were bought")
    recovered = (
        buy.rent_locked
        if sell.status == "filled" and costs.rent_recovered and sell.base_sold == buy.base_received
        else 0
    )
    received = sell.lamports_received + recovered
    net = received - out
    return RoundTrip(
        "closed" if sell.status == "filled" else "unsold", out, received, net, Fraction(net, out)
    )
