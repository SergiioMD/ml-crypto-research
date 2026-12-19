"""Position sizing rule that keeps a buy unprofitable to sandwich.

Why the rule works: in a constant-product pool a bot that front-runs a buy of ``q`` lamports
and sells right after the victim only profits if the price impact the victim causes (about
``q / effective_quote``) exceeds the fee the bot pays on both of its own legs. Capping
``q`` at a fraction of ``fee_per_side * effective_quote`` therefore removes the incentive.
"""

from __future__ import annotations

from fractions import Fraction

from cryptolab.solana.execution.amm import PoolState
from cryptolab.solana.execution.fees import BPS_DENOMINATOR, FeeSchedule

DEFAULT_SAFETY = Fraction(1, 2)


def _bound(state: PoolState, schedule: FeeSchedule, safety: Fraction) -> Fraction:
    safety = Fraction(safety)
    if safety < 0:
        raise ValueError("safety cannot be negative")
    total_bps = schedule.rates_for(state.market_cap_lamports()).total_bps
    return safety * Fraction(total_bps, BPS_DENOMINATOR) * state.effective_quote


def max_sandwich_safe_quote(
    state: PoolState, schedule: FeeSchedule, safety: Fraction = DEFAULT_SAFETY
) -> int:
    """Largest budget ``q`` with ``q <= safety * (total_bps / 10_000) * effective_quote``.

    Rounded down, in lamports. ``total_bps`` is the per-side fee of the tier the state is in.
    """
    return max(0, _bound(state, schedule, safety).__floor__())


def is_sandwich_safe(
    state: PoolState, quote_in: int, schedule: FeeSchedule, safety: Fraction = DEFAULT_SAFETY
) -> bool:
    """True when ``quote_in`` is within the sandwich-safe bound for ``state``."""
    return quote_in <= _bound(state, schedule, safety)
