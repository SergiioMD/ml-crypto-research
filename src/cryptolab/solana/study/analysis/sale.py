"""Feasible pessimistic sale (pre-registration deviations 9 and 10).

``price_taking`` prices our tokens against the observed state, a world where they are not
outside the pool. Near the floor that state is impossible once we hold ``t`` tokens: the
pool cannot contain more than ``supply - t``. The feasible state keeps the observed state
when it is possible and otherwise moves along the same curve to ``base = supply - t`` (the
others hold nothing), the difference in effective reserves going to ``quote_vault`` (the
formula of :func:`cryptolab.solana.execution.orders._counterfactual_state`).
"""

from __future__ import annotations

from dataclasses import replace

from cryptolab.solana.execution.amm import PoolState, SwapError


def is_capped(state: PoolState, tokens: int) -> bool:
    """True when the observed state plus our tokens exceeds the supply."""
    return state.base_vault + tokens > state.base_supply


def feasible_sale_state(state: PoolState, tokens: int) -> PoolState:
    """The observed state, or the closest one on its curve that leaves room for ``tokens``."""
    if not is_capped(state, tokens):
        return state
    base = state.base_supply - tokens
    if base <= 0:
        raise SwapError("our tokens are the whole supply")
    effective = state.effective_quote * state.base_vault // base
    return replace(
        state, base_vault=base, quote_vault=state.quote_vault + effective - state.effective_quote
    )


class FeasiblePath:
    """A path whose states are made feasible for a sale of ``tokens`` (None stays None)."""

    def __init__(self, inner, tokens: int) -> None:
        self.inner = inner
        self.tokens = tokens

    def state_at(self, time_ms: int) -> PoolState | None:
        state = self.inner.state_at(time_ms)
        if state is None:
            return None
        return feasible_sale_state(state, self.tokens)
