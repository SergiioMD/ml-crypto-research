"""Exact integer swap math of the PumpSwap AMM (pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA).

Every amount is a Python ``int`` in lamports or raw token units; no float is used.
Formulas and rounding follow the official TypeScript SDK (``@pump-fun/pump-swap-sdk`` 2.2.0:
``buyBaseInput``, ``exactQuoteInFees``/``buyQuoteInput``, ``sellBaseInput``, ``sellAmounts``,
``buyDebit``) and were checked against real mainnet swaps (tests/test_execution_amm_onchain.py):

* Prices use the effective quote reserves ``quote_vault + virtual_quote`` (signed) and the
  raw base vault balance.
* Fee tier: market cap ``effective_quote * supply // base_vault`` (supply is the live mint
  supply, or 10^15 on mayhem pools), looked up in the ``fee_config`` tiers.
* Every fee is ``ceil(amount * bps / 10_000)``.
* v1 instructions pay the protocol and creator fees out in the same transaction; v2
  instructions keep them in the quote vault, book them in ``Pool.protocol_fees`` /
  ``Pool.creator_fees`` and subtract them from ``virtual_quote_reserves``, except the buyback
  slice of the protocol fee (``floor(protocol_fee * buyback_bps / 10_000)``), which is paid
  out. Prices, fees and user amounts are identical; effective reserves evolve identically.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from cryptolab.solana.execution.fees import BPS_DENOMINATOR, FeeRates, FeeSchedule, fee_amount

TOTAL_TOKEN_SUPPLY = 1_000_000_000_000_000
DEFAULT_BUYBACK_BPS = 5_000  # GlobalConfig.buyback_basis_points on 11-11-2026
Variant = Literal["v1", "v2"]


class SwapError(ValueError):
    """The swap is invalid or the program would reject it."""


@dataclass(frozen=True)
class PoolState:
    """Pool state that determines a swap, plus the static pool flags that change fees."""

    quote_vault: int  # lamports in the pool's quote token account
    base_vault: int  # raw units in the pool's base token account
    virtual_quote: int  # Pool.virtual_quote_reserves (i128, may be negative)
    base_supply: int = TOTAL_TOKEN_SUPPLY  # live base mint supply (burns lower it)
    protocol_fees: int = 0  # Pool.protocol_fees: protocol fee kept by v2 trades
    creator_fees: int = 0  # Pool.creator_fees: creator fee kept by v2 trades
    has_coin_creator: bool = True  # False when Pool.coin_creator is the zero key
    creator_fee_bps: int = 0  # Pool.creator_fee_bps; nonzero replaces the tier's creator rate
    is_mayhem_mode: bool = False

    @property
    def effective_quote(self) -> int:
        """Quote reserves the program prices against."""
        return self.quote_vault + self.virtual_quote

    @property
    def real_quote(self) -> int:
        """Vault balance that is liquidity (fees kept by v2 trades excluded)."""
        return self.quote_vault - self.protocol_fees - self.creator_fees

    def market_cap_lamports(self) -> int:
        """Market cap used to pick the fee tier (pump-amm ``Pool::market_cap``)."""
        if self.base_vault <= 0:
            raise SwapError("pool has no base reserves")
        supply = TOTAL_TOKEN_SUPPLY if self.is_mayhem_mode else self.base_supply
        return self.effective_quote * supply // self.base_vault


@dataclass(frozen=True)
class SwapResult:
    side: Literal["buy", "sell"]
    quote: int  # buy: lamports the user pays, fees included
    # sell: lamports the user receives, fees deducted
    base: int  # tokens received (buy) or delivered (sell)
    lp_fee: int
    protocol_fee: int  # includes the buyback slice
    creator_fee: int
    state_after: PoolState
    quote_swapped: int = 0  # swap leg: quote priced by the curve (buy) or gross output (sell)
    buyback_fee: int = 0  # part of protocol_fee paid to a buyback recipient
    rates: FeeRates = FeeRates(0, 0, 0)


def _require_amount(name: str, value: object) -> int:
    if type(value) is not int:
        raise SwapError(f"{name} must be an int, got {type(value).__name__}")
    if value <= 0:
        raise SwapError(f"{name} must be positive")
    return value


def _check(state: PoolState, variant: str) -> None:
    if variant not in ("v1", "v2"):
        raise SwapError(f"unknown variant {variant!r}")
    if state.base_vault <= 0 or state.effective_quote <= 0:
        raise SwapError("pool is empty")


def _rates(state: PoolState, schedule: FeeSchedule) -> FeeRates:
    rates = schedule.rates_for(state.market_cap_lamports())
    creator = state.creator_fee_bps or rates.creator_bps
    return FeeRates(rates.lp_bps, rates.protocol_bps, creator if state.has_coin_creator else 0)


def _fees(amount: int, rates: FeeRates) -> tuple[int, int, int]:
    return (
        fee_amount(amount, rates.lp_bps),
        fee_amount(amount, rates.protocol_bps),
        fee_amount(amount, rates.creator_bps),
    )


def _buyback(state: PoolState, protocol_fee: int, buyback_bps: int) -> int:
    return 0 if state.is_mayhem_mode else protocol_fee * buyback_bps // BPS_DENOMINATOR


def _after(
    state: PoolState,
    *,
    quote_delta_effective: int,
    base_delta: int,
    variant: Variant,
    protocol_fee: int,
    creator_fee: int,
    buyback: int,
) -> PoolState:
    """New state: effective reserves move by the same amount in v1 and v2.

    v2 keeps ``protocol_fee - buyback + creator_fee`` in the vault and lowers
    ``virtual_quote`` by the same amount, so the effective reserves do not count it.
    """
    kept_protocol, kept_creator = (
        (protocol_fee - buyback, creator_fee) if variant == "v2" else (0, 0)
    )
    kept = kept_protocol + kept_creator
    return replace(
        state,
        quote_vault=state.quote_vault + quote_delta_effective + kept,
        base_vault=state.base_vault + base_delta,
        virtual_quote=state.virtual_quote - kept,
        protocol_fees=state.protocol_fees + kept_protocol,
        creator_fees=state.creator_fees + kept_creator,
    )


def buy_exact_quote_in(
    state: PoolState,
    quote_in: int,
    schedule: FeeSchedule,
    *,
    variant: Variant = "v2",
    buyback_bps: int = DEFAULT_BUYBACK_BPS,
) -> SwapResult:
    """Spend exactly ``quote_in`` lamports, fees included (``buy_exact_quote_in[_v2]``).

    net = floor(quote_in * 10_000 / (10_000 + total_bps)); fees are ceil'd on that net and,
    if net + fees exceeds the budget, net is shaved by the excess (fees unchanged).
    base_out = floor(base_vault * (net - 1) / (effective_quote + net - 1)).
    Source: SDK ``exactQuoteInFees`` and ``buyQuoteInput``; on-chain events agree.
    """
    _require_amount("quote_in", quote_in)
    _check(state, variant)
    rates = _rates(state, schedule)
    net = quote_in * BPS_DENOMINATOR // (BPS_DENOMINATOR + rates.total_bps)
    if net <= 0:
        raise SwapError("the budget does not cover the fees")
    lp, protocol, creator = _fees(net, rates)
    excess = net + lp + protocol + creator - quote_in
    if excess > 0:
        net -= excess
    if net <= 1:
        raise SwapError("the budget does not cover the fees")
    base_out = state.base_vault * (net - 1) // (state.effective_quote + net - 1)
    if base_out <= 0:
        raise SwapError("the budget buys no tokens")
    buyback = _buyback(state, protocol, buyback_bps)
    after = _after(
        state,
        quote_delta_effective=net + lp,
        base_delta=-base_out,
        variant=variant,
        protocol_fee=protocol,
        creator_fee=creator,
        buyback=buyback,
    )
    return SwapResult(
        "buy",
        net + lp + protocol + creator,
        base_out,
        lp,
        protocol,
        creator,
        after,
        quote_swapped=net,
        buyback_fee=buyback,
        rates=rates,
    )


def buy_exact_base_out(
    state: PoolState,
    base_out: int,
    schedule: FeeSchedule,
    *,
    variant: Variant = "v2",
    buyback_bps: int = DEFAULT_BUYBACK_BPS,
) -> SwapResult:
    """Buy exactly ``base_out`` tokens (``buy`` / ``buy_v2``).

    quote_in = ceil(effective_quote * base_out / (base_vault - base_out)); the user pays
    quote_in plus the three fees, each ceil'd on quote_in. Source: SDK ``buyBaseInput``.
    """
    _require_amount("base_out", base_out)
    _check(state, variant)
    if base_out >= state.base_vault:
        raise SwapError("cannot buy the whole base reserve")
    rates = _rates(state, schedule)
    quote_in = -(-(state.effective_quote * base_out) // (state.base_vault - base_out))
    lp, protocol, creator = _fees(quote_in, rates)
    buyback = _buyback(state, protocol, buyback_bps)
    after = _after(
        state,
        quote_delta_effective=quote_in + lp,
        base_delta=-base_out,
        variant=variant,
        protocol_fee=protocol,
        creator_fee=creator,
        buyback=buyback,
    )
    return SwapResult(
        "buy",
        quote_in + lp + protocol + creator,
        base_out,
        lp,
        protocol,
        creator,
        after,
        quote_swapped=quote_in,
        buyback_fee=buyback,
        rates=rates,
    )


def sell_exact_base_in(
    state: PoolState,
    base_in: int,
    schedule: FeeSchedule,
    *,
    variant: Variant = "v2",
    buyback_bps: int = DEFAULT_BUYBACK_BPS,
) -> SwapResult:
    """Sell exactly ``base_in`` tokens (``sell`` / ``sell_v2``).

    quote_out = floor(effective_quote * base_in / (base_vault + base_in)); fees are ceil'd
    on quote_out and the user receives quote_out minus the three fees. ``quote_out - lp_fee``
    leaves the reserves and must be covered by the real quote balance (vault minus the fees
    kept by v2 trades). Source: SDK ``sellBaseInput`` and ``sellAmounts``.
    """
    _require_amount("base_in", base_in)
    _check(state, variant)
    rates = _rates(state, schedule)
    quote_out = state.effective_quote * base_in // (state.base_vault + base_in)
    lp, protocol, creator = _fees(quote_out, rates)
    leaving = quote_out - lp
    if leaving > state.real_quote:
        raise SwapError("the pool's real quote balance cannot cover this sell")
    user = leaving - protocol - creator
    if user < 0:
        raise SwapError("fees exceed the sell output")
    buyback = _buyback(state, protocol, buyback_bps)
    after = _after(
        state,
        quote_delta_effective=-leaving,
        base_delta=base_in,
        variant=variant,
        protocol_fee=protocol,
        creator_fee=creator,
        buyback=buyback,
    )
    return SwapResult(
        "sell",
        user,
        base_in,
        lp,
        protocol,
        creator,
        after,
        quote_swapped=quote_out,
        buyback_fee=buyback,
        rates=rates,
    )
