"""PumpSwap fee schedule: market-cap tiers read from the Pump Fees ``fee_config`` account.

All amounts are integers: rates in basis points per side, thresholds in lamports of
market capitalisation. The tier rule and the rounding follow the official SDK
(``@pump-fun/pump-swap-sdk`` 2.2.0, ``calculateFeeTier`` and ``fee``), which mirror the
on-chain ``pump-fees-math::calculate_fee_tier`` and ``pump-amm`` fee helpers.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BPS_DENOMINATOR = 10_000
# Anchor discriminator of the Pump Fees ``FeeConfig`` account (idl/pump_fees.json).
FEE_CONFIG_DISCRIMINATOR = bytes([143, 52, 146, 187, 219, 123, 76, 155])
DEFAULT_SNAPSHOT = Path(__file__).resolve().parents[4] / "config" / "pumpswap_fee_schedule.json"


def fee_amount(amount: int, basis_points: int) -> int:
    """Fee on ``amount`` at ``basis_points``, rounded up (SDK ``fee`` = ceil_div)."""
    return -(-(amount * basis_points) // BPS_DENOMINATOR)


@dataclass(frozen=True)
class FeeRates:
    """Per-side rates in basis points, as the program charges them."""

    lp_bps: int
    protocol_bps: int
    creator_bps: int

    @property
    def total_bps(self) -> int:
        return self.lp_bps + self.protocol_bps + self.creator_bps


@dataclass(frozen=True)
class FeeTier:
    """Rates that apply from ``threshold`` lamports of market cap upwards."""

    threshold: int
    rates: FeeRates


class FeeSchedule:
    """Market-cap fee tiers for canonical (pump-migrated) pools quoted in SOL."""

    def __init__(self, tiers: Sequence[FeeTier], source: dict[str, Any] | None = None) -> None:
        if not tiers:
            raise ValueError("fee tiers cannot be empty")
        thresholds = [tier.threshold for tier in tiers]
        if thresholds != sorted(thresholds):
            raise ValueError("fee tiers must be sorted by threshold")
        self.tiers: tuple[FeeTier, ...] = tuple(tiers)
        self.source = dict(source or {})

    def rates_for(self, market_cap_lamports: int) -> FeeRates:
        """Rates of the highest tier whose threshold is <= the market cap (SDK rule).

        Below the first threshold the first tier applies.
        """
        for tier in reversed(self.tiers):
            if market_cap_lamports >= tier.threshold:
                return tier.rates
        return self.tiers[0].rates

    @classmethod
    def from_account_data(cls, data: bytes) -> FeeSchedule:
        """Decode the SOL ``fee_tiers`` of a raw ``FeeConfig`` account.

        Layout (Borsh): discriminator(8), bump u8, admin(32), flat_fees(3 x u64),
        fee_tiers vec<{threshold u128, lp u64, protocol u64, creator u64}>, then the
        stable tiers and the exotic flat fees, which SOL pools do not use.
        """
        if data[:8] != FEE_CONFIG_DISCRIMINATOR:
            raise ValueError("not a Pump Fees FeeConfig account")
        offset = 8 + 1 + 32 + 24
        count = int.from_bytes(data[offset : offset + 4], "little")
        offset += 4
        if count == 0 or len(data) < offset + count * 40:
            raise ValueError("FeeConfig account is truncated or has no tiers")
        tiers = []
        for _ in range(count):
            threshold = int.from_bytes(data[offset : offset + 16], "little")
            lp, protocol, creator = (
                int.from_bytes(data[offset + 16 + 8 * i : offset + 24 + 8 * i], "little")
                for i in range(3)
            )
            tiers.append(FeeTier(threshold, FeeRates(lp, protocol, creator)))
            offset += 40
        return cls(tiers)

    @classmethod
    def load_snapshot(cls, path: Path | None = None) -> FeeSchedule:
        """Read the versioned snapshot and check it against its embedded account data."""
        document = json.loads(Path(path or DEFAULT_SNAPSHOT).read_text(encoding="utf-8"))
        tiers = [
            FeeTier(
                int(row["market_cap_lamports_threshold"]),
                FeeRates(
                    int(row["lp_fee_bps"]),
                    int(row["protocol_fee_bps"]),
                    int(row["creator_fee_bps"]),
                ),
            )
            for row in document["fee_tiers"]
        ]
        source = document["source"]
        on_chain = cls.from_account_data(base64.b64decode(source["data_base64"]))
        if on_chain.tiers != tuple(tiers):
            raise ValueError("fee schedule snapshot does not match its account data")
        return cls(tiers, {key: value for key, value in source.items() if key != "data_base64"})
