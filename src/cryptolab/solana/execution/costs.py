"""Network costs of a simulated Solana transaction. All amounts are integer lamports."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction


@dataclass(frozen=True)
class NetworkCosts:
    """Costs paid to the network, independent of what the swap does.

    The signature and priority fees are charged for every transaction that lands in a block,
    including one whose swap reverts. The tip is only paid when the transaction succeeds.
    The token account rent is locked (not spent) when the buyer's token account is opened.
    """

    signature_fee: int = 5_000  # lamports per transaction that lands in a block
    priority_fee: int = 100_000  # lamports per transaction that lands in a block
    tip: int = 0  # lamports, only if the transaction succeeds
    token_account_rent: int = 1_574_800  # lamports locked when the token account is opened
    rent_recovered: bool = True  # recovered when the account is closed by a full sell

    def __post_init__(self) -> None:
        for name in ("signature_fee", "priority_fee", "tip", "token_account_rent"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative")

    def landed_success(self) -> int:
        """Lamports paid by a transaction that lands and succeeds."""
        return self.signature_fee + self.priority_fee + self.tip

    def landed_reverted(self) -> int:
        """Lamports paid by a transaction that lands but reverts (no tip)."""
        return self.signature_fee + self.priority_fee

    def scaled(self, factor: Fraction) -> NetworkCosts:
        """Scale the priority fee and the tip by ``factor``, rounding up.

        The signature fee is fixed by the protocol and the rent by the account size, so
        neither scales.
        """
        factor = Fraction(factor)
        if factor < 0:
            raise ValueError("factor cannot be negative")
        return replace(
            self,
            priority_fee=-(-(self.priority_fee * factor.numerator) // factor.denominator),
            tip=-(-(self.tip * factor.numerator) // factor.denominator),
        )
