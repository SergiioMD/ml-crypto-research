"""Small spot wallet replay: base-asset buy fees, lot steps, dust and cash.

Exchange filters are a current snapshot, not historical filter reconstruction.
Prices are still candle-based assumptions, and quotes are USDT, not euros.
"""

import math
from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MarketRules:
    step: Decimal
    minimum_quantity: Decimal
    maximum_quantity: Decimal
    minimum_notional: Decimal
    maximum_notional: Decimal
    average_minutes: int = 0

    @classmethod
    def from_symbol(cls, symbol):
        if symbol.get("status") != "TRADING" or "MARKET" not in symbol.get("orderTypes", []):
            raise ValueError("Symbol does not permit market trading")
        filters = symbol["filters"]
        quantities = [f for f in filters if f["filterType"] in ("LOT_SIZE", "MARKET_LOT_SIZE")]
        steps = [Decimal(f["stepSize"]) for f in quantities if Decimal(f["stepSize"]) > 0]
        if not steps:
            raise ValueError("Missing positive quantity step")
        scale = 10 ** max(max(0, -s.as_tuple().exponent) for s in steps)
        step = Decimal(math.lcm(*(int(s * scale) for s in steps))) / Decimal(scale)
        mins = []
        maxes = []
        minutes = []
        for f in filters:
            if f["filterType"] == "MIN_NOTIONAL" and f.get("applyToMarket", False):
                mins.append(Decimal(f["minNotional"]))
                minutes.append(int(f.get("avgPriceMins", 0)))
            if f["filterType"] == "NOTIONAL":
                if f.get("applyMinToMarket", False):
                    mins.append(Decimal(f["minNotional"]))
                if f.get("applyMaxToMarket", False):
                    maxes.append(Decimal(f["maxNotional"]))
                minutes.append(int(f.get("avgPriceMins", 0)))
        return cls(
            step,
            max(Decimal(f["minQty"]) for f in quantities),
            min(Decimal(f["maxQty"]) for f in quantities if Decimal(f["maxQty"]) > 0),
            max(mins, default=Decimal(0)),
            min(maxes, default=Decimal("Infinity")),
            max(minutes, default=0),
        )

    def floor_quantity(self, value):
        return (Decimal(str(value)) / self.step).to_integral_value(rounding=ROUND_FLOOR) * self.step

    def accepts(self, quantity, reference_price):
        q = Decimal(str(quantity))
        p = Decimal(str(reference_price))
        return (
            q.is_finite()
            and p.is_finite()
            and p > 0
            and self.minimum_quantity <= q <= self.maximum_quantity
            and q % self.step == 0
            and self.minimum_notional <= q * p <= self.maximum_notional
        )


def replay(
    ledger,
    bars,
    rules,
    initial=200.0,
    fraction=0.1,
    fee=0.001,
    loss_limit=45.0,
    start_ms=None,
    end_ms=None,
):
    """Replay fixed entry intents; a drawdown request can advance a scheduled exit.

    The drawdown amount is absolute quote currency, so its relative allowance
    shrinks as peak equity grows. A trigger locks new entries for this replay.
    It is not a guaranteed loss cap: fills lag, gaps occur, orders can be rejected.
    """
    if not (
        np.isfinite(initial)
        and initial > 0
        and 0 < fraction <= 1
        and 0 <= fee < 0.1
        and np.isfinite(loss_limit)
        and loss_limit > 0
    ):
        raise ValueError("Invalid wallet/risk parameters")
    times = bars.index.to_numpy()
    start = int(np.searchsorted(times, start_ms)) if start_ms is not None else 0
    end = int(np.searchsorted(times, end_ms)) if end_ms is not None else len(bars)
    closes = bars.close.ffill().to_numpy()
    # Closed-bar VWAP proxy for the exchange reference price. Never the future bar.
    n = max(1, int(np.ceil(rules.average_minutes / 5)))
    reference = (
        bars.quote_volume.shift(1).rolling(n, min_periods=n).sum()
        / bars.volume.shift(1).rolling(n, min_periods=n).sum().replace(0, np.nan)
    ).to_numpy()
    if rules.average_minutes == 0:
        reference = bars.close.shift(1).to_numpy()
    cash = Decimal(str(initial))
    base = Decimal(0)
    rate = Decimal(str(fee))
    equity = np.full(len(bars), initial, dtype=float)
    filled = start
    peak = initial
    locked = False
    last_exit = -1
    rows = []
    rejected = []
    for row in ledger.to_dict("records"):
        i, j = int(row["entry_i"]), int(row["exit_i"])
        if i < start or j >= end:
            continue
        if i <= last_exit:
            raise ValueError("Overlapping replay intents")
        equity[filled:i] = float(cash) + float(base) * closes[filled:i]
        if i > filled:
            peak = max(peak, float(np.max(equity[filled:i])))
        if locked:
            rejected.append(dict(entry_i=i, reason="drawdown_lock"))
            continue
        entry = Decimal(str(row["entry_price"]))
        qty = rules.floor_quantity(cash * Decimal(str(fraction)) / entry)
        if not np.isfinite(reference[i]) or not rules.accepts(qty, reference[i]):
            rejected.append(dict(entry_i=i, reason="entry_filters"))
            continue
        spend = qty * entry
        cash -= spend
        base_fee = qty * rate
        base += qty - base_fee
        if cash < 0:
            raise AssertionError("Wallet overspent its cash")
        slip = float(row.get("slippage_rate", 0.0001)) + float(row.get("half_spread_rate", 0.00005))
        marks = float(cash) + float(base) * closes[i:j] * (1 - slip) * (1 - fee)
        peaks = np.maximum.accumulate(np.r_[peak, marks])[1:]
        crossed = np.flatnonzero(peaks - marks >= loss_limit)
        exit_reason = "scheduled"
        if len(crossed):
            locked = True
            requested = min(j, i + int(crossed[0]) + 2)
            while requested < end and not np.isfinite(bars.open.iloc[requested]):
                requested += 1
            j = requested
            exit_reason = "drawdown_request"
        equity[i : min(j, end)] = float(cash) + float(base) * closes[i : min(j, end)] * (
            1 - slip
        ) * (1 - fee)
        peak = max(peak, float(np.max(equity[i : min(j, end)])))
        sell_qty = rules.floor_quantity(base)
        if j >= end or not np.isfinite(reference[j]) or not rules.accepts(sell_qty, reference[j]):
            rows.append(
                dict(
                    entry_i=i,
                    exit_i=None,
                    quantity_bought=float(qty),
                    quantity_sold=0.0,
                    cash_spent=float(spend),
                    sale_proceeds=0.0,
                    base_fee=float(base_fee),
                    quote_fee=0.0,
                    cash_after=float(cash),
                    base_after=float(base),
                    exit_reason="exit_rejected_inventory_held",
                )
            )
            rejected.append(dict(entry_i=i, reason="exit_filters_or_missing_quote"))
            # Retain the full inventory and stop further buys. Never invent a fill.
            locked = True
            filled = i
            break
        exit = Decimal(str(float(bars.open.iloc[j]) * (1 - slip)))
        gross = sell_qty * exit
        quote_fee = gross * rate
        proceeds = gross - quote_fee
        cash += proceeds
        base -= sell_qty
        rows.append(
            dict(
                entry_i=i,
                exit_i=j,
                quantity_bought=float(qty),
                quantity_sold=float(sell_qty),
                cash_spent=float(spend),
                sale_proceeds=float(proceeds),
                base_fee=float(base_fee),
                quote_fee=float(quote_fee),
                cash_after=float(cash),
                base_after=float(base),
                exit_reason=exit_reason,
            )
        )
        filled = j
        last_exit = j
        equity[j] = float(cash) + float(base) * closes[j]
        peak = max(peak, equity[j])
        if peak - equity[j] >= loss_limit:
            locked = True
    equity[filled:end] = float(cash) + float(base) * closes[filled:end]
    book = pd.DataFrame(rows)
    if len(book):
        assert np.isclose(initial - book.cash_spent.sum() + book.sale_proceeds.sum(), float(cash))
        assert np.isclose(
            book.quantity_bought.sum() - book.base_fee.sum() - book.quantity_sold.sum(), float(base)
        )
    values = equity[start:end]
    peaks = np.maximum.accumulate(np.r_[initial, values])
    final = float(values[-1])
    metrics = dict(
        initial=initial,
        fraction=fraction,
        fee=fee,
        loss_limit_quote=loss_limit,
        final_cash=float(cash),
        residual_base=float(base),
        residual_mark_value=float(base) * closes[end - 1],
        indicative_equity=final,
        net_marked_pnl=final - initial,
        cash_change=float(cash) - initial,
        roi_pct=(final / initial - 1) * 100,
        trades=len(book),
        completed_exits=sum(r["exit_i"] is not None for r in rows),
        rejected=len(rejected),
        entry_lock=locked,
        max_drawdown_quote=float(np.max(peaks - np.r_[initial, values])),
        max_drawdown_pct=float(np.min(np.r_[initial, values] / peaks - 1) * 100),
    )
    curve = pd.DataFrame({"timestamp": times[start:end] + 300000, "equity": values})
    return dict(metrics=metrics, ledger=book, rejections=pd.DataFrame(rejected), equity=curve)
