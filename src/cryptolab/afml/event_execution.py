"""One execution definition shared by triple-barrier labels and portfolio scoring."""

import numpy as np
import pandas as pd

FEE = 0.0004
SLIPPAGE = 0.0001


def fill_price(bid, ask, side, enter, slippage=SLIPPAGE):
    buy = (side == 1) if enter else (side == -1)
    return ask * (1 + slippage) if buy else bid * (1 - slippage)


def net_return(entry, exit, side, fee=FEE):
    return side * (exit / entry - 1) - fee * (1 + exit / entry)


def triple_barrier(execution, decision, side, horizon, tp_bps, sl_bps):
    """Observe barrier at t, then fill at first recorded quote >= t+1 second.

    Barriers are net of spread, slippage and both fees. Stops can be overshot;
    neither stops nor profit targets are assumed filled at the exact barrier.
    """
    if side not in (-1, 1) or horizon < 1 or min(tp_bps, sl_bps) <= 0:
        raise ValueError("Invalid barrier specification")
    times = execution.index.to_numpy()
    start = int(np.searchsorted(times, decision))
    end = int(np.searchsorted(times, decision + horizon * 1000))
    if start >= len(times) or times[start] != decision or end >= len(times):
        return None
    first = execution.iloc[start]
    if not first.quote_ok or not np.isfinite(first.fill_timestamp):
        return None
    # Fixed entry expiry: cancel if no observed execution quote within 2s of submission.
    if first.fill_timestamp > decision + 3000:
        return None
    entry = fill_price(first.fill_bid, first.fill_ask, side, True)
    window = execution.iloc[start + 1 : end + 1]
    exit_marks = fill_price(window.bid.to_numpy(), window.ask.to_numpy(), side, False)
    marks = net_return(entry, exit_marks, side) * 10000
    valid = window.quote_ok.to_numpy() & (
        window.source_timestamp.to_numpy() >= first.fill_timestamp
    )
    touched = np.flatnonzero(valid & ((marks >= tp_bps) | (marks <= -sl_bps)))
    exit_index = end if not len(touched) else start + 1 + int(touched[0])
    reason = "time" if not len(touched) else ("profit" if marks[touched[0]] >= tp_bps else "stop")
    last = execution.iloc[exit_index]
    if not np.isfinite(last.fill_timestamp):
        return None
    exit = fill_price(last.fill_bid, last.fill_ask, side, False)
    value = net_return(entry, exit, side)
    stress_entry = fill_price(first.fill_bid, first.fill_ask, side, True, SLIPPAGE * 1.5)
    stress_exit = fill_price(last.fill_bid, last.fill_ask, side, False, SLIPPAGE * 1.5)
    return dict(
        decision_ms=int(decision),
        entry_ms=float(first.fill_timestamp),
        exit_ms=float(last.fill_timestamp),
        entry_price=float(entry),
        exit_price=float(exit),
        entry_mid=float((first.fill_bid + first.fill_ask) / 2),
        exit_mid=float((last.fill_bid + last.fill_ask) / 2),
        net_return=float(value),
        stress_net_return=float(net_return(stress_entry, stress_exit, side, FEE * 1.5)),
        stress_entry_price=float(stress_entry),
        stress_exit_price=float(stress_exit),
        side=side,
        target=int(value > 0),
        exit_reason=reason,
        tp_bps=float(tp_bps),
        sl_bps=float(sl_bps),
        horizon=horizon,
    )


def uniqueness_weights(events):
    """Average 1/concurrency over each closed label interval, on a 1s clock."""
    if events.empty:
        return np.empty(0)
    base = int(events.decision_ms.min() // 1000)
    start = (events.decision_ms.to_numpy() // 1000 - base).astype(int)
    end = (np.ceil(events.exit_ms.to_numpy() / 1000) - base).astype(int)
    differences = np.zeros(end.max() + 2)
    np.add.at(differences, start, 1)
    np.add.at(differences, end + 1, -1)
    concurrency = np.cumsum(differences)
    inverse = np.divide(1.0, concurrency, out=np.zeros_like(concurrency), where=concurrency > 0)
    cumulative = np.r_[0.0, np.cumsum(inverse)]
    return (cumulative[end + 1] - cumulative[start]) / (end - start + 1)


def purged_training(events, validation_start_ms, gap_seconds=60):
    """Forward-only fold: remove outcomes not fully known before the gap.

    This is a purge plus a pre-validation gap, not a claim to implement CPCV or
    a post-test embargo. With forward-only training there is no later train fold.
    """
    cutoff = validation_start_ms - gap_seconds * 1000
    return events.loc[(events.decision_ms < cutoff) & (events.exit_ms < cutoff)].copy()


def evaluate(
    events,
    execution,
    scores=None,
    threshold=0.0,
    capital=10000.0,
    fraction=0.1,
    cooldown=60,
    stress=False,
):
    """Portfolio with at most one position. No future label chooses an entry."""
    if scores is None:
        scores = np.ones(len(events))
    if len(scores) != len(events):
        raise ValueError("Scores must align with events")
    times = execution.index.to_numpy()
    equity = np.full(len(times), capital, dtype=float)
    position = np.zeros(len(times), dtype=np.int8)
    cash = float(capital)
    last_exit = -np.inf
    filled_to = 0
    records = []
    fee = FEE * (1.5 if stress else 1)
    slip = SLIPPAGE * (1.5 if stress else 1)
    for row, score in zip(events.to_dict("records"), scores):
        if (
            not np.isfinite(score)
            or score < threshold
            or row["decision_ms"] <= last_exit + cooldown * 1000
        ):
            continue
        entry = row["stress_entry_price"] if stress else row["entry_price"]
        exit = row["stress_exit_price"] if stress else row["exit_price"]
        r = row["stress_net_return"] if stress else row["net_return"]
        quantity = cash * fraction / (entry * (1 + fee))
        pnl = quantity * entry * r
        costs = quantity * (fee * (entry + exit))
        gross_mid = row["side"] * quantity * (row["exit_mid"] - row["entry_mid"])
        total_costs = gross_mid - pnl
        start = int(np.searchsorted(times, row["entry_ms"]))
        end = min(int(np.searchsorted(times, row["exit_ms"])), len(times) - 1)
        equity[filled_to:start] = cash
        if end > start:
            segment = execution.iloc[start:end]
            marks = fill_price(
                segment.bid.to_numpy(), segment.ask.to_numpy(), row["side"], False, slip
            )
            equity[start:end] = cash + quantity * entry * net_return(entry, marks, row["side"], fee)
            position[start:end] = row["side"]
        cash += pnl
        if cash <= 0 or (equity[start:end] <= 0).any():
            raise ValueError("Capital exhausted")
        equity[end] = cash
        filled_to = end
        last_exit = row["exit_ms"]
        records.append(
            dict(
                **row, score=float(score), Quantity=quantity, PnL=pnl, Costs=total_costs, Fees=costs
            )
        )
    equity[filled_to:] = cash
    ledger = pd.DataFrame(records)
    pnls = ledger.PnL.to_numpy() if len(ledger) else np.empty(0)
    assert np.isclose(cash - capital, pnls.sum(), rtol=1e-9, atol=1e-7)
    peak = np.maximum.accumulate(np.r_[capital, equity])
    metrics = dict(
        net_pnl=float(cash - capital),
        roi_pct=float((cash / capital - 1) * 100),
        trades=len(ledger),
        win_rate=float(np.mean(pnls > 0)) if len(pnls) else None,
        profit_factor=float(pnls[pnls > 0].sum() / -pnls[pnls < 0].sum())
        if (pnls < 0).any()
        else None,
        max_drawdown_pct=float(np.min(np.r_[capital, equity] / peak - 1) * 100),
        costs=float(ledger.Costs.sum()) if len(ledger) else 0.0,
        final_equity=cash,
    )
    return dict(metrics=metrics, ledger=ledger, equity=equity, position=position)
