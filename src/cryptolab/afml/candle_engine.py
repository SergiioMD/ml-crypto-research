"""Long-only spot hypotheses on official 5m candles, with delayed market fills."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cryptolab.afml.event_features import fractionally_difference

FEE = 0.0004
SLIP = 0.0001
HALF_SPREAD = 0.00005  # Assumption: candles do not contain executable bid/ask quotes.


@dataclass(frozen=True)
class CandleCosts:
    fee: float = FEE
    slippage: float = SLIP
    half_spread: float = HALF_SPREAD

    def __post_init__(self):
        if not all(
            np.isfinite(v) and 0 <= v < 0.1 for v in (self.fee, self.slippage, self.half_spread)
        ):
            raise ValueError("Invalid execution costs")


LEGACY_COSTS = CandleCosts()
RETAIL_COSTS = CandleCosts(fee=0.001)


def load_months(root, months):
    frames = [pd.read_parquet(root / f"{m}.parquet") for m in months]
    frame = pd.concat(frames, ignore_index=True).set_index("open_time").sort_index()
    if frame.index.duplicated().any():
        raise ValueError("Duplicate candle times")
    grid = np.arange(frame.index[0], frame.index[-1] + 1, 300000, dtype=np.int64)
    return frame.reindex(grid).rename_axis("open_time")


def candle_features(bars):
    x = pd.DataFrame(index=bars.index)
    price = np.log(bars.close)
    r = price.diff() * 10000
    for n in (1, 12, 48, 288, 2016):
        x[f"ret_{n}"] = price.diff(n) * 10000
    for n in (12, 48, 288):
        x[f"vol_{n}"] = r.rolling(n, min_periods=n).std(ddof=0) * np.sqrt(n)
        x[f"eff_{n}"] = x[f"ret_{n}"].abs() / r.abs().rolling(n, min_periods=n).sum().replace(
            0, np.nan
        )
        buy = bars.taker_buy_quote_volume.rolling(n, min_periods=n).sum()
        volume = bars.quote_volume.rolling(n, min_periods=n).sum()
        x[f"flow_{n}"] = 2 * buy / volume.replace(0, np.nan) - 1
    x["flow_1"] = 2 * bars.taker_buy_quote_volume / bars.quote_volume.replace(0, np.nan) - 1
    x["volume_ratio"] = bars.quote_volume / bars.quote_volume.shift(1).rolling(
        288, min_periods=288
    ).mean().replace(0, np.nan)
    x["trade_size_ratio"] = (bars.quote_volume / bars.trades.replace(0, np.nan)) / (
        bars.quote_volume.shift(1).rolling(288, min_periods=288).sum()
        / bars.trades.shift(1).rolling(288, min_periods=288).sum().replace(0, np.nan)
    )
    candle_range = (bars.high - bars.low).replace(0, np.nan)
    x["body"] = (bars.close - bars.open) / candle_range
    x["lower_wick"] = (bars[["open", "close"]].min(axis=1) - bars.low) / candle_range
    x["upper_wick"] = (bars.high - bars[["open", "close"]].max(axis=1)) / candle_range
    x["close_location"] = (bars.close - bars.low) / candle_range
    x["range_bps"] = np.log(bars.high / bars.low) * 10000
    history = price.shift(1).rolling(48, min_periods=48)
    x["deviation_z"] = (price - history.mean()) / history.std(ddof=0).replace(0, np.nan)
    x["breakout_high_bps"] = (
        price - np.log(bars.high).shift(1).rolling(288, min_periods=288).max()
    ) * 10000
    x["breakout_low_bps"] = (
        price - np.log(bars.low).shift(1).rolling(288, min_periods=288).min()
    ) * 10000
    x["vol_ratio"] = x.vol_12 / (x.vol_288 / np.sqrt(24)).replace(0, np.nan)
    x["flow_return_divergence"] = x.flow_12 * x.ret_12 / x.vol_12.replace(0, np.nan)
    p = r.gt(0).rolling(288, min_periods=288).mean().clip(1e-9, 1 - 1e-9)
    x["sign_entropy"] = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    x["fracdiff_logprice"] = fractionally_difference(price) * 10000
    valid = bars.close.notna().rolling(2017, min_periods=2017).min().eq(1)
    x = x.replace([np.inf, -np.inf], np.nan)
    x.loc[valid] = x.loc[valid].fillna(0)
    x.loc[~valid] = np.nan
    return x


def sample_events(bars, x):
    r = np.log(bars.close).diff().to_numpy() * 10000
    threshold = np.maximum(10.0, 0.5 * x.vol_12.to_numpy())
    valid = np.isfinite(x.to_numpy()).all(axis=1)
    plus = minus = 0.0
    last = -6
    events = []
    for i in range(1, len(bars)):
        if not valid[i]:
            plus = minus = 0.0
            continue
        plus = max(0.0, plus + r[i])
        minus = min(0.0, minus + r[i])
        if plus > threshold[i] or minus < -threshold[i]:
            if i - last >= 6:
                events.append(i)
                last = i
            plus = minus = 0.0
    return np.asarray(events, dtype=int)


def long_signal(family, row):
    if family == "trend":
        return row.ret_288 > 0 and row.ret_48 > 0 and row.eff_48 >= 0.20
    if family == "dip":
        return row.deviation_z < -1.5 and row.ret_2016 > 0
    if family == "breakout":
        return row.breakout_high_bps > 0 and row.flow_12 > 0
    if family == "absorption":
        return row.flow_12 < -0.10 and row.ret_12 >= 0
    raise ValueError("Unknown hypothesis")


def net_long(entry, exit, fee=FEE):
    return exit / entry - 1 - fee * (1 + exit / entry)


def candle_outcome(bars, i, horizon, risk_bps, costs=LEGACY_COSTS):
    """Signal at close i; skip one full bar and enter at open i+2.

    Profit/stop are monitored at completed closes (not inferred intrabar paths).
    A horizontal exit also skips a bar. The vertical exit is scheduled in advance.
    A missing entry bar cancels the order; a missing exit waits for the next open.
    """
    opens = bars.open.to_numpy()
    closes = bars.close.to_numpy()
    entry_i = i + 2
    deadline = entry_i + horizon
    if deadline >= len(bars) - 2 or not np.isfinite(opens[entry_i]):
        return None
    entry = opens[entry_i] * (1 + costs.slippage + costs.half_spread)
    marks = (
        net_long(
            entry,
            closes[entry_i : deadline - 1] * (1 - costs.slippage - costs.half_spread),
            costs.fee,
        )
        * 10000
    )
    crossed = np.flatnonzero(np.isfinite(marks) & ((marks >= 2 * risk_bps) | (marks <= -risk_bps)))
    requested = deadline if not len(crossed) else entry_i + int(crossed[0]) + 2
    exit_i = requested
    while exit_i < len(opens) and not np.isfinite(opens[exit_i]):
        exit_i += 1
    if exit_i == len(opens):
        return None
    exit = opens[exit_i] * (1 - costs.slippage - costs.half_spread)
    value = net_long(entry, exit, costs.fee)
    stress_entry = opens[entry_i] * (1 + costs.slippage * 1.5 + costs.half_spread)
    stress_exit = opens[exit_i] * (1 - costs.slippage * 1.5 - costs.half_spread)
    return dict(
        decision_i=i,
        entry_i=entry_i,
        exit_i=exit_i,
        decision_ms=int(bars.index[i] + 300000),
        entry_ms=int(bars.index[entry_i]),
        exit_ms=int(bars.index[exit_i]),
        entry_price=float(entry),
        exit_price=float(exit),
        entry_mid=float(opens[entry_i]),
        exit_mid=float(opens[exit_i]),
        net_return=float(value),
        stress_net_return=float(net_long(stress_entry, stress_exit, costs.fee * 1.5)),
        fee_rate=costs.fee,
        slippage_rate=costs.slippage,
        half_spread_rate=costs.half_spread,
        stress_entry_price=float(stress_entry),
        stress_exit_price=float(stress_exit),
        target=int(value > 0),
        risk_bps=float(risk_bps),
        exit_reason="time"
        if not len(crossed)
        else ("profit" if marks[crossed[0]] >= 2 * risk_bps else "stop"),
    )


def make_events(
    bars,
    families=("trend", "dip", "breakout", "absorption"),
    horizons=(48, 288),
    costs=LEGACY_COSTS,
):
    x = candle_features(bars)
    positions = sample_events(bars, x)
    schema = list(x.columns) + ["risk_bps"]
    groups = {}
    for family in families:
        candidates = [i for i in positions if long_signal(family, x.iloc[i])]
        for horizon in horizons:
            rows = []
            for i in candidates:
                risk = max(30.0, float(x.vol_288.iloc[i]) * np.sqrt(horizon / 288))
                outcome = candle_outcome(bars, i, horizon, risk, costs)
                if outcome is not None:
                    outcome.update(x.iloc[i].to_dict())
                    rows.append(outcome)
            groups[f"{family}_{horizon}"] = pd.DataFrame(
                rows,
                columns=list(
                    dict.fromkeys(
                        schema
                        + [
                            "decision_i",
                            "entry_i",
                            "exit_i",
                            "decision_ms",
                            "entry_ms",
                            "exit_ms",
                            "entry_price",
                            "exit_price",
                            "entry_mid",
                            "exit_mid",
                            "net_return",
                            "stress_net_return",
                            "stress_entry_price",
                            "stress_exit_price",
                            "target",
                            "exit_reason",
                            "fee_rate",
                            "slippage_rate",
                            "half_spread_rate",
                        ]
                    )
                ),
            )
    return groups, schema, len(positions)


def evaluate_candles(
    events,
    bars,
    scores=None,
    threshold=0.0,
    start_ms=None,
    end_ms=None,
    capital=10000.0,
    fraction=0.1,
    stress=False,
    costs=LEGACY_COSTS,
):
    if (
        not np.isfinite(capital)
        or capital <= 0
        or not np.isfinite(fraction)
        or not 0 < fraction <= 1
    ):
        raise ValueError("Capital/exposure must be positive; leverage is not supported")
    for column, expected in [
        ("fee_rate", costs.fee),
        ("slippage_rate", costs.slippage),
        ("half_spread_rate", costs.half_spread),
    ]:
        if (
            column in events
            and not np.isclose(events[column].to_numpy(dtype=float), expected).all()
        ):
            raise ValueError("Event labels and portfolio execution costs differ")
    if scores is None:
        scores = np.ones(len(events))
    if len(scores) != len(events):
        raise ValueError("Scores do not align")
    times = bars.index.to_numpy()
    start = int(np.searchsorted(times, start_ms)) if start_ms is not None else 0
    end = int(np.searchsorted(times, end_ms)) if end_ms is not None else len(bars)
    curve = np.full(len(bars), capital, dtype=float)
    positions = np.zeros(len(bars), dtype=np.int8)
    closes = bars.close.ffill().to_numpy()
    last_exit = -(10**12)
    filled = start
    cash = capital
    fee = costs.fee * (1.5 if stress else 1)
    slip = costs.slippage * (1.5 if stress else 1) + costs.half_spread
    ledger = []
    for row, score in zip(events.to_dict("records"), scores):
        i, j = int(row["entry_i"]), int(row["exit_i"])
        if (
            i < start
            or j >= end
            or row["decision_i"] <= last_exit + 6
            or not np.isfinite(score)
            or score < threshold
        ):
            continue
        entry = row["stress_entry_price"] if stress else row["entry_price"]
        r = row["stress_net_return"] if stress else row["net_return"]
        qty = cash * fraction / (entry * (1 + fee))
        pnl = qty * entry * r
        curve[filled:i] = cash
        curve[i:j] = cash + qty * entry * net_long(entry, closes[i:j] * (1 - slip), fee)
        positions[i:j] = 1
        cash += pnl
        if cash <= 0 or (curve[i:j] <= 0).any():
            raise ValueError("Equity exhausted")
        curve[j] = cash
        filled = j
        last_exit = j
        costs = qty * (row["exit_mid"] - row["entry_mid"]) - pnl
        ledger.append(dict(**row, score=float(score), quantity=qty, pnl=pnl, costs=costs))
    curve[filled:] = cash
    book = pd.DataFrame(ledger)
    pnl = book.pnl.to_numpy() if len(book) else np.empty(0)
    assert np.isclose(cash - capital, pnl.sum(), atol=1e-7)
    equity = curve[start:end]
    peak = np.maximum.accumulate(np.r_[capital, equity])
    metrics = dict(
        net_pnl=float(cash - capital),
        roi_pct=float((cash / capital - 1) * 100),
        trades=len(book),
        profit_factor=float(pnl[pnl > 0].sum() / -pnl[pnl < 0].sum()) if (pnl < 0).any() else None,
        win_rate=float(np.mean(pnl > 0)) if len(pnl) else None,
        max_drawdown_pct=float(np.min(np.r_[capital, equity] / peak - 1) * 100),
        costs=float(book.costs.sum()) if len(book) else 0.0,
        final_equity=float(cash),
    )
    frame = pd.DataFrame(
        {"timestamp": times[start:end] + 300000, "equity": equity, "position": positions[start:end]}
    )
    # Monthly changes in the same continuous portfolio, including open-trade marks.
    series = pd.Series(
        equity, index=pd.to_datetime(frame.timestamp.to_numpy() - 1, unit="ms", utc=True)
    )
    monthly = series.resample("ME").last()
    differences = monthly.diff()
    if len(differences):
        differences.iloc[0] = monthly.iloc[0] - capital
    metrics["monthly_pnl"] = {stamp.strftime("%Y-%m"): float(v) for stamp, v in differences.items()}
    return dict(metrics=metrics, ledger=book, equity=frame)
