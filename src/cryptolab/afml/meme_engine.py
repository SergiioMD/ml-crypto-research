"""Causal sector/funding hypotheses and a single shared spot research account."""

from pathlib import Path

import numpy as np
import pandas as pd

from cryptolab.afml.candle_engine import (
    candle_features,
    candle_outcome,
    load_months,
    net_long,
    sample_events,
)
from cryptolab.afml.meme_config import COSTS, FAMILIES, FUTURES, HORIZONS, SYMBOLS


def funding_features(times, funding):
    history = funding.sort_values("calc_time").copy()
    if history.calc_time.duplicated().any():
        raise ValueError("Duplicate funding settlements")
    history["available_ms"] = history.calc_time + 300000
    history["funding_8h_bps"] = (
        history.last_funding_rate * 8 / history.funding_interval_hours * 10000
    )
    past = history.funding_8h_bps.shift(1).rolling(72, min_periods=12)
    history["funding_z"] = (history.funding_8h_bps - past.mean()) / past.std(ddof=0).replace(
        0, np.nan
    )
    history["funding_change_bps"] = history.funding_8h_bps.diff()
    columns = [
        "available_ms",
        "calc_time",
        "funding_8h_bps",
        "funding_z",
        "funding_change_bps",
        "funding_interval_hours",
    ]
    merged = pd.merge_asof(
        pd.DataFrame({"decision_ms": np.asarray(times, dtype=np.int64) + 300000}),
        history[columns],
        left_on="decision_ms",
        right_on="available_ms",
        direction="backward",
        tolerance=12 * 3600000,
    )
    age = (merged.decision_ms - merged.calc_time) / 3600000
    output = merged[
        ["funding_8h_bps", "funding_z", "funding_change_bps", "funding_interval_hours"]
    ].copy()
    output["funding_age_hours"] = age
    output["funding_known"] = merged.calc_time.notna().astype(float)
    # Missing metadata is explicit, never an invented zero rate presented as known.
    output = output.replace([np.inf, -np.inf], np.nan).fillna(0)
    output.index = times
    return output


def load_universe(months):
    bars = {s: load_months(Path("data/public_klines") / s / "5m", months) for s in SYMBOLS}
    btc = load_months(Path("data/public_klines/BTCUSDT/5m"), months)
    for frame in bars.values():
        if not frame.index.equals(btc.index):
            raise ValueError("Asset grids do not align; inspect archive coverage")
    funding = {
        s: pd.concat(
            [
                pd.read_parquet(Path("data/public_funding") / FUTURES[s] / f"{m}.parquet")
                for m in months
            ],
            ignore_index=True,
        )
        for s in SYMBOLS
    }
    return bars, btc, funding


def feature_panel(bars, btc, funding):
    base = {
        s: candle_features(frame).drop(columns="fracdiff_logprice") for s, frame in bars.items()
    }
    day = pd.DataFrame({s: x.ret_288 for s, x in base.items()})
    complete = day.notna().all(axis=1)
    rank = day.rank(axis=1, method="min", pct=True).where(complete)
    breadth = day.gt(0).mean(axis=1).where(complete)
    sector = day.mean(axis=1).where(complete)
    btc_log = np.log(btc.close)
    btc_day = btc_log.diff(288) * 10000
    btc_four = btc_log.diff(48) * 10000
    features = {}
    for symbol, x in base.items():
        x = x.copy()
        x["sector_rank"] = rank[symbol]
        x["sector_breadth"] = breadth
        x["sector_return"] = sector
        x["relative_btc_day"] = x.ret_288 - btc_day
        x["relative_btc_four_hours"] = x.ret_48 - btc_four
        x["btc_day_return"] = btc_day
        x["day_quote_volume"] = bars[symbol].quote_volume.rolling(288, min_periods=288).sum()
        x["bar_quote_volume"] = bars[symbol].quote_volume
        alt = funding_features(x.index, funding[symbol])
        features[symbol] = x.join(alt)
    market = [c for c in x.columns if c not in ("day_quote_volume", "bar_quote_volume")] + [
        "risk_bps"
    ]
    alternative = market + list(alt.columns)
    return features, dict(market=market, funding=alternative)


def signal(family, row):
    if row.day_quote_volume < 1e6 or row.bar_quote_volume < 10000:
        return False
    if family == "sector_rotation":
        return (
            row.ret_288 > 0
            and row.relative_btc_day > 0
            and row.sector_rank >= 0.75
            and row.sector_breadth >= 0.5
        )
    if family == "panic_rebound":
        return (
            row.ret_12 < -1.5 * row.vol_12
            and row.volume_ratio > 2
            and row.close_location > 0.6
            and row.flow_1 > 0
        )
    if family == "negative_funding_rebound":
        return (
            row.funding_known == 1 and row.funding_8h_bps < -1 and row.ret_12 > 0 and row.flow_1 > 0
        )
    raise ValueError("Unknown meme hypothesis")


def make_groups(bars, btc, funding, families=FAMILIES, horizons=HORIZONS):
    features, schemas = feature_panel(bars, btc, funding)
    groups = {f"{family}_{h}": [] for family in families for h in horizons}
    market_columns = [c for c in schemas["market"] if c != "risk_bps"]
    for symbol, x in features.items():
        # Sampling must not depend on whether derivative metadata is available.
        positions = sample_events(bars[symbol], x[market_columns])
        for i in positions:
            row = x.iloc[i]
            for family in families:
                if not signal(family, row):
                    continue
                for h in horizons:
                    risk = max(50.0, float(row.vol_288) * np.sqrt(h / 288))
                    outcome = candle_outcome(bars[symbol], int(i), h, risk, COSTS)
                    if outcome is None:
                        continue
                    outcome.update(row.to_dict())
                    outcome.update(
                        symbol=symbol,
                        primary_score=float(row.relative_btc_day / max(row.vol_288, 1.0)),
                    )
                    groups[f"{family}_{h}"].append(outcome)
    keys = list(
        dict.fromkeys(
            schemas["funding"]
            + [
                "day_quote_volume",
                "bar_quote_volume",
                "symbol",
                "primary_score",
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
    )
    return {
        key: pd.DataFrame(rows, columns=keys)
        .sort_values(["decision_ms", "symbol"])
        .reset_index(drop=True)
        for key, rows in groups.items()
    }, schemas


def metric_summary(values, times, ledger, capital):
    book = pd.DataFrame(ledger)
    pnl = book.pnl.to_numpy() if len(book) else np.empty(0)
    peak = np.maximum.accumulate(np.r_[capital, values])
    series = pd.Series(values, index=pd.to_datetime(times + 300000 - 1, unit="ms", utc=True))
    monthly = series.resample("ME").last()
    changes = monthly.diff()
    if len(changes):
        changes.iloc[0] = monthly.iloc[0] - capital
    return dict(
        net_pnl=float(values[-1] - capital),
        roi_pct=float((values[-1] / capital - 1) * 100),
        trades=len(book),
        final_equity=float(values[-1]),
        max_drawdown_quote=float(np.max(peak - np.r_[capital, values])),
        max_drawdown_pct=float(np.min(np.r_[capital, values] / peak - 1) * 100),
        profit_factor=float(pnl[pnl > 0].sum() / -pnl[pnl < 0].sum()) if (pnl < 0).any() else None,
        win_rate=float((pnl > 0).mean()) if len(pnl) else None,
        costs=float(book.costs.sum()) if len(book) else 0.0,
        monthly_pnl={t.strftime("%Y-%m"): float(v) for t, v in changes.items()},
        by_symbol={
            s: dict(
                trades=int((book.symbol == s).sum()),
                pnl=float(book.loc[book.symbol == s, "pnl"].sum()),
            )
            for s in sorted(book.symbol.unique())
        }
        if len(book)
        else {},
    )


def evaluate(
    events,
    bars,
    scores=None,
    threshold=15.0,
    start_ms=None,
    end_ms=None,
    capital=200.0,
    fraction=0.5,
    stress=False,
):
    if not (np.isfinite(capital) and capital > 0 and 0 < fraction <= 1):
        raise ValueError("Invalid portfolio capital/exposure")
    times = next(iter(bars.values())).index.to_numpy()
    if any(not np.array_equal(f.index.to_numpy(), times) for f in bars.values()):
        raise ValueError("Unaligned portfolio clocks")
    start = int(np.searchsorted(times, start_ms)) if start_ms is not None else 0
    end = int(np.searchsorted(times, end_ms)) if end_ms is not None else len(times)
    for col, expected in [
        ("fee_rate", COSTS.fee),
        ("slippage_rate", COSTS.slippage),
        ("half_spread_rate", COSTS.half_spread),
    ]:
        if len(events) and not np.isclose(events[col].to_numpy(dtype=float), expected).all():
            raise ValueError("Labels and execution costs differ")
    ordered = events.copy()
    if scores is None:
        ordered["score"] = ordered.primary_score
        ordered["accepted"] = True
    else:
        if len(scores) != len(events):
            raise ValueError("Misaligned model scores")
        ordered["score"] = scores
        ordered["accepted"] = np.isfinite(scores) & (np.asarray(scores) >= threshold)
    # Only ex-ante score chooses between simultaneous assets; no outcome ranking.
    ordered = ordered.sort_values(["decision_ms", "score", "symbol"], ascending=[True, False, True])
    fee = COSTS.fee * (1.5 if stress else 1)
    slip = COSTS.slippage * (1.5 if stress else 1) + COSTS.half_spread
    closes = {s: frame.close.ffill().to_numpy() for s, frame in bars.items()}
    curve = np.full(len(times), capital, dtype=float)
    cash = capital
    filled = start
    last_exit = -(10**12)
    ledger = []
    for row in ordered.to_dict("records"):
        i, j = int(row["entry_i"]), int(row["exit_i"])
        if not row["accepted"] or i < start or j >= end or row["decision_i"] <= last_exit + 6:
            continue
        entry = row["stress_entry_price"] if stress else row["entry_price"]
        ret = row["stress_net_return"] if stress else row["net_return"]
        budget = min(cash * fraction, float(row["bar_quote_volume"]) * 0.001)
        qty = budget / (entry * (1 + fee))
        pnl = qty * entry * ret
        curve[filled:i] = cash
        curve[i:j] = cash + qty * entry * net_long(
            entry, closes[row["symbol"]][i:j] * (1 - slip), fee
        )
        cash += pnl
        if cash <= 0 or np.any(curve[i:j] <= 0):
            raise ValueError("Portfolio equity exhausted")
        curve[j] = cash
        filled = j
        last_exit = j
        costs = qty * (row["exit_mid"] - row["entry_mid"]) - pnl
        ledger.append(dict(**row, quantity=qty, pnl=pnl, costs=costs, entry_budget=budget))
    curve[filled:] = cash
    assert np.isclose(cash - capital, sum(r["pnl"] for r in ledger), atol=1e-8)
    metrics = metric_summary(curve[start:end], times[start:end], ledger, capital)
    frame = pd.DataFrame(dict(timestamp=times[start:end] + 300000, equity=curve[start:end]))
    return dict(metrics=metrics, ledger=pd.DataFrame(ledger), equity=frame)
