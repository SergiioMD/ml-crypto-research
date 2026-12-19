"""Causal book features and executable quotes; raw prices remain unmodified."""

import numpy as np
import pandas as pd


def order_flow_imbalance(bid, ask, bid_size, ask_size):
    """Cont et al. (2011), best-quote event imbalance, equation (1)."""
    bid, ask, bq, aq = [np.asarray(v, dtype=float) for v in (bid, ask, bid_size, ask_size)]
    result = np.zeros(len(bid))
    result[1:] = (
        (bid[1:] >= bid[:-1]) * bq[1:]
        - (bid[1:] <= bid[:-1]) * bq[:-1]
        - (ask[1:] <= ask[:-1]) * aq[1:]
        + (ask[1:] >= ask[:-1]) * aq[:-1]
    )
    return result


def fractionally_difference(series, d=0.4, cutoff=0.001):
    weights = [1.0]
    for k in range(1, 10000):
        value = -weights[-1] * (d - k + 1) / k
        if abs(value) < cutoff:
            break
        weights.append(value)
    x = np.asarray(series, dtype=float)
    result = np.convolve(x, weights, mode="full")[: len(x)]
    result[: len(weights) - 1] = np.nan
    return pd.Series(result, index=series.index)


def prepare_quotes(raw):
    """Observed quotes just before each second; fills first seen >= second+1s.

    fill_* columns are future execution data and MUST NEVER enter the model.
    No order is assumed filled at a stale quote preceding its submission.
    """
    raw = raw.sort_values("timestamp", kind="stable").reset_index(drop=True)
    ts = raw.timestamp.to_numpy(dtype=float)
    bid, ask = raw.bid_p_0.to_numpy(), raw.ask_p_0.to_numpy()
    if (
        raw.empty
        or raw.timestamp.dtype == np.float32
        or not np.isfinite(ts).all()
        or not np.isfinite(bid).all()
        or not np.isfinite(ask).all()
        or (bid <= 0).any()
        or (ask < bid).any()
    ):
        raise ValueError("Invalid raw quote data or timestamp precision")
    grid = np.arange((int(ts[0]) // 1000 + 1) * 1000, int(ts[-1]) // 1000 * 1000 + 1, 1000)
    observed = np.searchsorted(ts, grid, side="left") - 1
    filled = np.searchsorted(ts, grid + 1000, side="left")
    exists = filled < len(ts)
    bounded = np.minimum(filled, len(ts) - 1)
    execution = pd.DataFrame(
        {
            "bid": bid[observed],
            "ask": ask[observed],
            "source_timestamp": ts[observed],
            "fill_bid": np.where(exists, bid[bounded], np.nan),
            "fill_ask": np.where(exists, ask[bounded], np.nan),
            "fill_timestamp": np.where(exists, ts[bounded], np.nan),
        },
        index=grid,
    )
    execution.index.name = "timestamp"
    execution["quote_ok"] = (grid - ts[observed]) <= 5000
    execution["mid"] = (execution.bid + execution.ask) / 2
    # Complete book snapshots at 5s boundaries; same past-only lookup.
    positions = np.flatnonzero(grid % 5000 == 0)
    snapshots = raw.iloc[observed[positions]].copy()
    snapshots.index = grid[positions]
    ofi = order_flow_imbalance(bid, ask, raw.bid_s_0, raw.ask_s_0)
    # An event exactly at a boundary belongs to the following completed bucket.
    buckets = (np.floor(ts / 5000).astype(np.int64) + 1) * 5000
    activity = pd.DataFrame({"bucket": buckets, "ofi": ofi, "updates": 1}).groupby("bucket").sum()
    bars = execution.iloc[positions][["bid", "ask", "mid", "quote_ok"]].copy()
    bars["ofi"] = activity.ofi.reindex(bars.index, fill_value=0)
    bars["updates"] = activity.updates.reindex(bars.index, fill_value=0)
    for levels in (1, 5):
        b = snapshots[[f"bid_s_{i}" for i in range(levels)]].sum(axis=1)
        a = snapshots[[f"ask_s_{i}" for i in range(levels)]].sum(axis=1)
        if (b <= 0).any() or (a <= 0).any() or not np.isfinite(b + a).all():
            raise ValueError("Invalid depth")
        bars[f"depth_{levels}"] = b + a
        bars[f"imbalance_{levels}"] = (b - a) / (b + a)
    bars["bid_concentration"] = snapshots.bid_s_0 / snapshots[[f"bid_s_{i}" for i in range(5)]].sum(
        axis=1
    )
    bars["ask_concentration"] = snapshots.ask_s_0 / snapshots[[f"ask_s_{i}" for i in range(5)]].sum(
        axis=1
    )
    bars["book_slope_bps"] = (
        ((snapshots.ask_p_4 - snapshots.ask_p_0) + (snapshots.bid_p_0 - snapshots.bid_p_4))
        / bars.mid
        * 10000
    )
    quality = dict(
        rows=len(raw),
        duplicate_timestamps=int(pd.Series(ts).duplicated().sum()),
        seconds=len(execution),
        stale_observations=int((~execution.quote_ok).sum()),
        first_timestamp=float(ts[0]),
        last_timestamp=float(ts[-1]),
        note="Trade identifiers and reception timestamps absent; trade-volume bars and latency certification deferred.",
    )
    return bars, execution, quality


def features(bars):
    x = pd.DataFrame(index=bars.index)
    logprice = np.log(bars.mid)
    returns = logprice.diff() * 10000
    x["spread_bps"] = (bars.ask - bars.bid) / bars.mid * 10000
    for key in [
        "imbalance_1",
        "imbalance_5",
        "bid_concentration",
        "ask_concentration",
        "book_slope_bps",
    ]:
        x[key] = bars[key]
    x["depth_log"] = np.log1p(bars.depth_5)
    x["depth_change_60"] = np.log(bars.depth_5).diff(12)
    x["depth_ratio"] = bars.depth_1 / bars.depth_5
    x["book_microprice_bps"] = x.spread_bps * bars.imbalance_1 / 2
    for seconds in (15, 60, 300, 900):
        n = seconds // 5
        x[f"return_{seconds}"] = logprice.diff(n) * 10000
        sigma = returns.rolling(n, min_periods=n).std(ddof=0)
        x[f"vol_{seconds}"] = sigma * np.sqrt(n)
        x[f"ofi_{seconds}"] = (
            bars.ofi.rolling(n, min_periods=n).sum() / bars.depth_1.rolling(n, min_periods=n).mean()
        )
        x[f"imbalance_{seconds}"] = bars.imbalance_5.rolling(n, min_periods=n).mean()
        x[f"efficiency_{seconds}"] = x[f"return_{seconds}"].abs() / returns.abs().rolling(
            n, min_periods=n
        ).sum().replace(0, np.nan)
    history = logprice.shift(1).rolling(60, min_periods=60)
    x["deviation_z"] = (logprice - history.mean()) / history.std(ddof=0).replace(0, np.nan)
    x["distance_high_bps"] = (
        logprice - logprice.shift(1).rolling(120, min_periods=120).max()
    ) * 10000
    x["distance_low_bps"] = (
        logprice - logprice.shift(1).rolling(120, min_periods=120).min()
    ) * 10000
    x["vol_ratio"] = x.vol_60 / (x.vol_300 / np.sqrt(5)).replace(0, np.nan)
    positive = returns.gt(0).rolling(60, min_periods=60).mean().clip(1e-9, 1 - 1e-9)
    x["sign_entropy"] = -(positive * np.log2(positive) + (1 - positive) * np.log2(1 - positive))
    x["activity_ratio"] = bars.updates.rolling(12, min_periods=12).mean() / bars.updates.shift(
        1
    ).rolling(180, min_periods=180).mean().replace(0, np.nan)
    x["fracdiff_logprice"] = fractionally_difference(logprice) * 10000
    valid = bars.quote_ok.rolling(181, min_periods=181).min().eq(1)
    x = x.replace([np.inf, -np.inf], np.nan)
    # Zero movement/variance has a defined neutral value, after the explicit warmup.
    x.loc[valid] = x.loc[valid].fillna(0)
    x.loc[~valid] = np.nan
    return x


def cusum_events(bars, x, min_spacing_seconds=30):
    changes = np.log(bars.mid).diff().to_numpy() * 10000
    threshold = np.maximum(3.0, x.vol_300.to_numpy() / np.sqrt(5) * 0.5)
    valid = np.isfinite(x.to_numpy()).all(axis=1)
    positive = negative = 0.0
    last = -(10**15)
    selected = []
    for i in range(1, len(bars)):
        if not valid[i]:
            positive = negative = 0.0
            continue
        positive = max(0.0, positive + changes[i])
        negative = min(0.0, negative + changes[i])
        if negative < -threshold[i] or positive > threshold[i]:
            if bars.index[i] - last >= min_spacing_seconds * 1000:
                selected.append(i)
                last = bars.index[i]
            positive = negative = 0.0
    return np.asarray(selected, dtype=int)


def primary_side(family, row):
    if family == "momentum":
        return int(np.sign(row["return_300"])) if row["efficiency_300"] >= 0.25 else 0
    if family == "reversion":
        return (
            -int(np.sign(row["deviation_z"]))
            if abs(row["deviation_z"]) >= 1.5 and row["efficiency_300"] <= 0.45
            else 0
        )
    if family == "breakout":
        return 1 if row["distance_high_bps"] > 0 else (-1 if row["distance_low_bps"] < 0 else 0)
    if family == "absorption":
        return (
            -int(np.sign(row["ofi_60"]))
            if abs(row["ofi_60"]) >= 0.5 and abs(row["return_60"]) < 0.5 * row["vol_60"]
            else 0
        )
    raise ValueError(f"Unknown family {family}")
