"""Temporal research baseline with raw quotes, cost gating and cash selection.

This is an offline experiment, not an order sender. It intentionally does not use
the legacy TCN, its targets, or its potentially noncausal feature parquets.
"""

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from cryptolab.microstructure.backtester import calculate_metrics

RAW_COLUMNS = ["timestamp", "bid_p_0", "ask_p_0", "bid_s_0", "ask_s_0"]
FEATURE_NAMES = [
    "imbalance",
    "spread_bps",
    "log_depth",
    "microprice_bps",
    "return_1",
    "return_5",
    "return_15",
    "return_60",
    "return_300",
    "vol_60",
    "vol_300",
    "imbalance_15",
    "imbalance_60",
]


@dataclass(frozen=True)
class Policy:
    fee_pct: float = 0.0004
    slippage_pct: float = 0.0001
    buffer_bps: float = 5.0
    position_fraction: float = 0.10
    session_loss_limit: float = 0.02
    max_trades: int = 10
    cooldown_seconds: int = 30
    max_quote_age_ms: int = 5000

    def __post_init__(self):
        values = [
            self.fee_pct,
            self.slippage_pct,
            self.buffer_bps,
            self.position_fraction,
            self.session_loss_limit,
        ]
        if not np.isfinite(values).all() or min(values[:3]) < 0:
            raise ValueError("Invalid cost or risk configuration")
        if not 0 < self.position_fraction <= 1 or not 0 < self.session_loss_limit < 1:
            raise ValueError("Exposure and loss budget must be fractions in (0,1] / (0,1)")
        if self.fee_pct >= 1 or self.slippage_pct >= 1:
            raise ValueError("Per-side costs must be below 100%")
        if self.max_trades < 1 or self.cooldown_seconds < 0 or self.max_quote_age_ms < 1:
            raise ValueError("Invalid trade limits")


DEFAULT_POLICY = Policy()


def second_bars(raw, max_quote_age_ms=5000):
    """Last *whole snapshot* before each right boundary, with no backward fill.

    At boundary t only observations timestamp < t are used. Stable sorting keeps
    the original ordering of snapshots sharing a timestamp. Prefix comparisons
    must compare completed boundaries, excluding the last unfinished second.
    """
    if raw.empty or not set(RAW_COLUMNS).issubset(raw):
        raise ValueError("Missing raw quote data")
    if raw["timestamp"].dtype == np.float32:
        raise ValueError("Raw timestamps must retain millisecond precision")
    values = raw[RAW_COLUMNS].to_numpy(dtype=float)
    if (
        not np.isfinite(values).all()
        or (values[:, 1] <= 0).any()
        or (values[:, 2] < values[:, 1]).any()
        or (values[:, 3:] < 0).any()
        or (values[:, 3:].sum(axis=1) <= 0).any()
    ):
        raise ValueError("Nonfinite, crossed, or invalid raw quotes")
    raw = raw[RAW_COLUMNS].sort_values("timestamp", kind="stable").copy()
    raw["boundary_ms"] = (np.floor(raw["timestamp"] / 1000).astype(np.int64) + 1) * 1000
    last = raw.drop_duplicates("boundary_ms", keep="last").set_index("boundary_ms")
    index = np.arange(last.index[0], last.index[-1] + 1, 1000, dtype=np.int64)
    bars = last.reindex(index).ffill()
    bars.index.name = "timestamp"
    bars = bars.rename(
        columns={
            "timestamp": "source_timestamp",
            "bid_p_0": "bid",
            "ask_p_0": "ask",
            "bid_s_0": "bid_size",
            "ask_s_0": "ask_size",
        }
    )
    bars["quote_ok"] = (
        bars.index.to_numpy() - bars.source_timestamp.to_numpy()
    ) <= max_quote_age_ms
    bars["mid"] = (bars.bid + bars.ask) / 2
    return bars


def causal_features(bars):
    """All rolling calculations end at the current completed boundary."""
    depth = bars.bid_size + bars.ask_size
    imbalance = (bars.bid_size - bars.ask_size) / depth
    micro = (bars.ask * bars.bid_size + bars.bid * bars.ask_size) / depth
    log_mid = np.log(bars.mid)
    ret = log_mid.diff() * 10000
    features = pd.DataFrame(index=bars.index)
    features["imbalance"] = imbalance
    features["spread_bps"] = (bars.ask - bars.bid) / bars.mid * 10000
    features["log_depth"] = np.log1p(depth)
    features["microprice_bps"] = (micro / bars.mid - 1) * 10000
    for seconds in (1, 5, 15, 60, 300):
        features[f"return_{seconds}"] = log_mid.diff(seconds) * 10000
    for seconds in (60, 300):
        features[f"vol_{seconds}"] = ret.rolling(seconds, min_periods=seconds).std(ddof=0)
    for seconds in (15, 60):
        features[f"imbalance_{seconds}"] = imbalance.rolling(seconds, min_periods=seconds).mean()
    # A gap invalidates the entire 5-minute lookback; no silent training on stale data.
    valid_history = bars.quote_ok.rolling(301, min_periods=301).min().eq(1)
    features.loc[~valid_history, :] = np.nan
    return features[FEATURE_NAMES]


def forward_targets(bars, horizon):
    if not isinstance(horizon, int) or horizon < 1:
        raise ValueError("Horizon must be a positive number of seconds")
    # Decision t -> entry t+1 -> exit t+1+horizon. Invalid tail stays missing.
    result = np.log(bars.mid.shift(-(horizon + 1)) / bars.mid.shift(-1)) * 10000
    future_ok = (
        bars.quote_ok.rolling(horizon + 1, min_periods=horizon + 1)
        .min()
        .shift(-(horizon + 1))
        .eq(1)
    )
    return result.where(future_ok)


def fit_ridge(days, horizon, penalty=100.0, sample_step=10):
    matrices, targets = [], []
    for bars, features in days:
        y = forward_targets(bars, horizon).to_numpy()
        x = features.to_numpy()
        valid = np.isfinite(x).all(axis=1) & np.isfinite(y)
        valid &= np.arange(len(x)) % sample_step == 0
        matrices.append(x[valid])
        targets.append(y[valid])
    x, y = np.concatenate(matrices), np.concatenate(targets)
    if len(y) < 100:
        raise ValueError("Too few valid training samples")
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale = np.where(scale > 1e-10, scale, 1.0)
    z = np.clip((x - mean) / scale, -8, 8)
    # Center clipped design as well, so the intercept is fitted correctly.
    zmean, ymean = z.mean(axis=0), y.mean()
    centered = z - zmean
    coef = np.linalg.solve(
        centered.T @ centered + penalty * np.eye(z.shape[1]), centered.T @ (y - ymean)
    )
    return dict(
        feature_names=FEATURE_NAMES,
        mean=mean.tolist(),
        scale=scale.tolist(),
        coef=coef.tolist(),
        intercept=float(ymean - zmean @ coef),
        horizon_seconds=horizon,
        ridge_penalty=penalty,
        training_samples=len(y),
        training_stride_seconds=sample_step,
    )


def predict(model, features):
    if list(features.columns) != model["feature_names"]:
        raise ValueError("Model input order mismatch")
    x = features.to_numpy()
    valid = np.isfinite(x).all(axis=1)
    result = np.full(len(x), np.nan)
    z = np.clip((x[valid] - model["mean"]) / model["scale"], -8, 8)
    result[valid] = z @ np.asarray(model["coef"]) + model["intercept"]
    return result


def simulate_policy(
    bars, forecast_bps, horizon, policy=DEFAULT_POLICY, capital=10000.0, enabled=True
):
    """Paper execution at bid/ask after 1s latency; fixed horizon, no flips.

    Loss budget halts entries and requests liquidation at the next usable quote.
    It is not a guaranteed loss bound when prices gap or quotes are stale.
    """
    if horizon < 1 or not np.isfinite(capital) or capital <= 0:
        raise ValueError("Invalid horizon or initial capital")
    forecast = np.asarray(forecast_bps, dtype=float)
    if forecast.shape != (len(bars),) or bars.empty:
        raise ValueError("Forecasts must align with nonempty bars")
    if not bars.quote_ok.iloc[-1]:
        raise ValueError("Cannot liquidate at session end without a usable quote")
    times = bars.index.to_numpy()
    if len(times) > 1 and not np.all(np.diff(times) == 1000):
        raise ValueError("Policy requires a regular one-second clock")
    bid, ask, mid = [bars[name].to_numpy() for name in ("bid", "ask", "mid")]
    quote_ok = bars.quote_ok.to_numpy(dtype=bool)
    equity = np.full(len(bars), capital)
    positions = np.zeros(len(bars), dtype=np.int8)
    cash, side, entry, quantity = float(capital), 0, 0, 0.0
    entry_fill = entry_fee = 0.0
    last_exit, entries, halted = -policy.cooldown_seconds, 0, False
    records = []
    for t in range(len(bars)):
        if side:
            exit_fill = (
                bid[t] * (1 - policy.slippage_pct)
                if side > 0
                else ask[t] * (1 + policy.slippage_pct)
            )
            exit_fee = quantity * exit_fill * policy.fee_pct
            net = side * quantity * (exit_fill - entry_fill) - entry_fee - exit_fee
            liquidation_equity = cash + net
            if liquidation_equity <= capital * (1 - policy.session_loss_limit):
                halted = True
            close = t >= entry + horizon or halted or t == len(bars) - 1
            if close and quote_ok[t]:
                gross_mid = side * quantity * (mid[t] - mid[entry])
                records.append(
                    {
                        "Entry Time": int(times[entry]),
                        "Exit Time": int(times[t]),
                        "Entry Tick": entry,
                        "Exit Tick": t,
                        "Side": "LONG" if side > 0 else "SHORT",
                        "Entry Price": entry_fill,
                        "Exit Price": exit_fill,
                        "Quantity": quantity,
                        "Gross PnL": gross_mid,
                        "Costs": gross_mid - net,
                        "PnL": net,
                        "Duration": t - entry,
                        "Exit Reason": "risk_halt"
                        if halted
                        else ("session_end" if t == len(bars) - 1 else "horizon"),
                    }
                )
                cash = liquidation_equity
                last_exit = t
                side = 0
            equity[t] = liquidation_equity
        else:
            equity[t] = cash
        if cash <= 0 or equity[t] <= 0:
            raise ValueError("Capital exhausted; liquidation/margin model required")
        if (
            not enabled
            or side
            or halted
            or entries >= policy.max_trades
            or t == 0
            or t < last_exit + policy.cooldown_seconds
            or t <= last_exit
            or t + horizon >= len(bars)
            or not quote_ok[t]
            or not quote_ok[t - 1]
            or not np.isfinite(forecast[t - 1])
        ):
            positions[t] = side
            continue
        # Gate at the decision quote, then recheck spread at the fill quote.
        spread_bps = max((ask[t - 1] - bid[t - 1]) / mid[t - 1], (ask[t] - bid[t]) / mid[t]) * 10000
        minimum = (
            2 * (policy.fee_pct + policy.slippage_pct) * 10000 + spread_bps + policy.buffer_bps
        )
        if abs(forecast[t - 1]) <= minimum:
            continue
        side, entry = (1 if forecast[t - 1] > 0 else -1), t
        entry_fill = (
            ask[t] * (1 + policy.slippage_pct) if side > 0 else bid[t] * (1 - policy.slippage_pct)
        )
        quantity = cash * policy.position_fraction / (entry_fill * (1 + policy.fee_pct))
        entry_fee = quantity * entry_fill * policy.fee_pct
        entries += 1
        exit_now = (
            bid[t] * (1 - policy.slippage_pct) if side > 0 else ask[t] * (1 + policy.slippage_pct)
        )
        equity[t] = (
            cash
            + side * quantity * (exit_now - entry_fill)
            - entry_fee
            - quantity * exit_now * policy.fee_pct
        )
        positions[t] = side
    trades = pd.DataFrame(
        records,
        columns=[
            "Entry Time",
            "Exit Time",
            "Entry Tick",
            "Exit Tick",
            "Side",
            "Entry Price",
            "Exit Price",
            "Quantity",
            "Gross PnL",
            "Costs",
            "PnL",
            "Duration",
            "Exit Reason",
        ],
    )
    if side:
        raise RuntimeError("Unclosed terminal position")
    if not np.isclose(equity[-1] - capital, trades.PnL.sum(), rtol=1e-9, atol=1e-7):
        raise RuntimeError("Trade ledger does not reconcile")
    return dict(
        equity=equity,
        trades=trades,
        signal=positions,
        price=mid,
        ts=times,
        metrics=calculate_metrics(trades, equity, capital),
        halted=halted,
    )


def choose_candidate(candidates, minimum_trades=20):
    """Select on validation only. Cash is the benchmark, never a profitable model."""
    eligible = []
    for candidate in candidates:
        days = candidate["validation"]
        if sum(d["metrics"]["Total Trades"] for d in days) >= minimum_trades and all(
            d["metrics"]["Net PnL"] > 0 and not d["halted"] for d in days
        ):
            eligible.append(candidate)
    return (
        max(eligible, key=lambda c: sum(d["metrics"]["Net PnL"] for d in c["validation"]))
        if eligible
        else None
    )


def forecast_diagnostics(bars, forecast, horizon, policy):
    """Explain abstention separately from a model's statistical prediction quality."""
    forecast = np.asarray(forecast)
    spread = (bars.ask - bars.bid).to_numpy() / bars.mid.to_numpy() * 10000
    hurdle = 2 * (policy.fee_pct + policy.slippage_pct) * 10000 + spread + policy.buffer_bps
    valid = np.isfinite(forecast) & bars.quote_ok.to_numpy()
    actual = forward_targets(bars, horizon).to_numpy()
    scored = valid & np.isfinite(actual)
    correlation = None
    if scored.sum() > 1 and np.std(actual[scored]) > 1e-12 and np.std(forecast[scored]) > 1e-12:
        correlation = float(np.corrcoef(actual[scored], forecast[scored])[0, 1])
    return dict(
        valid_forecasts=int(valid.sum()),
        max_absolute_forecast_bps=float(np.max(np.abs(forecast[valid]))) if valid.any() else None,
        p99_absolute_forecast_bps=float(np.quantile(np.abs(forecast[valid]), 0.99))
        if valid.any()
        else None,
        minimum_cost_hurdle_bps=float(np.min(hurdle[valid])) if valid.any() else None,
        decisions_above_cost_hurdle=int(np.sum(valid & (np.abs(forecast) > hurdle))),
        forecast_target_correlation=correlation,
        mae_bps=float(np.mean(np.abs(actual[scored] - forecast[scored]))) if scored.any() else None,
    )


def research_report(summary, output):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    labels, forecasts, hurdles = [], [], []
    for candidate in summary["validation"]:
        for day in candidate["days"]:
            diagnostic = day["forecast_diagnostics"]
            labels.append(f"{candidate['horizon_seconds']}s / {day['day']}")
            forecasts.append(diagnostic["max_absolute_forecast_bps"])
            hurdles.append(diagnostic["minimum_cost_hurdle_bps"])
    fig = make_subplots(
        rows=2,
        cols=1,
        specs=[[{"type": "bar"}], [{"type": "table"}]],
        subplot_titles=(
            "Validation: largest forecast vs cost plus margin (basis points)",
            "Evaluation of the selected policy over time",
        ),
    )
    fig.add_trace(go.Bar(x=labels, y=forecasts, name="Largest absolute forecast"), row=1, col=1)
    fig.add_trace(go.Bar(x=labels, y=hurdles, name="Minimum cost + margin"), row=1, col=1)
    tests = summary["test"]
    fig.add_trace(
        go.Table(
            header=dict(values=["Day", "Policy", "Trades", "Net PnL USD", "Final equity USD"]),
            cells=dict(
                values=[
                    [d["day"] for d in tests],
                    [summary["selected"]] * len(tests),
                    [d["metrics"]["Total Trades"] for d in tests],
                    [round(d["metrics"]["Net PnL"], 2) for d in tests],
                    [round(d["metrics"]["Final Equity"], 2) for d in tests],
                ]
            ),
        ),
        row=2,
        col=1,
    )
    title = (
        "No validated edge: holding cash"
        if summary["selected"] == "cash"
        else f"Selected research policy: {summary['selected']}"
    )
    fig.update_layout(template="plotly_dark", height=850, barmode="group")
    selection = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    fig.update_layout(
        title=title
        + "<br><sup>Entrenamiento: "
        + ", ".join(selection["train_days"])
        + " | Validation: "
        + ", ".join(selection["validation_days"])
        + " | Evaluation: "
        + ", ".join(selection["test_days"])
        + ". Holding cash does not show profitability; day 10 had already been inspected with the TCN.</sup>"
    )
    fig.write_html(str(output / "summary.html"), include_plotlyjs=True)


def run_experiment(raw_root, output_dir):
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new output directory to preserve prior experiments")
    paths = sorted(Path(raw_root).glob("*/*.parquet"))
    if len(paths) < 5 or len({p.parent.name for p in paths}) != len(paths):
        raise ValueError("Need at least five distinct daily raw files")
    train_paths, val_paths, test_paths = paths[:-3], paths[-3:-1], paths[-1:]
    policy = Policy()
    days = {}
    for path in paths:
        bars = second_bars(pd.read_parquet(path, columns=RAW_COLUMNS), policy.max_quote_age_ms)
        days[path] = (bars, causal_features(bars))
        print(f"Prepared {path.parent.name}: {len(bars):,} second boundaries", flush=True)
    candidates = []
    for horizon in (60, 300):
        model = fit_ridge([days[p] for p in train_paths], horizon)
        validation = []
        for path in val_paths:
            bars, features = days[path]
            forecast = predict(model, features)
            result = simulate_policy(bars, forecast, horizon, policy)
            validation.append(
                dict(
                    day=path.parent.name,
                    metrics=result["metrics"],
                    halted=result["halted"],
                    forecast_diagnostics=forecast_diagnostics(bars, forecast, horizon, policy),
                )
            )
        candidates.append(dict(horizon_seconds=horizon, model=model, validation=validation))
    # Selection is frozen before the test features/forecasts are used by a model.
    selected = choose_candidate(candidates)
    output.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        version=1,
        policy=asdict(policy),
        train_days=[p.parent.name for p in train_paths],
        validation_days=[p.parent.name for p in val_paths],
        test_days=[p.parent.name for p in test_paths],
        candidates=candidates,
        selected="cash" if selected is None else f"ridge_{selected['horizon_seconds']}s",
        selection_rule="Positive net PnL on each validation day, no risk halt, >=20 trades total; otherwise cash",
        feature_pipeline="raw whole snapshots -> completed 1s boundaries -> trailing features; train-only scaling",
        historical_test_warning="Day 10 was previously inspected with the legacy TCN; fresh future data is still needed.",
        execution="1s latency, bid/ask plus slippage, fees on both fills, fixed units, session liquidation",
        sources=[
            dict(path=str(p), bytes=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns) for p in paths
        ],
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (output / "selection.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8"
    )
    tests = []
    for path in test_paths:
        bars, features = days[path]
        forecast = (
            np.full(len(bars), np.nan) if selected is None else predict(selected["model"], features)
        )
        horizon = 60 if selected is None else selected["horizon_seconds"]
        result = simulate_policy(bars, forecast, horizon, policy, enabled=selected is not None)
        result["df"] = pd.DataFrame({"timestamp": bars.index}, index=bars.index)
        result["execution_label"] = (
            f"Cost-aware research: {manifest['selected']} - bid/ask, fees and slippage"
        )
        result["trades"].to_csv(output / f"trades_{path.parent.name}.csv", index=False)
        pd.DataFrame(
            {"timestamp": bars.index, "equity": result["equity"], "position": result["signal"]}
        ).to_parquet(output / f"equity_{path.parent.name}.parquet", index=False)
        from cryptolab.microstructure.backtester import Backtester

        Backtester.generate_dashboard(None, result, str(output / f"report_{path.parent.name}.html"))
        tests.append(dict(day=path.parent.name, metrics=result["metrics"], halted=result["halted"]))
    summary = dict(
        selected=manifest["selected"],
        validation=[
            dict(horizon_seconds=c["horizon_seconds"], days=c["validation"]) for c in candidates
        ],
        test=tests,
        conclusion="No validated trading edge; cash retained."
        if selected is None
        else "Validation-selected research policy; profitability is not guaranteed.",
    )
    (output / "results.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    research_report(summary, output)
    print(json.dumps(summary, indent=2, allow_nan=False))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw_root", default="data/raw_merged/BTCUSDT")
    parser.add_argument("--output", default="reports/01_tcn_microstructure/cost_aware_new")
    args = parser.parse_args()
    run_experiment(args.raw_root, args.output)
