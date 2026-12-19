"""Predeclared 2023-24 train / monthly 2025 selection / untouched 2026 spot audit."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from cryptolab.afml.candle_engine import candle_outcome, evaluate_candles, load_months, make_events
from cryptolab.afml.event_execution import purged_training, uniqueness_weights
from cryptolab.afml.run_events import write_json
from cryptolab.frozen import file_hashes

HERE = Path(__file__).parent

FAMILIES = ("trend", "dip", "breakout", "absorption")
HORIZONS = (48, 288)
VARIANTS = ("primary", "meta_050", "meta_060")
PARAMS = dict(
    learning_rate=0.05,
    max_iter=100,
    max_leaf_nodes=7,
    min_samples_leaf=50,
    l2_regularization=10.0,
    early_stopping=False,
    random_state=42,
)


def stamp(value):
    return int(pd.Timestamp(value, tz="UTC").timestamp() * 1000)


def fit(training, schema):
    if len(training) < 100 or training.target.nunique() < 2:
        return None
    intervals = pd.DataFrame(
        {
            "decision_ms": training.decision_i.to_numpy() * 1000,
            "exit_ms": training.exit_i.to_numpy() * 1000,
        }
    )
    weights = uniqueness_weights(intervals)
    weights /= weights.mean()
    model = HistGradientBoostingClassifier(**PARAMS)
    # A serial backend also works inside the Windows sandbox, without worker pipes.
    with threadpool_limits(limits=1):
        model.fit(
            training[schema].to_numpy(dtype=float),
            training.target.to_numpy(dtype=int),
            sample_weight=weights,
        )
    return model


def predict(model, events, schema):
    if model is None or events.empty:
        return np.full(len(events), np.nan)
    with threadpool_limits(limits=1):
        return model.predict_proba(events[schema].to_numpy(dtype=float))[:, 1]


def select_model(candidates):
    ml = [c for c in candidates if c["variant"] != "primary" and c["metrics"]["trades"] > 0]
    if not ml:
        raise RuntimeError("No active ML candidate; report failure rather than cash profitability")
    qualified = [
        c
        for c in ml
        if c["metrics"]["trades"] >= 30
        and c["metrics"]["net_pnl"] > 0
        and c["stress"]["net_pnl"] > 0
        and sum(v > 0 for v in c["metrics"]["monthly_pnl"].values()) >= 6
    ]
    return max(qualified or ml, key=lambda c: c["metrics"]["net_pnl"]), bool(qualified)


def block_bootstrap(equity, block_days=7, capital=10000.0):
    series = pd.Series(
        equity.equity.to_numpy(),
        index=pd.to_datetime(equity.timestamp.to_numpy() - 1, unit="ms", utc=True),
    )
    closes = series.resample("D").last().ffill()
    returns = closes.pct_change().fillna(closes.iloc[0] / capital - 1).to_numpy()
    rng = np.random.default_rng(42)
    means = []
    for _ in range(5000):
        starts = rng.integers(0, len(returns), int(np.ceil(len(returns) / block_days)))
        sampled = np.concatenate(
            [returns[(s + np.arange(block_days)) % len(returns)] for s in starts]
        )[: len(returns)]
        means.append(sampled.mean())
    return dict(
        days=len(returns),
        block_days=block_days,
        mean_daily_return=float(returns.mean()),
        mean_daily_return_95pct=np.quantile(means, [0.025, 0.975]).tolist(),
        interpretation="Circular block bootstrap on final test; selected strategy fixed before test. Model/market uncertainty remains.",
    )


def save(output, label, result):
    result["ledger"].to_csv(output / f"{label}_trades.csv", index=False)
    result["equity"].to_parquet(output / f"{label}_equity.parquet", index=False)


def report(output, summary):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    leaderboard = sorted(summary["candidates"], key=lambda c: c["metrics"]["net_pnl"], reverse=True)
    fig = make_subplots(
        rows=3,
        cols=1,
        specs=[[{"type": "table"}], [{"type": "bar"}], [{"type": "scatter"}]],
        row_heights=[0.45, 0.25, 0.30],
        vertical_spacing=0.10,
        subplot_titles=(
            "2025 selection: all variants, net",
            "2026: months of the selected model",
            "New evaluation: equity, cash and 10% buy-and-hold",
        ),
    )
    fig.add_trace(
        go.Table(
            header=dict(values=["Variant", "PnL 2025 USDT", "Costs x1.5", "Trades"]),
            cells=dict(
                values=[
                    [c["name"] for c in leaderboard],
                    [round(c["metrics"]["net_pnl"], 2) for c in leaderboard],
                    [round(c["stress"]["net_pnl"], 2) for c in leaderboard],
                    [c["metrics"]["trades"] for c in leaderboard],
                ]
            ),
        ),
        row=1,
        col=1,
    )
    monthly = summary["test"]["monthly_pnl"]
    fig.add_trace(
        go.Bar(x=list(monthly), y=list(monthly.values()), name="PnL mensual"), row=2, col=1
    )
    for label, name in [
        ("test", "ML"),
        ("test_primary", "Unfiltered signal"),
        ("buy_hold", "Buy and hold 10%"),
    ]:
        frame = pd.read_parquet(output / f"{label}_equity.parquet")
        idx = np.unique(np.r_[np.arange(0, len(frame), 12), len(frame) - 1])
        sample = frame.iloc[idx]
        fig.add_trace(
            go.Scatter(x=pd.to_datetime(sample.timestamp, unit="ms"), y=sample.equity, name=name),
            row=3,
            col=1,
        )
    fig.add_trace(
        go.Scatter(
            x=pd.to_datetime(sample.timestamp.iloc[[0, -1]], unit="ms"),
            y=[10000, 10000],
            name="Efectivo",
            line=dict(dash="dash"),
        ),
        row=3,
        col=1,
    )
    status = (
        "Passes the validation filter"
        if summary["qualified_on_validation"]
        else "Does NOT pass the monthly consistency filter"
    )
    fig.update_layout(
        template="plotly_dark",
        height=1450,
        title=f"{summary['selected']} | 2026 net {summary['test']['net_pnl']:+.2f} USDT / {summary['test']['trades']} trades"
        f"<br><sup>{status}. Long-only spot; 10% exposure; assumed costs, fee 0.04% per side; 24 new variants.</sup>",
    )
    fig.write_html(str(output / "report.html"), include_plotlyjs=True)


def run(output_dir, root="data/public_klines/BTCUSDT/5m"):
    output = Path(output_dir)
    root = Path(root)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new experiment directory")
    output.mkdir(parents=True, exist_ok=True)
    development = pd.period_range("2023-01", "2025-12", freq="M").astype(str).tolist()
    test_months = pd.period_range("2026-01", "2026-09", freq="M").astype(str).tolist()
    for month in development + test_months:
        if not (root / f"{month}.parquet").exists():
            raise FileNotFoundError(f"Missing official archive {month}")
    prereg = dict(
        train="2023-01 through 2024-12",
        validation="Monthly expanding folds during 2025",
        test="2026-01 through 2026-09; selection and model frozen before reading test candles",
        families=FAMILIES,
        horizons_bars=HORIZONS,
        bar_minutes=5,
        variants=VARIANTS,
        trials=24,
        prior_trials="24 order-book variants in this turn plus unknown older TCN/ridge optimization",
        model=PARAMS,
        market="BTCUSDT spot, long-only, no leverage",
        costs=dict(fee=0.0004, slippage=0.0001, assumed_half_spread=0.00005),
        exposure=0.1,
        cooldown_bars=6,
        latency="Skip one complete bar after signal/stop; fill following open",
        label="Close-monitored triple barrier, net take-profit 2*risk, stop risk; risk=max(30bps, scaled trailing daily volatility)",
        selection="ML variants with >=30 trades, positive net and 1.5x-cost net, >=6 positive months; highest validation net",
        failure_policy="If no eligible model, audit best active ML variant and explicitly flag the failure",
        validation_gap_minutes=60,
        overlap="Purged label intervals and average uniqueness sample weights",
        known_limits=[
            "Candles do not contain executable spread or fill liquidity; these costs are assumptions",
            "Stops observed at closes, delayed fills can overshoot; no intrabar fill claims",
            "No market impact, partial fills, taxes or stablecoin risk",
            "Multiple hypotheses and earlier research count must be considered",
        ],
        source_manifest=json.loads((root / "manifest.json").read_text(encoding="utf-8")),
        implementation_hashes=file_hashes(
            [Path(__file__), HERE / "candle_engine.py", HERE / "event_execution.py"]
        ),
    )
    write_json(output / "preregistration.json", prereg)
    bars = load_months(root, development)
    groups, schema, event_count = make_events(bars)
    print(
        f"Development: {len(bars):,} candles; {event_count:,} CUSUM events; {sum(len(v) for v in groups.values()):,} labels",
        flush=True,
    )
    write_json(output / "feature_schema.json", schema)
    valid_start, valid_end = stamp("2025-01-01"), stamp("2026-01-01")
    candidates = []
    validation_audit = []
    for base, events in groups.items():
        valid = events.loc[
            (events.decision_ms >= valid_start) & (events.decision_ms < valid_end)
        ].copy()
        scores = pd.Series(np.nan, index=valid.index)
        for month in pd.period_range("2025-01", "2025-12", freq="M"):
            start = stamp(str(month.start_time.date()))
            end = stamp(str((month + 1).start_time.date()))
            training = purged_training(events, start, gap_seconds=3600)
            hold = valid.loc[(valid.decision_ms >= start) & (valid.decision_ms < end)]
            model = fit(training, schema)
            scores.loc[hold.index] = predict(model, hold, schema)
            validation_audit.append(
                dict(
                    base=base,
                    month=str(month),
                    training_events=len(training),
                    validation_events=len(hold),
                    latest_train_label_ms=float(training.exit_ms.max()) if len(training) else None,
                    model_fitted=model is not None,
                )
            )
        for variant in VARIANTS:
            probability = None if variant == "primary" else scores.to_numpy()
            threshold = 0.0 if variant == "primary" else (0.5 if variant == "meta_050" else 0.6)
            result = evaluate_candles(valid, bars, probability, threshold, valid_start, valid_end)
            stress = evaluate_candles(
                valid, bars, probability, threshold, valid_start, valid_end, stress=True
            )
            candidate = dict(
                name=f"{base}_{variant}",
                base=base,
                variant=variant,
                threshold=threshold,
                metrics=result["metrics"],
                stress=stress["metrics"],
            )
            candidates.append(candidate)
            save(output, "validation_" + candidate["name"], result)
        print(f"Completed 12 forward folds: {base}", flush=True)
    selected, qualified = select_model(candidates)
    write_json(
        output / "selection.json",
        dict(selected=selected, qualified=qualified, candidates=candidates, audit=validation_audit),
    )
    training = purged_training(groups[selected["base"]], valid_end, gap_seconds=3600)
    final_model = fit(training, schema)
    if final_model is None:
        raise RuntimeError("Selected model could not be fitted")
    joblib.dump(
        dict(model=final_model, features=schema, selected=selected, train_end=valid_end),
        output / "model.joblib",
    )
    # No test candles were read by feature generation, fitting or selection above.
    print(
        f"Frozen selection: {selected['name']}; qualified={qualified}. Opening 2026 evaluation.",
        flush=True,
    )
    full = load_months(root, development + test_months)
    family, h = selected["base"].rsplit("_", 1)
    test_groups, test_schema, _ = make_events(full, families=(family,), horizons=(int(h),))
    if schema != test_schema:
        raise ValueError("Test feature schema differs")
    events = test_groups[selected["base"]]
    events = events.loc[events.decision_ms >= valid_end]
    scores = predict(final_model, events, schema)
    test_end = stamp("2026-10-01")
    test = evaluate_candles(events, full, scores, selected["threshold"], valid_end, test_end)
    stress = evaluate_candles(
        events, full, scores, selected["threshold"], valid_end, test_end, stress=True
    )
    primary = evaluate_candles(events, full, start_ms=valid_end, end_ms=test_end)
    # Exposure-matched long-only reference; no side chosen after observing test.
    i = int(np.searchsorted(full.index, valid_end)) - 2
    end_i = int(np.searchsorted(full.index, test_end)) - 4
    reference = candle_outcome(full, i, end_i - (i + 2), 1e9)
    buy_hold = evaluate_candles(
        pd.DataFrame([reference]), full, start_ms=valid_end, end_ms=test_end
    )
    for name, result in [("test", test), ("test_primary", primary), ("buy_hold", buy_hold)]:
        save(output, name, result)
    summary = dict(
        selected=selected["name"],
        qualified_on_validation=qualified,
        validation=selected["metrics"],
        validation_stress=selected["stress"],
        test=test["metrics"],
        test_stress=stress["metrics"],
        primary_test=primary["metrics"],
        buy_hold_10pct=buy_hold["metrics"],
        test_bootstrap=block_bootstrap(test["equity"]),
        candidates=candidates,
        active_profitable_test=test["metrics"]["trades"] > 0 and test["metrics"]["net_pnl"] > 0,
        note="Independent chronological test for this new experiment; simulated execution and costs, not live trading.",
    )
    write_json(output / "results.json", summary)
    pd.DataFrame(
        [
            dict(
                name=c["name"],
                net_pnl=c["metrics"]["net_pnl"],
                stress_pnl=c["stress"]["net_pnl"],
                trades=c["metrics"]["trades"],
            )
            for c in candidates
        ]
    ).sort_values("net_pnl", ascending=False).to_csv(output / "leaderboard.csv", index=False)
    report(output, summary)
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "selected",
                    "qualified_on_validation",
                    "validation",
                    "test",
                    "test_stress",
                    "test_bootstrap",
                )
            },
            indent=2,
        )
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="reports/02_afml_events/afml_spot_new")
    args = parser.parse_args()
    run(args.output)
