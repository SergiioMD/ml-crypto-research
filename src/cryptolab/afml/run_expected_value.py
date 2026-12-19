"""Development-only payoff modelling and cross-asset ablation at retail costs.

2025 has already been inspected. This run is research, never a fresh holdout.
No 2026 prices are opened, and no result authorizes live execution.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from cryptolab.afml.candle_engine import RETAIL_COSTS, evaluate_candles, load_months, make_events
from cryptolab.afml.event_execution import purged_training, uniqueness_weights
from cryptolab.afml.market_context import context_features
from cryptolab.afml.run_candles import block_bootstrap, save, stamp
from cryptolab.afml.run_events import write_json
from cryptolab.frozen import file_hashes

HERE = Path(__file__).parent

PARAMS = dict(
    learning_rate=0.05,
    max_iter=100,
    max_leaf_nodes=7,
    min_samples_leaf=50,
    l2_regularization=10.0,
    early_stopping=False,
    random_state=42,
)
MODELS = ("classifier_base", "value_base", "value_context")


def fit_model(events, schema, kind):
    if len(events) < 100 or (kind == "classifier" and events.target.nunique() < 2):
        return None
    weights = uniqueness_weights(
        pd.DataFrame(
            {
                "decision_ms": events.decision_i.to_numpy() * 1000,
                "exit_ms": events.exit_i.to_numpy() * 1000,
            }
        )
    )
    weights /= weights.mean()
    model = (
        HistGradientBoostingClassifier(**PARAMS)
        if kind == "classifier"
        else HistGradientBoostingRegressor(loss="squared_error", **PARAMS)
    )
    # Positive and negative outcomes retain their magnitude. No clipping of losses.
    target = events.target if kind == "classifier" else events.net_return * 10000 / events.risk_bps
    with threadpool_limits(limits=1):
        model.fit(events[schema].to_numpy(dtype=float), target.to_numpy(), sample_weight=weights)
    return model


def predict_model(model, events, schema, kind):
    if model is None or events.empty:
        return np.full(len(events), np.nan)
    with threadpool_limits(limits=1):
        if kind == "classifier":
            return model.predict_proba(events[schema].to_numpy(dtype=float))[:, 1]
        return model.predict(events[schema].to_numpy(dtype=float)) * events.risk_bps.to_numpy()


def select(candidates):
    active = [c for c in candidates if c["metrics"]["trades"] > 0]
    if not active:
        raise RuntimeError("No active candidate; cannot report cash as a profitable model")
    qualified = [
        c
        for c in active
        if c["metrics"]["trades"] >= 60
        and c["positive_months"] >= 6
        and c["worst_half_pnl"] > 0
        and c["stress"]["net_pnl"] > 0
    ]
    return max(
        qualified or active, key=lambda c: (c["worst_half_pnl"], c["metrics"]["net_pnl"])
    ), bool(qualified)


def render(output, summary):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    ranking = sorted(summary["candidates"], key=lambda c: c["metrics"]["net_pnl"], reverse=True)
    fig = make_subplots(
        rows=3,
        cols=1,
        specs=[[{"type": "table"}], [{"type": "bar"}], [{"type": "scatter"}]],
        row_heights=[0.50, 0.20, 0.30],
        vertical_spacing=0.10,
        subplot_titles=(
            "48 variants, including the losing ones",
            "Monthly PnL of the selected candidate",
            "2025 development: continuous equity",
        ),
    )
    fig.add_trace(
        go.Table(
            header=dict(
                values=[
                    "Variant",
                    "Net",
                    "Costs x1.5",
                    "Trades",
                    "Months +",
                    "Worst half-year",
                ]
            ),
            cells=dict(
                values=[
                    [c["name"] for c in ranking],
                    [round(c["metrics"]["net_pnl"], 2) for c in ranking],
                    [round(c["stress"]["net_pnl"], 2) for c in ranking],
                    [c["metrics"]["trades"] for c in ranking],
                    [c["positive_months"] for c in ranking],
                    [round(c["worst_half_pnl"], 2) for c in ranking],
                ]
            ),
        ),
        row=1,
        col=1,
    )
    candidate = summary["selected"]
    monthly = candidate["metrics"]["monthly_pnl"]
    fig.add_trace(go.Bar(x=list(monthly), y=list(monthly.values()), name="PnL neto"), row=2, col=1)
    frame = pd.read_parquet(output / (candidate["name"] + "_equity.parquet")).iloc[::12]
    fig.add_trace(
        go.Scatter(x=pd.to_datetime(frame.timestamp, unit="ms"), y=frame.equity, name="Capital"),
        row=3,
        col=1,
    )
    status = (
        "Passes the development filter"
        if summary["qualified"]
        else "Does NOT pass the development filter"
    )
    fig.update_layout(
        template="plotly_dark",
        height=1650,
        title=f"{candidate['name']} — {status}<br><sup>2025 already inspected; no new independent test. Fee 0.10% per side, 10% exposure, 10,000 USDT capital.</sup>",
    )
    fig.write_html(str(output / "report.html"), include_plotlyjs=True)


def run(output_dir):
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new experiment directory")
    output.mkdir(parents=True, exist_ok=True)
    months = pd.period_range("2023-01", "2025-12", freq="M").astype(str).tolist()
    roots = {s: Path("data/public_klines") / s / "5m" for s in ("BTCUSDT", "ETHUSDT")}
    prereg = dict(
        train="2023-2024 then expanding monthly",
        selection="2025, previously inspected development data",
        untouched_test=None,
        future_requirement="Freeze before new chronological data or paper trading; 2026 Jan-Sep already inspected",
        symbol="BTCUSDT spot long only",
        context="ETHUSDT closed candles available at the same decision time",
        families=["trend", "dip", "breakout", "absorption"],
        horizons=[48, 288],
        models=MODELS,
        thresholds=dict(classifier=[0.50, 0.60], value_net_bps=[5.0, 15.0]),
        trials=48,
        earlier_trials="48 AFML variants plus unknown older model/parameter searches",
        parameters=PARAMS,
        costs=asdict(RETAIL_COSTS),
        capital=10000.0,
        fraction=0.1,
        selection_rule=">=60 trades, >=6 positive months, both half-years positive, net positive at costs x1.5; maximize worst half-year PnL",
        failure_rule="Best active by same ranking remains explicitly unqualified",
        target="Net return divided by ex-ante risk, squared error; predict net basis points, not just win probability",
        code_hashes=file_hashes(
            [Path(__file__), HERE / "candle_engine.py", HERE / "market_context.py"]
        ),
        source_manifests={
            s: json.loads((p / "manifest.json").read_text(encoding="utf-8"))
            for s, p in roots.items()
        },
    )
    write_json(output / "preregistration.json", prereg)
    btc = load_months(roots["BTCUSDT"], months)
    eth = load_months(roots["ETHUSDT"], months)
    context = context_features(btc, eth)
    groups, base_schema, total_events = make_events(btc, costs=RETAIL_COSTS)
    schemas = {"base": base_schema, "context": base_schema + list(context.columns)}
    write_json(output / "schemas.json", schemas)
    start, end = stamp("2025-01-01"), stamp("2026-01-01")
    candidates = []
    audits = []
    print(
        f"Development only: {len(btc):,} candles; {total_events:,} events. No 2026 price reads.",
        flush=True,
    )
    for base, original in groups.items():
        events = original.copy()
        events[list(context.columns)] = context.iloc[
            events.decision_i.to_numpy(dtype=int)
        ].to_numpy()
        available = np.isfinite(events[schemas["context"]].to_numpy(dtype=float)).all(axis=1)
        # Common event universe isolates the effect of context from missing-data effects.
        events = events.loc[available].reset_index(drop=True)
        events.to_parquet(output / f"events_{base}.parquet", index=False)
        valid = events.loc[(events.decision_ms >= start) & (events.decision_ms < end)]
        for model_name in MODELS:
            kind, feature_set = model_name.split("_")
            schema = schemas[feature_set]
            scores = pd.Series(np.nan, index=valid.index)
            for month in pd.period_range("2025-01", "2025-12", freq="M"):
                cutoff = stamp(str(month.start_time.date()))
                until = stamp(str((month + 1).start_time.date()))
                train = purged_training(events, cutoff, gap_seconds=3600)
                hold = valid.loc[(valid.decision_ms >= cutoff) & (valid.decision_ms < until)]
                model = fit_model(train, schema, kind)
                scores.loc[hold.index] = predict_model(model, hold, schema, kind)
                audits.append(
                    dict(
                        base=base,
                        model=model_name,
                        month=str(month),
                        training=len(train),
                        validation=len(hold),
                        latest_label_ms=float(train.exit_ms.max()) if len(train) else None,
                        train_cutoff_ms=cutoff - 3600000,
                        fitted=model is not None,
                    )
                )
            predicted = valid[["decision_ms", "exit_ms", "target", "net_return", "risk_bps"]].copy()
            predicted["prediction"] = scores
            predicted.to_parquet(output / f"predictions_{base}_{model_name}.parquet", index=False)
            thresholds = (0.5, 0.6) if kind == "classifier" else (5.0, 15.0)
            for threshold in thresholds:
                name = f"{base}_{model_name}_{threshold:g}"
                result = evaluate_candles(
                    valid, btc, scores.to_numpy(), threshold, start, end, costs=RETAIL_COSTS
                )
                stress = evaluate_candles(
                    valid,
                    btc,
                    scores.to_numpy(),
                    threshold,
                    start,
                    end,
                    stress=True,
                    costs=RETAIL_COSTS,
                )
                monthly = result["metrics"]["monthly_pnl"]
                half = [
                    sum(v for m, v in monthly.items() if (int(m[-2:]) <= 6) == first)
                    for first in (True, False)
                ]
                candidate = dict(
                    name=name,
                    base=base,
                    model=model_name,
                    threshold=threshold,
                    metrics=result["metrics"],
                    stress=stress["metrics"],
                    positive_months=sum(v > 0 for v in monthly.values()),
                    worst_half_pnl=min(half),
                    half_year_pnl=half,
                )
                candidates.append(candidate)
                save(output, name, result)
            print(f"Completed {base} / {model_name}", flush=True)
    selected, qualified = select(candidates)
    write_json(
        output / "selection.json", dict(selected=selected, qualified=qualified, audits=audits)
    )
    events = pd.read_parquet(output / f"events_{selected['base']}.parquet")
    kind, feature_set = selected["model"].split("_")
    train = purged_training(events, end, gap_seconds=3600)
    final_model = fit_model(train, schemas[feature_set], kind)
    joblib.dump(
        dict(
            model=final_model,
            features=schemas[feature_set],
            kind=kind,
            selected=selected,
            costs=asdict(RETAIL_COSTS),
            train_end=end,
            qualified=qualified,
        ),
        output / "model.joblib",
    )
    equity = pd.read_parquet(output / (selected["name"] + "_equity.parquet"))
    bootstrap = block_bootstrap(equity)
    bootstrap["interpretation"] = (
        "Development sample reused for selection; not an independent test. Interval does not adjust for strategy search."
    )
    summary = dict(
        selected=selected,
        qualified=qualified,
        candidates=candidates,
        bootstrap=bootstrap,
        independent_evaluation=False,
        note="Exploratory, selection-biased 2025. Bootstrap not adjusted for model search. No deployment approval.",
    )
    write_json(output / "results.json", summary)
    pd.DataFrame(
        [
            dict(
                name=c["name"],
                net=c["metrics"]["net_pnl"],
                stress=c["stress"]["net_pnl"],
                trades=c["metrics"]["trades"],
                positive_months=c["positive_months"],
                worst_half=c["worst_half_pnl"],
            )
            for c in candidates
        ]
    ).to_csv(output / "leaderboard.csv", index=False)
    render(output, summary)
    print(json.dumps(dict(selected=selected, qualified=qualified), indent=2), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="reports/02_afml_events/retail_value_new")
    run(parser.parse_args().output)
