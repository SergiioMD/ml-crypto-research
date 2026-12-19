"""Finite AFML-inspired experiment: 8 primaries x (unfiltered, meta .50, meta .60)."""

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from cryptolab.afml.event_execution import (
    evaluate,
    purged_training,
    triple_barrier,
    uniqueness_weights,
)
from cryptolab.afml.event_features import cusum_events, features, prepare_quotes, primary_side
from cryptolab.frozen import file_hashes

HERE = Path(__file__).parent

FAMILIES = ("momentum", "reversion", "breakout", "absorption")
HORIZONS = (900, 3600)
VARIANTS = ("primary", "meta_050", "meta_060")
MODEL_PARAMS = dict(
    learning_rate=0.05,
    max_iter=80,
    max_leaf_nodes=7,
    min_samples_leaf=30,
    l2_regularization=10.0,
    early_stopping=False,
    random_state=42,
)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def prepare_day(path, cache_root):
    cache = Path(cache_root) / path.parent.name
    fingerprint = dict(
        path=str(path.resolve()),
        size=path.stat().st_size,
        mtime=path.stat().st_mtime_ns,
        code=hashlib.sha256(HERE / "event_features.py".read_bytes()).hexdigest(),
    )
    if (cache / "manifest.json").exists():
        saved = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
        if saved["fingerprint"] == fingerprint:
            return (
                pd.read_parquet(cache / "bars.parquet"),
                pd.read_parquet(cache / "execution.parquet"),
                saved["quality"],
            )
    columns = ["timestamp"] + [
        f"{side}_{kind}_{i}" for i in range(5) for side in ("bid", "ask") for kind in ("p", "s")
    ]
    bars, execution, quality = prepare_quotes(pd.read_parquet(path, columns=columns))
    cache.mkdir(parents=True, exist_ok=True)
    bars.to_parquet(cache / "bars.parquet")
    execution.to_parquet(cache / "execution.parquet")
    write_json(cache / "manifest.json", dict(fingerprint=fingerprint, quality=quality))
    return bars, execution, quality


def build_events(bars, execution):
    x = features(bars)
    positions = cusum_events(bars, x)
    schema = list(x.columns) + [
        "side",
        "tp_bps",
        "sl_bps",
        "signed_return_60",
        "signed_return_300",
        "signed_ofi_60",
        "signed_imbalance_5",
    ]
    groups = {}
    for family in FAMILIES:
        for horizon in HORIZONS:
            records = []
            attempted = 0
            for i in positions:
                when = int(bars.index[i])
                # Known research session cutoff: enough time to execute the vertical exit.
                if when + horizon * 1000 + 3000 > execution.index[-1]:
                    continue
                row = x.iloc[i]
                side = primary_side(family, row)
                if not side:
                    continue
                attempted += 1
                risk = max(15.0, float(row.vol_300) * np.sqrt(horizon / 300))
                outcome = triple_barrier(execution, when, side, horizon, 2 * risk, risk)
                if outcome is None:
                    # Fixed submission expiry; record count so cancellations are visible.
                    continue
                outcome.update(row.to_dict())
                for name in ("return_60", "return_300", "ofi_60", "imbalance_5"):
                    outcome["signed_" + name] = side * row[name]
                records.append(outcome)
            frame = pd.DataFrame(records)
            if frame.empty:
                frame = pd.DataFrame(
                    columns=list(
                        dict.fromkeys(
                            schema + ["decision_ms", "entry_ms", "exit_ms", "target", "net_return"]
                        )
                    )
                )
            groups[f"{family}_{horizon}"] = dict(
                events=frame, attempted=attempted, cancelled=attempted - len(frame)
            )
    return groups, schema, len(positions)


def fit_meta(training, schema):
    if len(training) < 60 or training.target.nunique() < 2:
        return None
    weight = uniqueness_weights(training)
    weight = weight / weight.mean()
    model = HistGradientBoostingClassifier(**MODEL_PARAMS)
    with threadpool_limits(limits=4):
        model.fit(
            training[schema].to_numpy(dtype=float),
            training.target.to_numpy(dtype=int),
            sample_weight=weight,
        )
    return model


def meta_scores(model, events, schema):
    if model is None or events.empty:
        return np.full(len(events), np.nan)
    with threadpool_limits(limits=4):
        return model.predict_proba(events[schema].to_numpy(dtype=float))[:, 1]


def threshold_for(variant):
    return 0.5 if variant == "meta_050" else 0.6


def aggregate(folds):
    net = np.array([f["metrics"]["net_pnl"] for f in folds])
    stress = np.array([f["stress"]["net_pnl"] for f in folds])
    return dict(
        net_pnl=float(net.sum()),
        cost_stress_pnl=float(stress.sum()),
        trades=sum(f["metrics"]["trades"] for f in folds),
        positive_days=int((net > 0).sum()),
        worst_day=float(net.min()),
        worst_drawdown_pct=min(f["metrics"]["max_drawdown_pct"] for f in folds),
    )


def choose_active(candidates):
    active = [c for c in candidates if c["aggregate"]["trades"] >= 10]
    if not active:
        active = [c for c in candidates if c["aggregate"]["trades"] > 0]
    if not active:
        raise RuntimeError("No active strategy to evaluate; inspect event construction")
    eligible = [
        c
        for c in active
        if c["aggregate"]["trades"] >= 10
        and c["aggregate"]["net_pnl"] > 0
        and c["aggregate"]["cost_stress_pnl"] > 0
        and c["aggregate"]["positive_days"] >= 2
    ]
    selected = max(eligible or active, key=lambda c: c["aggregate"]["net_pnl"])
    return selected, bool(eligible)


def day_block_interval(folds):
    values = np.array([f["metrics"]["net_pnl"] for f in folds])
    draws = (
        np.random.default_rng(42)
        .choice(values, size=(10000, len(values)), replace=True)
        .mean(axis=1)
    )
    return dict(
        mean_daily_pnl=float(values.mean()),
        conditional_95pct_interval=np.quantile(draws, [0.025, 0.975]).tolist(),
        independent_blocks=len(values),
        selection_adjusted=False,
        interpretation="Descriptive day-block bootstrap; too few days and selection bias remain.",
    )


def save_portfolio(output, name, result, execution):
    result["ledger"].to_csv(output / f"{name}_trades.csv", index=False)
    pd.DataFrame(
        {"timestamp": execution.index, "equity": result["equity"], "position": result["position"]}
    ).to_parquet(output / f"{name}_equity.parquet", index=False)


def write_report(output, summary):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    leaderboard = sorted(
        summary["candidates"], key=lambda c: c["aggregate"]["net_pnl"], reverse=True
    )
    fig = make_subplots(
        rows=3,
        cols=1,
        specs=[[{"type": "table"}], [{"type": "bar"}], [{"type": "scatter"}]],
        row_heights=[0.48, 0.24, 0.28],
        vertical_spacing=0.10,
        subplot_titles=(
            "All variants: net walk-forward results",
            "Selected candidate: results by period",
            "Final evaluation: equity with simulated trades",
        ),
    )
    fig.add_trace(
        go.Table(
            header=dict(
                values=[
                    "Variant",
                    "Validation PnL USD",
                    "Costs x1.5 USD",
                    "Trades",
                    "Positive days",
                ]
            ),
            cells=dict(
                values=[
                    [c["name"] for c in leaderboard],
                    [round(c["aggregate"]["net_pnl"], 2) for c in leaderboard],
                    [round(c["aggregate"]["cost_stress_pnl"], 2) for c in leaderboard],
                    [c["aggregate"]["trades"] for c in leaderboard],
                    [c["aggregate"]["positive_days"] for c in leaderboard],
                ]
            ),
        ),
        row=1,
        col=1,
    )
    selected = next(c for c in leaderboard if c["name"] == summary["selected"])
    days = [f["day"] for f in selected["folds"]] + [summary["test_day"] + " evaluation"]
    values = [f["metrics"]["net_pnl"] for f in selected["folds"]] + [summary["test"]["net_pnl"]]
    fig.add_trace(
        go.Bar(x=days, y=values, marker_color=["#22c55e" if v >= 0 else "#ef4444" for v in values]),
        row=2,
        col=1,
    )
    equity = pd.read_parquet(output / "test_equity.parquet").iloc[::10]
    fig.add_trace(
        go.Scatter(
            x=pd.to_datetime(equity.timestamp, unit="ms"), y=equity.equity, name=summary["selected"]
        ),
        row=3,
        col=1,
    )
    title = f"AFML: {summary['selected']} | evaluation {summary['test']['net_pnl']:+.2f} USD / {summary['test']['trades']} trades"
    fig.update_layout(
        template="plotly_dark",
        height=1450,
        showlegend=False,
        title=title
        + "<br><sup>24 registered variants; the historical data had already been inspected. "
        "Exploratory results; they say nothing certain about future profitability.</sup>",
    )
    fig.write_html(str(output / "report.html"), include_plotlyjs=True)


def run(raw_root, output_dir, cache_root="research_cache/events_v1"):
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new experiment directory")
    paths = sorted(Path(raw_root).glob("*/*.parquet"))
    if len(paths) < 5 or len({p.parent.name for p in paths}) != len(paths):
        raise ValueError("At least 5 distinct daily files required")
    for path in paths:
        date.fromisoformat(path.parent.name)
    output.mkdir(parents=True, exist_ok=True)
    source_files = [Path(__file__), HERE / "event_features.py", HERE / "event_execution.py"]
    prereg = dict(
        families=FAMILIES,
        horizons_seconds=HORIZONS,
        variants=VARIANTS,
        total_trials=24,
        prior_trials="Unknown: legacy TCN tuning and earlier ridge research already used these dates; 24 counts this batch only",
        cusum="max(3bps, 0.5 * trailing 1min volatility), minimum event spacing 30s",
        barriers="net profit 2*risk, net stop risk; risk=max(15bps, trailing 5min vol scaled to horizon)",
        meta_model=MODEL_PARAMS,
        meta_scores="Uncalibrated classifier scores, not guaranteed probabilities",
        fees_per_side=0.0004,
        slippage_per_side=0.0001,
        latency_ms=1000,
        exposure_fraction=0.1,
        cooldown_seconds=60,
        entry_expiry_after_submission_ms=2000,
        validation_days=[p.parent.name for p in paths[2:-1]],
        test_day=paths[-1].parent.name,
        selection=">=10 trades; aggregate net >0; fixed-schedule costs x1.5 >0; >=2 profitable folds; rank by total net",
        failure_policy="Audit best active candidate even if none qualifies; never call cash a profitable model",
        validation="Expanding forward folds, label-interval purge and 60s pre-validation gap; not CPCV",
        known_limits=[
            "All seven days have previously been inspected; test is a chronological audit, not fresh evidence",
            "No funding/borrow/market impact/partial fills; shorting assumes availability",
            "Recorded exchange timestamps, no reception times or order IDs; no certified live latency",
            "Cost stress holds decision and exit schedule fixed",
            "DSR not estimated from four daily validation observations",
        ],
        versions=dict(sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__),
        source_hashes=file_hashes(source_files),
    )
    # This file exists before any labels, fits, or evaluation returns are inspected.
    write_json(output / "preregistration.json", prereg)
    day_data = {}
    schema = None
    for path in paths[:-1]:
        bars, execution, quality = prepare_day(path, cache_root)
        groups, names, count = build_events(bars, execution)
        if schema is not None and names != schema:
            raise ValueError("Feature schema changed across days")
        schema = names
        day_data[path.parent.name] = dict(groups=groups, execution=execution, quality=quality)
        print(
            f"Prepared {path.parent.name}: {count} CUSUM events; {sum(len(g['events']) for g in groups.values())} labels",
            flush=True,
        )
    names = [p.parent.name for p in paths]
    base_names = [f"{family}_{h}" for family in FAMILIES for h in HORIZONS]
    candidates = [
        dict(name=f"{base}_{variant}", base=base, variant=variant, folds=[])
        for base in base_names
        for variant in VARIANTS
    ]
    for fold in range(2, len(paths) - 1):
        valid_day = names[fold]
        execution = day_data[valid_day]["execution"]
        cutoff = int(execution.index[0])
        for base in base_names:
            training = pd.concat(
                [day_data[d]["groups"][base]["events"] for d in names[:fold]], ignore_index=True
            )
            training = purged_training(training, cutoff)
            model = fit_meta(training, schema)
            events = day_data[valid_day]["groups"][base]["events"]
            probs = meta_scores(model, events, schema)
            for candidate in [c for c in candidates if c["base"] == base]:
                scores = None if candidate["variant"] == "primary" else probs
                threshold = 0.0 if scores is None else threshold_for(candidate["variant"])
                result = evaluate(events, execution, scores, threshold)
                stress = evaluate(events, execution, scores, threshold, stress=True)
                record = dict(
                    day=valid_day,
                    train_days=names[:fold],
                    training_events=len(training),
                    model_fitted=model is not None,
                    metrics=result["metrics"],
                    stress=stress["metrics"],
                )
                candidate["folds"].append(record)
                save_portfolio(
                    output, f"validation_{valid_day}_{candidate['name']}", result, execution
                )
        print(f"Completed walk-forward fold {valid_day}", flush=True)
    for candidate in candidates:
        candidate["aggregate"] = aggregate(candidate["folds"])
    selected, qualified = choose_active(candidates)
    write_json(
        output / "selection.json",
        dict(
            selected=selected["name"],
            qualified_on_validation=qualified,
            candidates=candidates,
            feature_names=schema,
            bootstrap=day_block_interval(selected["folds"]),
        ),
    )
    # Only now prepare/evaluate the last day; selection cannot use its labels.
    path = paths[-1]
    bars, execution, quality = prepare_day(path, cache_root)
    groups, names_test, count = build_events(bars, execution)
    if names_test != schema:
        raise ValueError("Test schema mismatch")
    training = pd.concat(
        [day_data[d]["groups"][selected["base"]]["events"] for d in names[:-1]], ignore_index=True
    )
    training = purged_training(training, int(execution.index[0]))
    model = fit_meta(training, schema)
    if model is not None:
        joblib.dump(
            dict(model=model, features=schema, base=selected["base"], variant=selected["variant"]),
            output / "selected_meta.joblib",
        )
    events = groups[selected["base"]]["events"]
    scores = None if selected["variant"] == "primary" else meta_scores(model, events, schema)
    threshold = 0.0 if scores is None else threshold_for(selected["variant"])
    result = evaluate(events, execution, scores, threshold)
    stress = evaluate(events, execution, scores, threshold, stress=True)
    primary = evaluate(events, execution)
    save_portfolio(output, "test", result, execution)
    save_portfolio(output, "test_primary_comparison", primary, execution)
    summary = dict(
        selected=selected["name"],
        qualified_on_validation=qualified,
        candidates=candidates,
        test_day=path.parent.name,
        test=result["metrics"],
        test_cost_stress=stress["metrics"],
        test_unfiltered_primary=primary["metrics"],
        bootstrap=day_block_interval(selected["folds"]),
        active_and_positive_in_test=result["metrics"]["trades"] > 0
        and result["metrics"]["net_pnl"] > 0,
        data_quality={d: v["quality"] for d, v in day_data.items()} | {path.parent.name: quality},
        status="Exploratory chronological audit; no claim of a proven live edge",
    )
    write_json(output / "results.json", summary)
    pd.DataFrame([dict(candidate=c["name"], **c["aggregate"]) for c in candidates]).sort_values(
        "net_pnl", ascending=False
    ).to_csv(output / "leaderboard.csv", index=False)
    write_report(output, summary)
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "selected",
                    "qualified_on_validation",
                    "test",
                    "test_cost_stress",
                    "bootstrap",
                )
            },
            indent=2,
        )
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw_root", default="data/raw_merged/BTCUSDT")
    parser.add_argument("--output", default="reports/02_afml_events/afml_events_new")
    parser.add_argument("--cache", default="research_cache/events_v1")
    args = parser.parse_args()
    run(args.raw_root, args.output, args.cache)
