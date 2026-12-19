"""Registered meme alternatives with pooled ML and settled-funding ablation."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from cryptolab.afml.event_execution import purged_training
from cryptolab.afml.meme_config import FUTURES, SYMBOLS, VARIANTS, specification
from cryptolab.afml.meme_engine import evaluate, load_universe, make_groups
from cryptolab.afml.run_candles import block_bootstrap, save, stamp
from cryptolab.afml.run_events import write_json
from cryptolab.afml.run_expected_value import fit_model, predict_model
from cryptolab.frozen import file_hashes

HERE = Path(__file__).parent


def choose(candidates):
    active = [c for c in candidates if c["metrics"]["trades"] > 0]
    if not active:
        raise RuntimeError("No active strategy; this is not a profitable experiment")
    eligible = [
        c
        for c in active
        if c["metrics"]["trades"] >= 60
        and c["positive_months"] >= 6
        and c["worst_half_pnl"] > 0
        and c["stress"]["net_pnl"] > 0
        and c["metrics"]["max_drawdown_quote"] <= 45
    ]
    return max(
        eligible or active, key=lambda c: (c["worst_half_pnl"], c["metrics"]["net_pnl"])
    ), bool(eligible)


def render(output, summary):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    ranking = sorted(summary["candidates"], key=lambda c: c["metrics"]["net_pnl"], reverse=True)
    fig = make_subplots(
        rows=3,
        cols=1,
        specs=[[{"type": "table"}], [{"type": "scatter"}], [{"type": "bar"}]],
        row_heights=[0.45, 0.30, 0.25],
        vertical_spacing=0.10,
        subplot_titles=(
            "2025: all hypotheses, one shared account",
            "2026: frozen candidate",
            "2026: monthly PnL",
        ),
    )
    fig.add_trace(
        go.Table(
            header=dict(values=["Variant", "Net USDT", "Costs x1.5", "Trades", "Worst half-year"]),
            cells=dict(
                values=[
                    [c["name"] for c in ranking],
                    [round(c["metrics"]["net_pnl"], 2) for c in ranking],
                    [round(c["stress"]["net_pnl"], 2) for c in ranking],
                    [c["metrics"]["trades"] for c in ranking],
                    [round(c["worst_half_pnl"], 2) for c in ranking],
                ]
            ),
        ),
        row=1,
        col=1,
    )
    for name, label in [
        ("test", "Candidate"),
        ("test_stress", "Costs x1.5"),
        ("test_primary", "Rule without ML"),
    ]:
        frame = pd.read_parquet(output / f"{name}_equity.parquet").iloc[::12]
        fig.add_trace(
            go.Scatter(x=pd.to_datetime(frame.timestamp, unit="ms"), y=frame.equity, name=label),
            row=2,
            col=1,
        )
    monthly = summary["test"]["monthly_pnl"]
    fig.add_trace(
        go.Bar(x=list(monthly), y=list(monthly.values()), name="PnL mensual"), row=3, col=1
    )
    status = (
        "Passes the development filter"
        if summary["qualified"]
        else "Does NOT pass the development filter"
    )
    fig.update_layout(
        template="plotly_dark",
        height=1350,
        title=f"{summary['selected']['name']} — {status}<br><sup>200 USDT, at most 50% per entry, spot; survivor selection; assumed costs and fills; shared universe.</sup>",
    )
    fig.write_html(str(output / "report.html"), include_plotlyjs=True)


def run(output_dir):
    output = Path(output_dir)
    registration = output / "hypotheses_before_data.json"
    if not registration.exists():
        raise FileNotFoundError(
            "Run cryptolab.afml.download_meme_data to register hypotheses before acquisition"
        )
    allowed = {"hypotheses_before_data.json", "data_acquisition.json"}
    if any(p.name not in allowed for p in output.iterdir()):
        raise FileExistsError(
            "Preserve existing experiment results; choose a newly registered directory"
        )
    registered = json.loads(registration.read_text(encoding="utf-8"))
    if registered["specification"] != json.loads(json.dumps(specification())):
        raise ValueError("Hypotheses differ from registration")
    sources = [
        Path(__file__),
        HERE / "meme_engine.py",
        HERE / "meme_config.py",
        HERE / "candle_engine.py",
        HERE / "run_expected_value.py",
    ]
    write_json(
        output / "implementation_before_fit.json",
        dict(
            code_hashes=file_hashes(sources),
            primary_simultaneous_priority="relative BTC 24h return / trailing daily volatility, then symbol lexicographically",
            ml_simultaneous_priority="predicted net basis points, then symbol lexicographically",
            portfolio="fractional-quantity reference; current lot filters and base-asset commissions need separate wallet audit",
            manifests={
                s: dict(
                    spot=json.loads(
                        (Path("data/public_klines") / s / "5m/manifest.json").read_text()
                    ),
                    funding=json.loads(
                        (Path("data/public_funding") / FUTURES[s] / "manifest.json").read_text()
                    ),
                )
                for s in SYMBOLS
            },
        ),
    )
    months = pd.period_range("2023-06", "2025-12", freq="M").astype(str).tolist()
    bars, btc, funding = load_universe(months)
    groups, schemas = make_groups(bars, btc, funding)
    write_json(output / "feature_schemas.json", schemas)
    start, end = stamp("2025-01-01"), stamp("2026-01-01")
    candidates = []
    audit = []
    print(f"Development groups: { {k: len(v) for k, v in groups.items()} }", flush=True)
    for base, events in groups.items():
        events.to_parquet(output / f"development_events_{base}.parquet", index=False)
        valid = events.loc[(events.decision_ms >= start) & (events.decision_ms < end)]
        for variant in VARIANTS:
            scores = None
            if variant != "primary":
                schema = schemas[variant.split("_")[1]]
                scores = pd.Series(np.nan, index=valid.index)
                for month in pd.period_range("2025-01", "2025-12", freq="M"):
                    cutoff = stamp(str(month.start_time.date()))
                    until = stamp(str((month + 1).start_time.date()))
                    train = purged_training(events, cutoff, gap_seconds=3600)
                    hold = valid.loc[(valid.decision_ms >= cutoff) & (valid.decision_ms < until)]
                    model = fit_model(train, schema, "value")
                    scores.loc[hold.index] = predict_model(model, hold, schema, "value")
                    audit.append(
                        dict(
                            base=base,
                            variant=variant,
                            month=str(month),
                            train_events=len(train),
                            validation_events=len(hold),
                            latest_train_label_ms=float(train.exit_ms.max())
                            if len(train)
                            else None,
                            cutoff_ms=cutoff - 3600000,
                            fitted=model is not None,
                        )
                    )
                prediction = valid[
                    ["symbol", "decision_ms", "exit_ms", "target", "net_return"]
                ].copy()
                prediction["predicted_net_bps"] = scores
                prediction.to_parquet(output / f"predictions_{base}_{variant}.parquet", index=False)
                scores = scores.to_numpy()
            result = evaluate(valid, bars, scores, start_ms=start, end_ms=end)
            stress = evaluate(valid, bars, scores, start_ms=start, end_ms=end, stress=True)
            monthly = result["metrics"]["monthly_pnl"]
            half = [
                sum(v for m, v in monthly.items() if (int(m[-2:]) <= 6) == first)
                for first in (True, False)
            ]
            name = f"{base}_{variant}"
            candidate = dict(
                name=name,
                base=base,
                variant=variant,
                metrics=result["metrics"],
                stress=stress["metrics"],
                positive_months=sum(v > 0 for v in monthly.values()),
                half_year_pnl=half,
                worst_half_pnl=min(half),
            )
            candidates.append(candidate)
            save(output, "validation_" + name, result)
            print(
                f"{name}: {result['metrics']['trades']} trades, {result['metrics']['net_pnl']:+.2f} USDT",
                flush=True,
            )
    selected, qualified = choose(candidates)
    write_json(
        output / "selection.json",
        dict(selected=selected, qualified=qualified, candidates=candidates, audit=audit),
    )
    model = None
    schema = None
    if selected["variant"] != "primary":
        schema = schemas[selected["variant"].split("_")[1]]
        model = fit_model(
            purged_training(groups[selected["base"]], end, gap_seconds=3600), schema, "value"
        )
        if model is None:
            raise RuntimeError("Selected model cannot be fitted")
    model_path = output / "model.joblib"
    joblib.dump(
        dict(model=model, schema=schema, selected=selected, qualified=qualified, train_end=end),
        model_path,
    )
    frozen_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    print(
        f"Frozen {selected['name']}, qualified={qualified}; opening meme 2026 outcomes now.",
        flush=True,
    )
    full_months = pd.period_range("2023-06", "2026-09", freq="M").astype(str).tolist()
    full, full_btc, full_funding = load_universe(full_months)
    family, h = selected["base"].rsplit("_", 1)
    test_groups, test_schemas = make_groups(
        full, full_btc, full_funding, families=(family,), horizons=(int(h),)
    )
    if schemas != test_schemas:
        raise ValueError("Development/test feature schemas differ")
    events = test_groups[selected["base"]]
    events = events.loc[events.decision_ms >= end]
    scores = None if model is None else predict_model(model, events, schema, "value")
    test_end = stamp("2026-10-01")
    test = evaluate(events, full, scores, start_ms=end, end_ms=test_end)
    stress = evaluate(events, full, scores, start_ms=end, end_ms=test_end, stress=True)
    primary = evaluate(events, full, start_ms=end, end_ms=test_end)
    for name, result in [("test", test), ("test_stress", stress), ("test_primary", primary)]:
        save(output, name, result)
    bootstrap = block_bootstrap(test["equity"], capital=200.0)
    bootstrap["interpretation"] = (
        "Chronological outcome evaluation for fixed meme study. Surviving-asset selection and prior knowledge of market period remain; not search-adjusted."
    )
    summary = dict(
        selected=selected,
        qualified=qualified,
        candidates=candidates,
        test=test["metrics"],
        test_stress=stress["metrics"],
        test_primary=primary["metrics"],
        bootstrap=bootstrap,
        model_sha256=frozen_hash,
        new_meme_outcomes=True,
        completely_unseen_market_period=False,
        note="Spot simulated fills, not futures PnL. Funding is a lagged signal, not cash earned. No live orders.",
    )
    assert hashlib.sha256(model_path.read_bytes()).hexdigest() == frozen_hash
    write_json(output / "results.json", summary)
    pd.DataFrame(
        [
            dict(
                name=c["name"],
                pnl=c["metrics"]["net_pnl"],
                stress=c["stress"]["net_pnl"],
                trades=c["metrics"]["trades"],
                worst_half=c["worst_half_pnl"],
            )
            for c in candidates
        ]
    ).to_csv(output / "leaderboard.csv", index=False)
    render(output, summary)
    print(
        json.dumps(
            {k: summary[k] for k in ("selected", "qualified", "test", "test_stress", "bootstrap")},
            indent=2,
        ),
        flush=True,
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="reports/02_afml_events/meme_alternative_new")
    run(parser.parse_args().output)
