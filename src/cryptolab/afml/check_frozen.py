"""One chronological diagnostic of the frozen retail model on already-seen 2026.

This is NOT a new independent holdout. There is no fitting or candidate search.
"""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from cryptolab.afml.candle_engine import CandleCosts, evaluate_candles, load_months, make_events
from cryptolab.afml.market_context import context_features
from cryptolab.afml.retail_wallet import MarketRules, replay
from cryptolab.afml.run_candles import block_bootstrap, save, stamp
from cryptolab.afml.run_events import write_json
from cryptolab.afml.run_expected_value import predict_model


def run(research_dir, snapshot_path):
    root = Path(research_dir)
    output = root / "retrospective_2026"
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Preserve this diagnostic; no rerun over existing artifacts")
    output.mkdir(parents=True, exist_ok=True)
    path = root / "model.joblib"
    model_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    artifact = joblib.load(path)
    if artifact["train_end"] != stamp("2026-01-01"):
        raise ValueError("Expected a model trained strictly before 2026")
    selected = artifact["selected"]
    costs = CandleCosts(**artifact["costs"])
    write_json(
        output / "preregistration.json",
        dict(
            model_sha256=model_hash,
            selected=selected["name"],
            evaluation="2026 Jan-Sep already inspected in prior research; chronological diagnostic, NOT an independent test",
            refit=False,
            new_parameter_search=False,
            threshold=selected["threshold"],
            costs=asdict(costs),
            wallet_capitals=[100, 200],
            wallet_fractions=[0.1, 0.5, 1.0],
            absolute_drawdown_request=45,
        ),
    )
    months = pd.period_range("2023-01", "2026-09", freq="M").astype(str).tolist()
    btc = load_months(Path("data/public_klines/BTCUSDT/5m"), months)
    eth = load_months(Path("data/public_klines/ETHUSDT/5m"), months)
    context = context_features(btc, eth)
    family, horizon = selected["base"].rsplit("_", 1)
    groups, _, _ = make_events(btc, families=(family,), horizons=(int(horizon),), costs=costs)
    events = groups[selected["base"]]
    events[list(context.columns)] = context.iloc[events.decision_i.to_numpy(dtype=int)].to_numpy()
    start, end = stamp("2026-01-01"), stamp("2026-10-01")
    events = events.loc[
        (events.decision_ms >= start)
        & np.isfinite(events[artifact["features"]].to_numpy(dtype=float)).all(axis=1)
    ]
    scores = predict_model(artifact["model"], events, artifact["features"], artifact["kind"])
    result = evaluate_candles(events, btc, scores, selected["threshold"], start, end, costs=costs)
    stress = evaluate_candles(
        events, btc, scores, selected["threshold"], start, end, stress=True, costs=costs
    )
    primary = evaluate_candles(events, btc, start_ms=start, end_ms=end, costs=costs)
    for label, part in [("model", result), ("stress", stress), ("primary", primary)]:
        save(output, label, part)
    snapshot = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
    rules = MarketRules.from_symbol(
        snapshot["spot"]["BTCUSDT"]["exchange_info"]["data"]["symbols"][0]
    )
    wallets = []
    for capital in (100.0, 200.0):
        for fraction in (0.1, 0.5, 1.0):
            wallet = replay(
                result["ledger"], btc, rules, capital, fraction, costs.fee, 45.0, start, end
            )
            wallets.append(wallet["metrics"])
            name = f"wallet_{capital:g}_{fraction:g}"
            wallet["ledger"].to_csv(output / f"{name}_ledger.csv", index=False)
            wallet["equity"].to_parquet(output / f"{name}_equity.parquet", index=False)
            wallet["rejections"].to_csv(output / f"{name}_rejections.csv", index=False)
    bootstrap = block_bootstrap(result["equity"])
    bootstrap["interpretation"] = (
        "Chronological diagnostic on previously inspected prices; not a new independent test or search-adjusted interval."
    )
    assert hashlib.sha256(path.read_bytes()).hexdigest() == model_hash
    summary = dict(
        selected=selected["name"],
        model_sha256=model_hash,
        model=result["metrics"],
        stress=stress["metrics"],
        primary=primary["metrics"],
        wallets=wallets,
        bootstrap=bootstrap,
        independent_evaluation=False,
        new_fit=False,
        note="No change to the selected model, thresholds or strategy after this diagnostic.",
    )
    write_json(output / "results.json", summary)
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=2, cols=1, subplot_titles=("2026: equity of the frozen model", "Monthly result")
    )
    for name, part in [("Model", result), ("Costs x1.5", stress), ("Unfiltered signal", primary)]:
        frame = part["equity"].iloc[::12]
        fig.add_trace(
            go.Scatter(x=pd.to_datetime(frame.timestamp, unit="ms"), y=frame.equity, name=name),
            row=1,
            col=1,
        )
    monthly = result["metrics"]["monthly_pnl"]
    fig.add_trace(go.Bar(x=list(monthly), y=list(monthly.values()), name="PnL"), row=2, col=1)
    fig.update_layout(
        template="plotly_dark",
        height=850,
        title=f"{selected['name']}<br><sup>Retrospective 2026 diagnostic on known data; no refit; NOT a new independent test.</sup>",
    )
    fig.write_html(str(output / "report.html"), include_plotlyjs=True)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research", required=True)
    parser.add_argument("--snapshot", required=True)
    args = parser.parse_args()
    run(args.research, args.snapshot)
