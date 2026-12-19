"""Replay a saved research selection with current filters and 100/200 USDT wallets."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cryptolab.afml.candle_engine import load_months
from cryptolab.afml.retail_wallet import MarketRules, replay
from cryptolab.afml.run_candles import stamp
from cryptolab.afml.run_events import write_json


def option_feasibility(snapshot, budget=200.0):
    now = pd.Timestamp(snapshot["captured_at"]).timestamp() * 1000
    summary = {}
    for currency, part in snapshot["options"].items():
        instruments = {i["instrument_name"]: i for i in part["instruments"]["data"]["result"]}
        rows = []
        for q in part["quotes"]["data"]["result"]:
            instrument = instruments.get(q["instrument_name"])
            bid, ask, underlying = q.get("bid_price"), q.get("ask_price"), q.get("underlying_price")
            if instrument is None or not bid or not ask or not underlying or bid <= 0 or ask < bid:
                continue
            dte = (instrument["expiration_timestamp"] - now) / 86400000
            if not (2 <= dte <= 30 and 0.9 <= instrument["strike"] / underlying <= 1.1):
                continue
            premium = ask * underlying * instrument["min_trade_amount"]
            spread = (ask - bid) / ask
            # Standard option fee assumption: 3bps underlying, capped per leg at 12.5% premium.
            fee = (min(0.0003, ask * 0.125) + min(0.0003, bid * 0.125)) / ask
            rows.append(
                dict(
                    instrument=q["instrument_name"],
                    dte=dte,
                    premium_usd=premium,
                    spread_pct=spread * 100,
                    spread_plus_fee_pct=(spread + fee) * 100,
                )
            )
        affordable = [r for r in rows if r["premium_usd"] <= budget]
        summary[currency] = dict(
            two_sided_near_atm_2_to_30_days=len(rows),
            within_budget=len(affordable),
            median_roundtrip_pct=float(np.median([r["spread_plus_fee_pct"] for r in affordable]))
            if affordable
            else None,
            minimum_contract_sizes=sorted({i["min_trade_amount"] for i in instruments.values()}),
            affordable_contracts=affordable,
        )
    return summary


def run(research_dir, snapshot_path):
    root = Path(research_dir)
    output = root / "small_account"
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Wallet audit already exists; preserve results")
    output.mkdir(parents=True, exist_ok=True)
    summary = json.loads((root / "results.json").read_text(encoding="utf-8"))
    snapshot = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
    symbol = snapshot["spot"]["BTCUSDT"]["exchange_info"]["data"]["symbols"][0]
    rules = MarketRules.from_symbol(symbol)
    selected = summary["selected"]["name"]
    ledger = pd.read_csv(root / f"{selected}_trades.csv")
    months = pd.period_range("2023-01", "2025-12", freq="M").astype(str).tolist()
    bars = load_months(Path("data/public_klines/BTCUSDT/5m"), months)
    scenarios = []
    for initial in (100.0, 200.0):
        for fraction in (0.1, 0.5, 1.0):
            result = replay(
                ledger,
                bars,
                rules,
                initial=initial,
                fraction=fraction,
                fee=0.001,
                loss_limit=45.0,
                start_ms=stamp("2025-01-01"),
                end_ms=stamp("2026-01-01"),
            )
            name = f"capital_{initial:g}_fraction_{fraction:g}"
            result["ledger"].to_csv(output / f"{name}_ledger.csv", index=False)
            result["rejections"].to_csv(output / f"{name}_rejections.csv", index=False)
            result["equity"].to_parquet(output / f"{name}_equity.parquet", index=False)
            scenarios.append(result["metrics"])
    report = dict(
        selected=selected,
        period="2025; inspected development data, no independent evaluation",
        quote_currency="USDT, not EUR; no EUR conversion, deposit/withdrawal or tax costs",
        snapshot=str(snapshot_path),
        snapshot_captured_at=snapshot["captured_at"],
        assumptions=[
            "Current exchange filters applied hypothetically to historical prices",
            "Closed-bar VWAP proxies market-order reference prices; actual exchange checks may differ",
            "Buy fee deducted in BTC; sell fee in USDT; residual BTC marked separately, not assumed liquidated",
            "One delayed market position; no leverage, borrowing, or partial fills",
            "45 USDT absolute peak drawdown requests a delayed exit and blocks entries; overshoot/rejection is possible",
            "Exposure scenarios are sensitivity analyses; they do not select a strategy or recommend an allocation",
        ],
        scenarios=scenarios,
        options_snapshot=option_feasibility(snapshot),
        option_fee_source="https://support.deribit.com/hc/en-us/articles/25944746248989-Fees",
        option_limit="One contemporaneous snapshot; inverse option premium and underlying USD valuation assumed; no historical option strategy or future return inferred",
    )
    write_json(output / "results.json", report)
    lines = [
        "# Small-account audit",
        "",
        "Development period 2025, already inspected. Amounts in USDT; not euros and not a forecast.",
        "",
        "| Capital | Exposure | Profit with inventory marked | Change in cash | Max drawdown | Trades |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in scenarios:
        lines.append(
            f"| {m['initial']:.0f} | {m['fraction']:.0%} | {m['net_marked_pnl']:+.2f} | {m['cash_change']:+.2f} | {m['max_drawdown_quote']:.2f} | {m['trades']} |"
        )
    lines += [
        "",
        "The gap between profit and cash is residual BTC, which is not force-sold below the minimum lot.",
        "Fee 0.10% per side, lot rounding, no new entries after an absolute drawdown of 45 USDT.",
        "A stop can exceed that amount. Current exchange filters do not reconstruct those of 2025.",
    ]
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(dict(selected=selected, scenarios=scenarios), indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research", required=True)
    parser.add_argument("--snapshot", required=True)
    args = parser.parse_args()
    run(args.research, args.snapshot)
