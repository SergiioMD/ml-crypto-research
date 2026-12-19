"""Download a small sample of public data and run the event pipeline on it.

Downloads a few months of Binance BTCUSDT 5-minute spot candles from
data.binance.vision (each archive is checked against its published SHA256), then
builds the candle features, CUSUM events and triple-barrier outcomes used by the
experiments in experiments/02_afml_events. This is a smoke test of the pipeline on
real data, not a reproduction of the saved results: those need the full ranges
listed in experiments/02_afml_events/README.md.

Usage:
    python scripts/download_sample.py
    python scripts/download_sample.py --start 2025-01 --end 2025-06 --symbol ETHUSDT
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from cryptolab.afml.candle_engine import load_months, make_events
from cryptolab.afml.download_klines import download

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2025-01")
    parser.add_argument("--end", default="2025-03")
    parser.add_argument("--symbol", default="BTCUSDT")
    args = parser.parse_args()

    root = ROOT / "data" / "public_klines" / args.symbol / "5m"
    download(args.start, args.end, root=root, symbol=args.symbol)

    months = pd.period_range(args.start, args.end, freq="M").astype(str).tolist()
    bars = load_months(root, months)
    groups, schema, n_events = make_events(bars)
    print(f"\n{len(bars):,} candles, {len(schema)} features, {n_events:,} CUSUM events")
    print(f"{'family_horizon':<18}{'labelled':>9}{'mean net bp':>13}{'hit rate':>10}")
    for name, frame in groups.items():
        if frame.empty:
            print(f"{name:<18}{0:>9}")
            continue
        mean_bp = 1e4 * frame["net_return"].mean()
        hit = (frame["net_return"] > 0).mean()
        print(f"{name:<18}{len(frame):>9}{mean_bp:>13.1f}{hit:>10.1%}")
    print(f"\nData saved under {root}")


if __name__ == "__main__":
    main()
