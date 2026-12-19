"""Register the fixed meme study and fetch checksummed public spot/funding data."""

import argparse
import hashlib
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from cryptolab.afml.download_klines import download
from cryptolab.afml.meme_config import FUTURES, SYMBOLS, specification


def normalize_funding(frame, month):
    expected = {"calc_time", "funding_interval_hours", "last_funding_rate"}
    if not expected.issubset(frame.columns):
        raise ValueError(f"Unknown funding schema: {list(frame.columns)}")
    x = frame[list(sorted(expected))].copy()
    x["calc_time"] = pd.to_numeric(x.calc_time, errors="raise").astype(np.int64)
    if not (pd.to_datetime(x.calc_time, unit="ms", utc=True).dt.strftime("%Y-%m") == month).all():
        raise ValueError("Funding timestamps outside requested month")
    if x.calc_time.duplicated().any() or not x.calc_time.is_monotonic_increasing:
        raise ValueError("Duplicate/non-monotonic funding timestamps")
    values = x[["funding_interval_hours", "last_funding_rate"]].to_numpy(dtype=float)
    if (
        not np.isfinite(values).all()
        or (x.funding_interval_hours <= 0).any()
        or (x.funding_interval_hours > 24).any()
        or (x.last_funding_rate.abs() >= 1).any()
    ):
        raise ValueError("Invalid funding rates or intervals")
    return x


def funding(symbol, start, end):
    root = Path("data/public_funding") / symbol
    root.mkdir(parents=True, exist_ok=True)
    base = f"https://data.binance.vision/data/futures/um/monthly/fundingRate/{symbol}/"
    manifest = []
    for month in pd.period_range(start, end, freq="M").astype(str):
        name = f"{symbol}-fundingRate-{month}.zip"
        target = root / name
        check = root / (name + ".CHECKSUM")
        if not check.exists():
            with urllib.request.urlopen(base + name + ".CHECKSUM", timeout=30) as response:
                check.write_bytes(response.read())
        expected = check.read_text().split()[0]
        if target.exists():
            payload = target.read_bytes()
        else:
            with urllib.request.urlopen(base + name, timeout=60) as response:
                payload = response.read()
        actual = hashlib.sha256(payload).hexdigest()
        if actual != expected:
            raise ValueError(f"Funding checksum mismatch: {symbol} {month}")
        if not target.exists():
            target.write_bytes(payload)
        with ZipFile(BytesIO(payload)) as archive:
            if len(archive.namelist()) != 1 or not archive.namelist()[0].endswith(".csv"):
                raise ValueError("Unexpected funding archive members")
            with archive.open(archive.namelist()[0]) as source:
                frame = normalize_funding(pd.read_csv(source), month)
        frame.to_parquet(root / f"{month}.parquet", index=False)
        manifest.append(dict(month=month, rows=len(frame), sha256=actual, url=base + name))
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Funding verified: {symbol}, {len(manifest)} months", flush=True)
    return manifest


def prepare(output_dir, end="2026-09"):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "hypotheses_before_data.json"
    registered = specification()
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous["specification"] != json.loads(json.dumps(registered)):
            raise ValueError("Registered hypotheses changed; do not overwrite an experiment")
    else:
        path.write_text(
            json.dumps(
                dict(registered_at=datetime.now(UTC).isoformat(), specification=registered),
                indent=2,
            ),
            encoding="utf-8",
        )

    def acquire(symbol):
        spot = download("2023-06", end, symbol=symbol)
        derivative = funding(FUTURES[symbol], "2023-06", end)
        return dict(symbol=symbol, spot_months=len(spot), funding_months=len(derivative))

    # Four bounded network workers; this is data acquisition, not model search.
    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(acquire, SYMBOLS))
    (output / "data_acquisition.json").write_text(json.dumps(outcomes, indent=2), encoding="utf-8")
    print(json.dumps(outcomes, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="reports/02_afml_events/meme_alternative_new")
    parser.add_argument("--end", default="2026-09")
    args = parser.parse_args()
    prepare(args.output, args.end)
