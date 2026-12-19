"""Download public Binance 5m spot candles and verify published SHA256s."""

import argparse
import hashlib
import json
import re
import urllib.request
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trades",
    "taker_buy_volume",
    "taker_buy_quote_volume",
    "ignore",
]
BASE = "https://data.binance.vision/data/spot/monthly/klines/"


def normalize_candles(frame, month):
    frame = frame.copy()
    # Official spot archive switched to microseconds in January 2025.
    factor = 1000 if int(frame.open_time.iloc[0]) > 10**14 else 1
    for key in ("open_time", "close_time"):
        frame[key] = frame[key].astype(np.int64) // factor
    times = pd.to_datetime(frame.open_time, unit="ms", utc=True)
    if not (times.dt.strftime("%Y-%m") == month).all():
        raise ValueError("Archive contains timestamps outside requested month")
    if not frame.open_time.is_monotonic_increasing or frame.open_time.duplicated().any():
        raise ValueError("Non-monotonic or duplicate candles")
    prices = frame[["open", "high", "low", "close"]].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Invalid candle prices")
    if (
        (frame.high < frame[["open", "close"]].max(axis=1)).any()
        or (frame.low > frame[["open", "close"]].min(axis=1)).any()
        or (frame.high < frame.low).any()
    ):
        raise ValueError("Invalid OHLC ordering")
    volumes = frame[
        ["volume", "quote_volume", "taker_buy_volume", "taker_buy_quote_volume", "trades"]
    ].to_numpy(dtype=float)
    if not np.isfinite(volumes).all() or (volumes < 0).any():
        raise ValueError("Invalid volume")
    if (
        (frame.taker_buy_volume > frame.volume + 1e-8).any()
        or (frame.taker_buy_quote_volume > frame.quote_volume + 1e-6).any()
        or (frame.trades % 1 != 0).any()
    ):
        raise ValueError("Invalid taker volume or trade count")
    if (frame.open_time % 300000 != 0).any():
        raise ValueError("Candle opens are not aligned to the five-minute grid")
    duration = frame.close_time - frame.open_time
    if ((duration < 0) | (duration > 299999)).any():
        raise ValueError("Invalid candle duration")
    # Exchange interruptions can produce shortened candles. Preserve this audit
    # count and leave a gap rather than treating partial bars as five full minutes.
    incomplete = int((duration != 299999).sum())
    frame = frame.loc[duration == 299999].drop(columns="ignore")
    frame.attrs["incomplete_candles_dropped"] = incomplete
    return frame


def download(start="2023-01", end="2026-09", root=None, symbol="BTCUSDT"):
    if not re.fullmatch(r"[A-Z0-9]{5,20}", symbol):
        raise ValueError("Invalid symbol")
    base = f"{BASE}{symbol}/5m/"
    root = Path(root) if root is not None else Path("data/public_klines") / symbol / "5m"
    root.mkdir(parents=True, exist_ok=True)
    records = []
    for month in pd.period_range(start, end, freq="M").astype(str):
        name = f"{symbol}-5m-{month}.zip"
        target = root / name
        checksum_path = root / (name + ".CHECKSUM")
        if checksum_path.exists():
            checksum = checksum_path.read_text().split()[0]
        else:
            with urllib.request.urlopen(base + name + ".CHECKSUM", timeout=30) as response:
                text = response.read().decode("utf-8")
            checksum = text.split()[0]
            checksum_path.write_text(text, encoding="utf-8")
        if target.exists():
            payload = target.read_bytes()
        else:
            with urllib.request.urlopen(base + name, timeout=60) as response:
                payload = response.read()
        actual = hashlib.sha256(payload).hexdigest()
        if actual != checksum:
            raise ValueError(f"Checksum mismatch: {name}")
        if not target.exists():
            target.write_bytes(payload)
        with ZipFile(BytesIO(payload)) as archive:
            members = archive.namelist()
            if len(members) != 1 or not members[0].endswith(".csv"):
                raise ValueError("Unexpected archive members")
            with archive.open(members[0]) as handle:
                frame = pd.read_csv(handle, header=None, names=COLUMNS)
        frame = normalize_candles(frame, month)
        frame.to_parquet(root / f"{month}.parquet", index=False)
        records.append(
            dict(
                month=month,
                rows=len(frame),
                sha256=actual,
                url=base + name,
                incomplete_candles_dropped=frame.attrs["incomplete_candles_dropped"],
                gaps=int((frame.open_time.diff().dropna() != 300000).sum()),
            )
        )
        print(f"Verified {month}: {len(frame):,} candles", flush=True)
        (root / "manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2023-01")
    parser.add_argument("--end", default="2026-09")
    parser.add_argument("--symbol", default="BTCUSDT")
    args = parser.parse_args()
    download(args.start, args.end, symbol=args.symbol)
