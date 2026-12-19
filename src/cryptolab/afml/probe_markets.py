"""Capture public execution constraints and quotes; no credentials or order API."""

import argparse
import json
import time
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path


def get_json(base, params=None):
    url = base + ("?" + urllib.parse.urlencode(params) if params else "")
    sent = time.time_ns() // 1000000
    with urllib.request.urlopen(url, timeout=30) as response:
        data = json.load(response)
    return dict(url=url, request_ms=sent, received_ms=time.time_ns() // 1000000, data=data)


def depth_cost(depth, notional):
    """Immediate buy then sell, consuming displayed L2; no fee/latency claim."""
    remaining = notional
    quantity = 0.0
    for price, size in depth["asks"]:
        p, q = float(price), float(size)
        spend = min(remaining, p * q)
        quantity += spend / p
        remaining -= spend
        if remaining < 1e-10:
            break
    if remaining > 1e-8:
        return dict(notional=notional, covered=False)
    unsold = quantity
    proceeds = 0.0
    for price, size in depth["bids"]:
        p, q = float(price), float(size)
        sold = min(q, unsold)
        proceeds += sold * p
        unsold -= sold
        if unsold < 1e-12:
            break
    return dict(
        notional=notional,
        covered=unsold < 1e-10,
        roundtrip_book_cost_bps=(1 - proceeds / notional) * 10000,
    )


def capture(output, symbols=("BTCUSDT", "ETHUSDT"), include_options=True):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a fresh snapshot path")
    output.parent.mkdir(parents=True, exist_ok=True)
    snapshot = dict(
        captured_at=datetime.now(UTC).isoformat(),
        spot={},
        options={},
        errors={},
        note="Public snapshot, not historical fills. No account fee/eligibility information. No orders sent.",
    )
    for symbol in symbols:
        try:
            info = get_json(
                "https://data-api.binance.vision/api/v3/exchangeInfo", {"symbol": symbol}
            )
            depth = get_json(
                "https://data-api.binance.vision/api/v3/depth", {"symbol": symbol, "limit": 20}
            )
            snapshot["spot"][symbol] = dict(
                exchange_info=info,
                depth=depth,
                execution_estimates=[depth_cost(depth["data"], v) for v in (10, 20, 100, 200)],
            )
        except Exception as exc:
            snapshot["errors"][symbol] = f"{type(exc).__name__}: {exc}"
    for currency in ("BTC", "ETH") if include_options else ():
        try:
            instruments = get_json(
                "https://www.deribit.com/api/v2/public/get_instruments",
                {"currency": currency, "kind": "option", "expired": "false"},
            )
            quotes = get_json(
                "https://www.deribit.com/api/v2/public/get_book_summary_by_currency",
                {"currency": currency, "kind": "option"},
            )
            if "result" not in instruments["data"] or "result" not in quotes["data"]:
                raise ValueError("Option API did not return result")
            snapshot["options"][currency] = dict(instruments=instruments, quotes=quotes)
        except Exception as exc:
            snapshot["errors"][currency] = f"{type(exc).__name__}: {exc}"
    output.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    print(
        json.dumps(
            dict(
                path=str(output),
                spot=list(snapshot["spot"]),
                options=list(snapshot["options"]),
                errors=snapshot["errors"],
            ),
            indent=2,
        )
    )
    if not snapshot["spot"] and not snapshot["options"]:
        raise RuntimeError("No public source reachable; inspect the saved errors")
    return snapshot


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    parser.add_argument("--skip-options", action="store_true")
    args = parser.parse_args()
    capture(args.output, args.symbols, not args.skip_options)
