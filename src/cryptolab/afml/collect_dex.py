"""Prospective public Solana-pool observations. No wallet, orders or profit claims.

Latest profiles are a biased discovery feed, NOT all new token creations.
Once observed, tokens and the first selected pool stay in the cohort even if
they disappear from the feed. Missing pools remain explicit unknown outcomes.
"""

import argparse
import hashlib
import json
import math
import re
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

BASE = "https://api.dexscreener.com"
ADDRESS = re.compile(r"^[1-9A-HJ-NP-Za-km-z]{32,44}$")


def fetch(route):
    request_ms = time.time_ns() // 1000000
    request = urllib.request.Request(
        BASE + route, headers={"User-Agent": "ml-crypto-research/1.0 (public market observation)"}
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        payload = json.load(response)
        headers = {name: response.headers.get(name) for name in ("Date", "Age", "Cache-Control")}
    return dict(
        url=BASE + route,
        request_ms=request_ms,
        received_ms=time.time_ns() // 1000000,
        response_headers=headers,
        payload=payload,
    )


def number(value):
    try:
        n = float(value)
        return n if math.isfinite(n) and n >= 0 else None
    except (ValueError, TypeError):
        return None


def admit_profiles(cohort, profiles, observed_ms, maximum):
    deferred = []
    for profile in profiles:
        address = profile.get("tokenAddress", "")
        if profile.get("chainId") != "solana" or not ADDRESS.fullmatch(address):
            continue
        if address in cohort:
            cohort[address]["last_profile_seen_ms"] = observed_ms
        elif len(cohort) < maximum:
            cohort[address] = dict(
                first_seen_ms=observed_ms,
                last_profile_seen_ms=observed_ms,
                discovery="latest_profile; not token creation",
                pair_address=None,
                pair_first_seen_ms=None,
            )
        else:
            deferred.append(address)
    return deferred


def choose_first_pool(address, pairs):
    candidates = [
        p
        for p in pairs
        if p.get("chainId") == "solana"
        and p.get("baseToken", {}).get("address") == address
        and ADDRESS.fullmatch(p.get("pairAddress", ""))
    ]
    # This choice uses only liquidity reported when the token is first observed.
    return (
        max(
            candidates,
            key=lambda p: (number((p.get("liquidity") or {}).get("usd")) or 0, p["pairAddress"]),
        )
        if candidates
        else None
    )


def flatten(address, item, pair, observed_ms, status):
    row = dict(
        token_address=address,
        pair_address=item["pair_address"],
        first_seen_ms=item["first_seen_ms"],
        observed_ms=observed_ms,
        status=status,
        source="dexscreener",
        source_event_timestamp=None,
        execution_verified=False,
        holder_concentration=None,
        mint_authority_checked=False,
    )
    if pair is None:
        return row
    liquidity = number((pair.get("liquidity") or {}).get("usd"))
    fdv = number(pair.get("fdv"))
    volume = pair.get("volume") or {}
    transactions = (pair.get("txns") or {}).get("m5") or {}
    buys, sells = number(transactions.get("buys")), number(transactions.get("sells"))
    created = number(pair.get("pairCreatedAt"))
    row.update(
        dex=pair.get("dexId"),
        quote_address=pair.get("quoteToken", {}).get("address"),
        pair_created_ms=created,
        age_hours=(observed_ms - created) / 3600000
        if created is not None and created <= observed_ms
        else None,
        price_usd=number(pair.get("priceUsd")),
        liquidity_usd=liquidity,
        fdv_usd=fdv,
        volume_5m_usd=number(volume.get("m5")),
        volume_1h_usd=number(volume.get("h1")),
        buys_5m=buys,
        sells_5m=sells,
        buy_transaction_fraction=buys / (buys + sells)
        if buys is not None and sells is not None and buys + sells > 0
        else None,
        liquidity_fdv=liquidity / fdv if liquidity is not None and fdv else None,
        volume_liquidity_1h=number(volume.get("h1")) / liquidity
        if number(volume.get("h1")) is not None and liquidity
        else None,
        active_boosts=number((pair.get("boosts") or {}).get("active")),
    )
    return row


def batches(values, size=20):
    values = list(values)
    for i in range(0, len(values), size):
        yield values[i : i + size]


def collect_once(root, maximum=60, fetcher=fetch):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    raw = root / "raw"
    raw.mkdir(exist_ok=True)
    cohort_path = root / "cohort.json"
    cohort = json.loads(cohort_path.read_text(encoding="utf-8")) if cohort_path.exists() else {}
    for address, item in cohort.items():
        if not ADDRESS.fullmatch(address) or (
            item.get("pair_address") is not None and not ADDRESS.fullmatch(item["pair_address"])
        ):
            raise ValueError("Invalid stored cohort address")
    calls = []
    errors = []

    def call(route):
        try:
            response = fetcher(route)
            name = f"{time.time_ns()}_{len(calls)}.json"
            (raw / name).write_text(json.dumps(response, allow_nan=False), encoding="utf-8")
            calls.append(dict(route=route, raw=name, received_ms=response["received_ms"]))
            return response
        except Exception as exc:
            errors.append(dict(route=route, error=f"{type(exc).__name__}: {exc}"))
            return None

    profiles = call("/token-profiles/latest/v1")
    deferred = []
    if profiles is not None:
        if not isinstance(profiles["payload"], list):
            raise ValueError("Unexpected profile response schema")
        deferred = admit_profiles(cohort, profiles["payload"], profiles["received_ms"], maximum)
    unresolved = [address for address, item in cohort.items() if item["pair_address"] is None]
    for batch in batches(unresolved):
        response = call("/tokens/v1/solana/" + ",".join(batch))
        if response is None:
            continue
        if not isinstance(response["payload"], list):
            raise ValueError("Unexpected token-pool response schema")
        for address in batch:
            pool = choose_first_pool(address, response["payload"])
            if pool is not None:
                cohort[address]["pair_address"] = pool["pairAddress"]
                cohort[address]["pair_first_seen_ms"] = response["received_ms"]
    # Query fixed pool IDs rather than repeatedly switching to today's biggest pool.
    selected = {
        item["pair_address"]: address
        for address, item in cohort.items()
        if item["pair_address"] is not None
    }
    rows = []
    for batch in batches(selected):
        response = call("/latest/dex/pairs/solana/" + ",".join(batch))
        present = {}
        if response is not None:
            if not isinstance(response["payload"], dict) or "pairs" not in response["payload"]:
                raise ValueError("Unexpected fixed-pool response schema")
            present = {
                p["pairAddress"]: p
                for p in (response["payload"]["pairs"] or [])
                if p.get("chainId") == "solana"
            }
        observed = response["received_ms"] if response else time.time_ns() // 1000000
        for pair_address in batch:
            address = selected[pair_address]
            pair = present.get(pair_address)
            if pair is not None and pair.get("baseToken", {}).get("address") != address:
                pair = None
                status = "unexpected_base_token"
            else:
                status = (
                    "observed"
                    if pair is not None
                    else ("request_failed" if response is None else "pool_missing")
                )
            rows.append(flatten(address, cohort[address], pair, observed, status))
    for address, item in cohort.items():
        if item["pair_address"] is None:
            rows.append(
                flatten(address, item, None, time.time_ns() // 1000000, "no_base_pool_observed")
            )
    # Atomic replacement of the cohort; observations and request history only append.
    temporary = root / "cohort.pending.json"
    temporary.write_text(json.dumps(cohort, indent=2), encoding="utf-8")
    temporary.replace(cohort_path)
    with (root / "observations.jsonl").open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
    result = dict(
        observed_at=datetime.now(UTC).isoformat(),
        cohort_size=len(cohort),
        rows=len(rows),
        present=sum(r["status"] == "observed" for r in rows),
        deferred_new_tokens=deferred,
        calls=calls,
        errors=errors,
    )
    with (root / "polls.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(result) + "\n")
    return result


def run(root, polls=1, interval=60, maximum=60):
    if not 1 <= polls <= 10000 or interval < 15 or not 1 <= maximum <= 200:
        raise ValueError("Require 1..10000 polls, >=15s interval, 1..200 tracked tokens")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "collection_contract.json"
    contract = dict(
        discovery="Latest public Solana profiles, biased sample; not all minted tokens or an exhaustive rug-pull dataset",
        membership="Retain all admitted tokens and their first selected pool; missing is explicit, never a zero return",
        pool_choice="Largest reported base-token liquidity at first successful observation; never switch retrospectively",
        publication="Features available at local response reception; provider event freshness is unknown",
        max_tokens=maximum,
        trading=False,
        credentials=False,
        profit_estimates=False,
        limitations=[
            "No historical reconstruction from current popularity",
            "No holder concentration or authority verification",
            "Reported activity can include wash trading; tx count is not signed dollar flow",
            "No executable swap quotes, network/priority fees, MEV, transfer taxes or exitability checks",
        ],
    )
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != contract:
            raise ValueError("Collection settings changed; use a new cohort directory")
    else:
        manifest.write_text(json.dumps(contract, indent=2), encoding="utf-8")
    with (root / "runs.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                dict(
                    started_at=datetime.now(UTC).isoformat(),
                    polls=polls,
                    interval=interval,
                    implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                )
            )
            + "\n"
        )
    success = False
    for index in range(polls):
        if index:
            time.sleep(interval)
        result = collect_once(root, maximum)
        print(
            json.dumps(
                {k: result[k] for k in ("observed_at", "cohort_size", "rows", "present", "errors")}
            ),
            flush=True,
        )
        success |= result["present"] > 0
    if not success:
        raise RuntimeError(
            "No pool observations obtained; recorded errors/missingness remain available"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/dex_observations/solana_profiles_v1")
    parser.add_argument("--polls", type=int, default=1)
    parser.add_argument("--interval", type=float, default=60)
    parser.add_argument("--max-tokens", type=int, default=60)
    args = parser.parse_args()
    run(args.output, args.polls, args.interval, args.max_tokens)
