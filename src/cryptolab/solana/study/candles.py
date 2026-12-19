"""OHLCV candles of every cohort pool from CoinGecko's on-chain API: ``python -m cryptolab.solana.study.candles``.

For each pool (oldest week first, cohort order within a week) two series are downloaded, with
``t0`` the migration ``blockTime`` and ``now`` the moment of the download:

* ``15s``: ``timeframe=second``, ``aggregate=15``, the first four hours, ``ts`` in
  ``[t0 - 60, t0 + 14,400)``; one call is enough (at most 960 candles);
* ``1m``: ``timeframe=minute``, ``aggregate=1``, up to ``fin = min(t0 + 14 days, now)``, ``ts`` in
  ``[t0 - 60, fin)``, paged backwards with ``before_timestamp`` (at most 25 calls per pool; if
  that is not enough the pool is marked ``minute_truncated`` and the series is complete only
  from ``minute_series_from`` to ``fin``).

Outputs in ``<data_root>/puerta_a/candles``:

* ``raw/{pool}/{15s|1m}_{n}.json.gz``: every response as received, with the reception time and
  the call parameters (never the key);
* ``{pool}.parquet``: ``kind, ts, open, high, low, close, volume`` sorted by kind and ``ts``;
* ``{pool}.meta.json``: ``t0``, ``fin``, ``fetched_at`` (UTC), calls and candles per kind,
  ``second_complete``, ``minute_complete``, ``minute_truncated``, ``observed_until`` (= ``fin``)
  and ``status`` (``complete`` or ``error``);
* ``calls.jsonl``: one line per HTTP attempt (append-only), the source of the call budget.

Resumable: a pool whose meta says ``complete`` is never requested again; an unfinished pool
continues from its saved raw pages. Rate: at most one call every 2.4 s. HTTP 429 waits 60 s and
retries, five in a row end the run ("cuota agotada"). The hard budget is 9,000 calls. Nothing
here computes or reports a price outcome: only counts.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from cryptolab.config import require_secret
from cryptolab.solana.study.cohort import WEEKS

BASE_URL = "https://api.coingecko.com/api/v3/onchain"
USER_AGENT = "research-client/1.0 (read-only; no trading)"
KEY_HEADER = "x-cg-demo-api-key"

PAGE_LIMIT = 1_000
SECOND_WINDOW = 14_400  # four hours of 15 s candles
MINUTE_WINDOW = 14 * 86_400  # fourteen days of 1 min candles
LOOKBACK = 60  # keep candles from t0 - 60 s
MAX_MINUTE_CALLS = 25
CALL_BUDGET = 9_000
MIN_INTERVAL = 2.4  # seconds between calls: 25 per minute at most
RATE_LIMIT_WAIT = 60.0
MAX_RATE_LIMITED = 5  # 429 in a row that end the run
MAX_ERRORS = 4  # retries of a network error or HTTP 5xx

log = logging.getLogger("cryptolab.solana.study.candles")

# (status, decoded body). Raises OSError/ValueError on network or decoding problems.
Transport = Callable[[str, Mapping[str, Any], Mapping[str, str], float], tuple[int, Any]]


class CandleFailure(Exception):
    """A request failed persistently. The message never contains the key."""


class QuotaExhausted(Exception):
    """Five HTTP 429 in a row: the run ends in an orderly way."""


class BudgetReached(Exception):
    """The hard call budget would be exceeded by the next attempt."""


def urllib_transport(
    url: str, params: Mapping[str, Any], headers: Mapping[str, str], timeout: float
) -> tuple[int, Any]:
    """GET ``url`` with ``params``; return (HTTP status, decoded JSON body)."""
    request = urllib.request.Request(
        f"{url}?{urllib.parse.urlencode(params)}", headers=dict(headers)
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        try:
            text = error.read(2_000).decode("utf-8", "replace")
        except OSError:
            text = ""
        try:
            return error.code, json.loads(text)
        except ValueError:
            return error.code, {"text": text[:300]}


class CallLog:
    """Append-only ``calls.jsonl``: one line per HTTP attempt."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.total = 0
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    json.loads(line)
                except ValueError:
                    continue
                self.total += 1

    def add(self, *, pool: str, kind: str, http: int | None, error: str | None = None) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        item: dict[str, Any] = {
            "utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "pool": pool,
            "kind": kind,
            "http": http,
        }
        if error:
            item["error"] = error
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(item) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self.total += 1


class CoinGeckoClient:
    """One request at a time, at most one every ``min_interval`` seconds.

    The key travels in a header and is held in closures, so it appears in no URL, repr,
    exception or file. Every HTTP attempt is written to the :class:`CallLog` and counts toward
    the budget (rate-limited and failed attempts too).
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        transport: Transport | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        min_interval: float = MIN_INTERVAL,
        timeout: float = 60.0,
        rate_limit_wait: float = RATE_LIMIT_WAIT,
        max_rate_limited: int = MAX_RATE_LIMITED,
        max_errors: int = MAX_ERRORS,
    ) -> None:
        key = api_key if api_key is not None else require_secret("COINGECKO_API_KEY")
        self._headers: Callable[[], dict[str, str]] = lambda: {
            KEY_HEADER: key,
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        }
        self.secret_values: Callable[[], list[str]] = lambda: [key]
        self._transport = transport or urllib_transport
        self._clock, self._sleep = clock, sleep
        self._min_interval, self._timeout = min_interval, timeout
        self._rate_limit_wait = rate_limit_wait
        self._max_rate_limited, self._max_errors = max_rate_limited, max_errors
        self._last: float | None = None
        self._limited_streak = 0

    def __repr__(self) -> str:
        return "CoinGeckoClient()"

    def _pace(self) -> None:
        if self._last is not None:
            wait = self._min_interval - (self._clock() - self._last)
            if wait > 0:
                self._sleep(wait)
        self._last = self._clock()

    def ohlcv(
        self,
        *,
        pool: str,
        kind: str,
        timeframe: str,
        aggregate: int,
        before_timestamp: int,
        call_log: CallLog,
        budget: int,
        limit: int = PAGE_LIMIT,
    ) -> tuple[int, Any]:
        """One page of candles: ``(200, body)``, or ``(401, body)`` for the 180-day limit.

        Raises :class:`QuotaExhausted`, :class:`BudgetReached` or :class:`CandleFailure`.
        """
        url = f"{BASE_URL}/networks/solana/pools/{pool}/ohlcv/{timeframe}"
        params = {
            "aggregate": aggregate,
            "limit": limit,
            "currency": "token",
            "before_timestamp": before_timestamp,
        }
        errors = 0
        while True:
            if call_log.total >= budget:
                raise BudgetReached
            self._pace()
            reason: str
            try:
                status, body = self._transport(url, params, self._headers(), self._timeout)
            except (OSError, TimeoutError, ValueError) as error:
                # Only the exception type: its text might quote a header.
                reason = type(error).__name__
                call_log.add(pool=pool, kind=kind, http=None, error=reason)
            else:
                call_log.add(pool=pool, kind=kind, http=status)
                if status == 429:
                    self._limited_streak += 1
                    if self._limited_streak >= self._max_rate_limited:
                        self._limited_streak = 0
                        raise QuotaExhausted
                    self._sleep(self._rate_limit_wait)
                    continue
                self._limited_streak = 0
                if status == 200:
                    return status, body
                if status == 401 and "180 days" in json.dumps(body):
                    return status, body
                if status < 500:
                    raise CandleFailure(f"{kind}: HTTP {status}")
                reason = f"HTTP {status}"
            errors += 1
            if errors > self._max_errors:
                raise CandleFailure(f"{kind}: {reason} after {errors} attempts")
            self._sleep(2.0 * 2 ** (errors - 1))


# --------------------------------------------------------------------------- one pool

COLUMNS = ("kind", "ts", "open", "high", "low", "close", "volume")
SCHEMA = pa.schema(
    [
        ("kind", pa.string()),
        ("ts", pa.int64()),
        ("open", pa.float64()),
        ("high", pa.float64()),
        ("low", pa.float64()),
        ("close", pa.float64()),
        ("volume", pa.float64()),
    ]
)


@dataclass
class KindResult:
    """What one series of one pool produced (counts and states only)."""

    kind: str
    rows: dict[int, list[float]] = field(default_factory=dict)
    calls: int = 0
    state: str = "complete"  # complete | truncated | unavailable_180d
    series_from: int | None = None
    upper: int = 0  # exclusive end of the candles kept: ``before_timestamp`` of the first call


def _page_path(raw_dir: Path, kind: str, number: int) -> Path:
    return raw_dir / f"{kind}_{number:04d}.json.gz"


def _load_page(raw_dir: Path, kind: str, number: int) -> dict[str, Any] | None:
    path = _page_path(raw_dir, kind, number)
    if not path.exists():
        return None
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _save_page(raw_dir: Path, kind: str, number: int, record: Mapping[str, Any]) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = _page_path(raw_dir, kind, number)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as handle:
        json.dump(record, handle)
    os.replace(tmp, path)


def _stamps(body: Any) -> list[list[float]]:
    try:
        rows = body["data"]["attributes"]["ohlcv_list"]
        parsed = [[int(item[0])] + [float(value) for value in item[1:6]] for item in rows]
    except (KeyError, TypeError, ValueError, IndexError):
        raise CandleFailure("unexpected response shape") from None
    if any(len(item) != 6 for item in parsed):
        raise CandleFailure("unexpected response shape")
    return parsed


def fetch_kind(
    client: CoinGeckoClient,
    *,
    pool: str,
    kind: str,
    timeframe: str,
    aggregate: int,
    t0: int,
    first_before: Callable[[], int],
    max_calls: int,
    raw_dir: Path,
    call_log: CallLog,
    budget: int,
    now: Callable[[], float],
    paged: bool = True,
    stop_on_short_page: bool = False,
) -> KindResult:
    """Download (or replay from ``raw_dir``) one series, paging backwards.

    ``first_before`` gives ``before_timestamp`` of the first call (a saved first page keeps its
    own, so a resumed pool does not move its end), which is also the exclusive upper bound of
    the candles kept. Paging ends when the oldest candle reaches ``t0`` or a page is empty;
    after ``max_calls`` pages the series is ``truncated``. A page with fewer than 1,000
    candles does not end it (the real API returns short pages with older candles behind them,
    measured 2026-11-11) unless ``stop_on_short_page`` asks for that literal rule. Without
    ``paged`` one call is the whole series.
    """
    result = KindResult(kind)
    before = 0
    for number in range(max_calls):
        page = _load_page(raw_dir, kind, number)
        if number == 0:
            before = int(page["params"]["before_timestamp"]) if page else first_before()
            result.upper = before
        if page is None:
            status, body = client.ohlcv(
                pool=pool,
                kind=kind,
                timeframe=timeframe,
                aggregate=aggregate,
                before_timestamp=before,
                call_log=call_log,
                budget=budget,
            )
            page = {
                "received_at": datetime.fromtimestamp(now(), UTC).isoformat(timespec="seconds"),
                "params": {
                    "pool": pool,
                    "timeframe": timeframe,
                    "aggregate": aggregate,
                    "limit": PAGE_LIMIT,
                    "currency": "token",
                    "before_timestamp": before,
                },
                "http_status": status,
                "body": body,
            }
            _save_page(raw_dir, kind, number, page)
        elif int(page["params"]["before_timestamp"]) != before:
            raise CandleFailure(f"{kind}: saved page {number} does not follow the series")
        result.calls += 1
        if page["http_status"] == 401:
            result.state = "unavailable_180d"
            break
        rows = _stamps(page["body"])
        for item in rows:
            if t0 - LOOKBACK <= item[0] < result.upper:
                result.rows.setdefault(item[0], item)
        oldest = min((item[0] for item in rows), default=None)
        if (
            not paged
            or oldest is None
            or oldest <= t0
            or oldest >= before
            or (stop_on_short_page and len(rows) < PAGE_LIMIT)
        ):
            break
        before = oldest
    else:
        result.state = "truncated"
    if result.rows:
        result.series_from = min(result.rows)
    return result


def _write_parquet(out_dir: Path, pool: str, results: Iterable[KindResult]) -> None:
    records = [
        {
            "kind": result.kind,
            "ts": ts,
            "open": item[1],
            "high": item[2],
            "low": item[3],
            "close": item[4],
            "volume": item[5],
        }
        for result in results
        for ts, item in result.rows.items()
    ]
    records.sort(key=lambda record: (record["kind"], record["ts"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f"{pool}.parquet.tmp"
    pq.write_table(pa.Table.from_pylist(records, schema=SCHEMA), tmp)
    os.replace(tmp, out_dir / f"{pool}.parquet")


def _write_meta(out_dir: Path, pool: str, meta: Mapping[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f"{pool}.meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, out_dir / f"{pool}.meta.json")


def _utc(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, UTC).isoformat(timespec="seconds")


def download_pool(
    client: CoinGeckoClient,
    entry: Mapping[str, Any],
    week: str,
    out_dir: Path,
    call_log: CallLog,
    budget: int,
    now: Callable[[], float],
    stop_on_short_page: bool = False,
) -> dict[str, Any]:
    """Download both series of a pool and write its parquet and meta; return the meta.

    Raises :class:`QuotaExhausted` and :class:`BudgetReached` (saved pages stay for the next
    run) and :class:`CandleFailure` (the caller records the error).
    """
    pool, t0 = entry["pool"], int(entry["block_time"])
    raw_dir = out_dir / "raw" / pool
    common = dict(pool=pool, t0=t0, raw_dir=raw_dir, call_log=call_log, budget=budget, now=now)
    second = fetch_kind(
        client,
        kind="15s",
        timeframe="second",
        aggregate=15,
        first_before=lambda: t0 + SECOND_WINDOW,
        max_calls=1,
        paged=False,
        **common,
    )

    def minute_before() -> int:
        return min(t0 + MINUTE_WINDOW, int(now()))

    minute = fetch_kind(
        client,
        kind="1m",
        timeframe="minute",
        aggregate=1,
        first_before=minute_before,
        max_calls=MAX_MINUTE_CALLS,
        stop_on_short_page=stop_on_short_page,
        **common,
    )
    fin = minute.upper
    fetched = now()
    _write_parquet(out_dir, pool, [second, minute])
    meta = {
        "pool": pool,
        "week": week,
        "t0": t0,
        "fin": fin,
        "observed_until": fin,
        "second_end": t0 + SECOND_WINDOW,
        "fetched_at": _utc(fetched),
        "calls": {"15s": second.calls, "1m": minute.calls},
        "candles": {"15s": len(second.rows), "1m": len(minute.rows)},
        "second_state": second.state,
        "minute_state": minute.state,
        # The four-hour window is complete only if it had already ended at the download.
        "second_complete": second.state == "complete" and t0 + SECOND_WINDOW <= fetched,
        "minute_complete": minute.state == "complete",
        "minute_truncated": minute.state == "truncated",
        "minute_series_from": minute.series_from,
        "second_series_from": second.series_from,
        "status": "complete",
    }
    _write_meta(out_dir, pool, meta)
    return meta


# --------------------------------------------------------------------------- run


def _meta_status(out_dir: Path, pool: str) -> str | None:
    path = out_dir / f"{pool}.meta.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("status")
    except ValueError:
        return None


def run_candles(
    client: CoinGeckoClient | None,
    *,
    cohort_path: Path,
    out_dir: Path,
    weeks: Iterable[str] = WEEKS,
    max_pools: int | None = None,
    dry_run: bool = False,
    call_budget: int = CALL_BUDGET,
    now: Callable[[], float] = time.time,
    max_consecutive_errors: int = 10,
    stop_on_short_page: bool = False,
) -> dict[str, Any]:
    """Download what is missing for the pools of ``weeks``; resumable by pool.

    Returns counts only: pool statuses, calls, why the run stopped (``None``, ``quota``,
    ``budget`` or ``errors``). ``max_pools`` limits the pools started in this run.
    """
    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
    selected = set(weeks)
    calls = CallLog(out_dir / "calls.jsonl")
    statuses: dict[str, str] = {}
    plan: list[dict[str, Any]] = []
    stopped: str | None = None
    message = ""
    started = consecutive = 0
    try:
        for week in sorted(cohort["weeks"]):
            if week not in selected:
                continue
            for entry in cohort["weeks"][week]["pools"]:
                pool = entry["pool"]
                if _meta_status(out_dir, pool) == "complete":
                    statuses[pool] = "complete"
                    continue
                statuses[pool] = "error" if _meta_status(out_dir, pool) == "error" else "pending"
                if max_pools is not None and started >= max_pools:
                    continue
                if dry_run:
                    kinds = (
                        ["1m"] if _load_page(out_dir / "raw" / pool, "15s", 0) else ["15s", "1m"]
                    )
                    plan.append({"week": week, "pool": pool, "kinds": kinds})
                    started += 1
                    continue
                assert client is not None
                started += 1
                log.info("downloading pool", extra={"week": week, "pool": pool})
                try:
                    meta = download_pool(
                        client, entry, week, out_dir, calls, call_budget, now, stop_on_short_page
                    )
                except CandleFailure as error:
                    statuses[pool] = "error"
                    consecutive += 1
                    _write_meta(
                        out_dir,
                        pool,
                        {
                            "pool": pool,
                            "week": week,
                            "t0": int(entry["block_time"]),
                            "status": "error",
                            "error": str(error),
                            "fetched_at": _utc(now()),
                        },
                    )
                    log.warning("pool download failed", extra={"pool": pool, "error": str(error)})
                    if consecutive >= max_consecutive_errors:
                        stopped = "errors"
                        message = f"{consecutive} pools failed in a row: stopping"
                        raise _Stop from error
                    continue
                consecutive = 0
                statuses[pool] = "complete"
                log.info(
                    "pool written",
                    extra={
                        "pool": pool,
                        "calls": meta["calls"],
                        "candles": meta["candles"],
                        "truncated": meta["minute_truncated"],
                    },
                )
    except QuotaExhausted:
        stopped, message = "quota", "cuota agotada: five HTTP 429 in a row; rerun later"
        log.warning(message)
    except BudgetReached:
        stopped = "budget"
        message = f"call budget of {call_budget} reached ({calls.total} calls): stopping"
        log.warning(message)
    except _Stop:
        log.warning(message)
    summary: dict[str, Any] = {
        "status": dict(Counter(statuses.values())),
        "stopped": stopped,
        "message": message,
        "calls_total": calls.total,
        "call_budget": call_budget,
        "dry_run": dry_run,
    }
    if dry_run:
        summary["plan"] = plan
    return summary


class _Stop(Exception):
    """Internal: leave the loops after recording why."""


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    from cryptolab.config import load_config
    from cryptolab.logging_setup import configure_logging

    parser = argparse.ArgumentParser(
        prog="python -m cryptolab.solana.study.candles", description=__doc__.splitlines()[0]
    )
    parser.add_argument("--weeks", nargs="+", default=list(WEEKS), choices=WEEKS, metavar="WEEK")
    parser.add_argument("--max-pools", type=int, default=None, help="pools started in this run")
    parser.add_argument("--dry-run", action="store_true", help="show the plan; no requests")
    parser.add_argument(
        "--stop-on-short-page",
        action="store_true",
        help="end the 1 min series at the first page with fewer than 1,000 "
        "candles (the literal brief rule; it loses older candles)",
    )
    args = parser.parse_args(argv)

    config = load_config()
    data_root = config.paths.data_root
    client = None if args.dry_run else CoinGeckoClient()
    stamp = datetime.now(UTC).strftime("%Y%m%d")
    configure_logging(
        config.logging.level,
        log_file=data_root / config.logging.directory / f"puerta_a_candles_{stamp}.jsonl",
        secrets=client.secret_values() if client else (),
    )
    base = data_root / "puerta_a"
    summary = run_candles(
        client,
        cohort_path=base / "cohort" / "cohort.json",
        out_dir=base / "candles",
        weeks=args.weeks,
        max_pools=args.max_pools,
        dry_run=args.dry_run,
        stop_on_short_page=args.stop_on_short_page,
    )
    print(json.dumps(summary, indent=1))
    if summary["stopped"]:
        print(f"STOPPED: {summary['message']}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
