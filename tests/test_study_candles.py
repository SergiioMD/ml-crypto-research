"""CoinGecko candle download: pagination, limits, resumption, pacing (no network).

All candle values are synthetic; nothing here reads or computes a price outcome.
"""

from __future__ import annotations

import gzip
import io
import json
import logging
import re
import tempfile
import unittest
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from cryptolab.logging_setup import configure_logging
from cryptolab.solana.study import candles

KEY = "secret-key-123"
T0 = 1_780_000_000
DAY = 86_400
LATER = T0 + 30 * DAY  # "now" for pools migrated long ago
URL = re.compile(r"/networks/solana/pools/(?P<pool>[^/]+)/ohlcv/(?P<timeframe>[a-z]+)$")


def row(ts: int) -> list[float]:
    """A synthetic candle; the values mean nothing."""
    return [ts, 1.0, 2.0, 0.5, 1.5, 10.0]


def body(rows: list[list[float]]) -> dict[str, Any]:
    return {
        "data": {"id": "x", "type": "ohlcv_request_response", "attributes": {"ohlcv_list": rows}},
        "meta": {"base": {}, "quote": {}},
    }


class FakeTime:
    """Fake monotonic clock whose ``sleep`` only advances it."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class FakeApi:
    """Serves synthetic series like the real endpoint: newest first, ``ts < before``."""

    def __init__(self, clock: FakeTime | None = None) -> None:
        self.series: dict[tuple[str, str], list[int]] = {}
        self.calls: list[dict[str, Any]] = []
        self.override: Callable[[int, dict[str, Any]], Any] | None = None
        self.cap: int | None = None  # the real API may return fewer candles than ``limit``
        self.clock = clock

    def add(self, pool: str, timeframe: str, stamps: list[int]) -> None:
        self.series[(pool, timeframe)] = sorted(stamps)

    def __call__(
        self, url: str, params: Mapping[str, Any], headers: Mapping[str, str], timeout: float
    ) -> tuple[int, Any]:
        found = URL.search(url)
        assert found, url
        call = {
            "pool": found["pool"],
            "timeframe": found["timeframe"],
            "params": dict(params),
            "headers": dict(headers),
            "at": self.clock.now if self.clock else None,
        }
        self.calls.append(call)
        if self.override is not None:
            result = self.override(len(self.calls), call)
            if result is not None:
                return result
        stamps = self.series.get((call["pool"], call["timeframe"]), [])
        before, limit = int(params["before_timestamp"]), int(params["limit"])
        limit = min(limit, self.cap or limit)
        chosen = [ts for ts in stamps if ts < before][-limit:]
        return 200, body([row(ts) for ts in reversed(chosen)])

    def of(self, timeframe: str, pool: str | None = None) -> list[dict[str, Any]]:
        return [
            c
            for c in self.calls
            if c["timeframe"] == timeframe and (pool is None or c["pool"] == pool)
        ]


def write_cohort(path: Path, weeks: Mapping[str, list[tuple[str, int]]]) -> None:
    document = {
        "weeks": {
            week: {
                "pools": [
                    {"pool": pool, "block_time": t0, "rank": n + 1}
                    for n, (pool, t0) in enumerate(pools)
                ]
            }
            for week, pools in weeks.items()
        }
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")


class CandleTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cohort = self.root / "cohort.json"
        self.out = self.root / "candles"
        self.time = FakeTime()
        self.api = FakeApi(self.time)
        self.now = LATER
        self.stream = io.StringIO()
        configure_logging(stream=self.stream, secrets=[KEY])

    def tearDown(self) -> None:
        self.tmp.cleanup()
        logger = logging.getLogger("cryptolab")
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)

    def client(self, api: Any = None, **options: Any) -> candles.CoinGeckoClient:
        options.setdefault("clock", self.time.monotonic)
        options.setdefault("sleep", self.time.sleep)
        return candles.CoinGeckoClient(KEY, transport=api or self.api, **options)

    def run_candles(self, client: Any = None, **options: Any) -> dict[str, Any]:
        options.setdefault("now", lambda: self.now)
        return candles.run_candles(
            client or self.client(), cohort_path=self.cohort, out_dir=self.out, **options
        )

    def meta(self, pool: str) -> dict[str, Any]:
        return json.loads((self.out / f"{pool}.meta.json").read_text(encoding="utf-8"))

    def table(self, pool: str) -> list[dict[str, Any]]:
        return pq.read_table(self.out / f"{pool}.parquet").to_pylist()

    def logged_calls(self) -> list[dict[str, Any]]:
        path = self.out / "calls.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def one_pool(self, pool: str = "poolA", t0: int = T0) -> None:
        write_cohort(self.cohort, {"2026-W22": [(pool, t0)]})


class PoolDownloadTests(CandleTestCase):
    def test_a_pool_with_few_minute_candles_takes_one_call_per_kind(self) -> None:
        self.one_pool()
        self.api.add("poolA", "second", [T0 + 15 * k for k in range(10)])
        self.api.add("poolA", "minute", [T0 + 60 * k for k in range(5)])
        summary = self.run_candles()
        self.assertEqual(len(self.api.of("second")), 1)
        self.assertEqual(len(self.api.of("minute")), 1)
        meta = self.meta("poolA")
        self.assertEqual(meta["status"], "complete")
        self.assertEqual(meta["calls"], {"15s": 1, "1m": 1})
        self.assertEqual(meta["candles"], {"15s": 10, "1m": 5})
        self.assertTrue(meta["second_complete"])
        self.assertTrue(meta["minute_complete"])
        self.assertFalse(meta["minute_truncated"])
        self.assertEqual(summary["status"], {"complete": 1})
        first = self.api.calls[0]
        self.assertEqual(
            first["params"],
            {"aggregate": 15, "limit": 1000, "currency": "token", "before_timestamp": T0 + 14_400},
        )
        self.assertEqual(self.api.calls[1]["params"]["aggregate"], 1)
        self.assertEqual(first["headers"]["x-cg-demo-api-key"], KEY)

    def test_minute_pagination_uses_the_oldest_timestamp_of_each_page(self) -> None:
        self.one_pool()
        stamps = [T0 + 60 * k for k in range(2_300)]
        self.api.add("poolA", "minute", stamps)
        self.run_candles()
        minute = self.api.of("minute")
        self.assertEqual(len(minute), 3)
        fin = T0 + 14 * DAY
        self.assertEqual(minute[0]["params"]["before_timestamp"], fin)
        self.assertEqual(minute[1]["params"]["before_timestamp"], stamps[1_300])
        self.assertEqual(minute[2]["params"]["before_timestamp"], stamps[300])
        rows = [r for r in self.table("poolA") if r["kind"] == "1m"]
        self.assertEqual([r["ts"] for r in rows], stamps)  # no duplicates, in order
        self.assertEqual(self.meta("poolA")["candles"]["1m"], 2_300)

    def test_duplicates_between_pages_are_dropped(self) -> None:
        self.one_pool()
        stamps = [T0 + 60 * k for k in range(1_100)]
        self.api.add("poolA", "minute", stamps)

        def overlap(number: int, call: dict[str, Any]) -> Any:
            if (
                call["timeframe"] == "minute"
                and call["params"]["before_timestamp"] != T0 + 14 * DAY
            ):  # the second page repeats the oldest candle
                older = [ts for ts in stamps if ts < call["params"]["before_timestamp"]]
                return 200, body([row(ts) for ts in reversed(older)] + [row(stamps[100])])
            return None

        self.api.override = overlap
        self.run_candles()
        rows = [r["ts"] for r in self.table("poolA") if r["kind"] == "1m"]
        self.assertEqual(rows, stamps)

    def test_candles_outside_the_windows_are_discarded(self) -> None:
        self.one_pool()
        fin = T0 + 14 * DAY
        self.api.add("poolA", "second", [T0 - 75, T0 - 60, T0, T0 + 14_385, T0 + 14_399])
        # The fake already filters ``ts < before``: add what an API could send beyond it.
        self.api.override = lambda n, c: (
            (
                200,
                body(
                    [
                        row(T0 + 14_400),
                        row(T0 + 14_399),
                        row(T0 + 14_385),
                        row(T0),
                        row(T0 - 60),
                        row(T0 - 75),
                    ]
                ),
            )
            if c["timeframe"] == "second"
            else (200, body([row(fin), row(fin - 60), row(T0 + 60), row(T0 - 60), row(T0 - 61)]))
        )
        self.run_candles()
        table = self.table("poolA")
        self.assertEqual(
            [r["ts"] for r in table if r["kind"] == "15s"], [T0 - 60, T0, T0 + 14_385, T0 + 14_399]
        )
        self.assertEqual(
            [r["ts"] for r in table if r["kind"] == "1m"], [T0 - 60, T0 + 60, fin - 60]
        )

    def test_parquet_layout_sorted_by_kind_then_timestamp(self) -> None:
        self.one_pool()
        self.api.add("poolA", "second", [T0 + 30, T0 + 15, T0])
        self.api.add("poolA", "minute", [T0 + 60, T0])
        self.run_candles()
        table = pq.read_table(self.out / "poolA.parquet")
        self.assertEqual(
            table.column_names, ["kind", "ts", "open", "high", "low", "close", "volume"]
        )
        pairs = [(r["kind"], r["ts"]) for r in table.to_pylist()]
        self.assertEqual(pairs, sorted(pairs))
        self.assertEqual(pairs[0][0], "15s")

    def test_the_end_is_the_earlier_of_14_days_and_now(self) -> None:
        self.one_pool("recent", T0)
        self.now = T0 + 5 * DAY
        self.api.add("recent", "minute", [T0, T0 + 60])
        self.run_candles()
        self.assertEqual(self.api.of("minute")[0]["params"]["before_timestamp"], self.now)
        meta = self.meta("recent")
        self.assertEqual(meta["fin"], self.now)
        self.assertEqual(meta["observed_until"], self.now)
        self.assertEqual(meta["t0"], T0)
        self.assertRegex(meta["fetched_at"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d")
        self.assertTrue(meta["fetched_at"].endswith("+00:00"))
        # A pool migrated long ago ends at t0 + 14 days.
        self.one_pool("old", T0)
        self.now = LATER
        self.run_candles()
        self.assertEqual(self.meta("old")["observed_until"], T0 + 14 * DAY)

    def test_minute_cap_of_25_calls_marks_the_series_truncated(self) -> None:
        self.one_pool()
        stamps = [T0 + 30 * k for k in range(1, 30_001)]  # 900,000 s: 30 pages of 1,000
        self.api.add("poolA", "minute", stamps)
        self.now = T0 + 20 * DAY
        self.run_candles()
        self.assertEqual(len(self.api.of("minute")), 25)
        meta = self.meta("poolA")
        self.assertTrue(meta["minute_truncated"])
        self.assertFalse(meta["minute_complete"])
        self.assertEqual(meta["status"], "complete")
        self.assertEqual(meta["calls"]["1m"], 25)
        kept = [r["ts"] for r in self.table("poolA") if r["kind"] == "1m"]
        self.assertEqual(meta["minute_series_from"], min(kept))
        self.assertGreater(min(kept), T0)
        self.assertEqual(len(kept), 25_000)


class ShortPageTests(CandleTestCase):
    """Measured on the real API: a page with fewer than 1,000 candles can still have older
    candles behind it, so the series ends at ``t0`` or at an empty page."""

    def test_a_short_page_does_not_end_the_minute_series(self) -> None:
        self.one_pool()
        stamps = [T0 + 60 * k for k in range(1_000)]
        self.api.add("poolA", "minute", stamps)
        self.api.cap = 300
        self.run_candles()
        minute = self.api.of("minute")
        self.assertEqual(len(minute), 4)  # 300 + 300 + 300 + 100
        rows = [r["ts"] for r in self.table("poolA") if r["kind"] == "1m"]
        self.assertEqual(rows, stamps)
        self.assertTrue(self.meta("poolA")["minute_complete"])

    def test_an_empty_page_ends_a_series_that_never_reaches_t0(self) -> None:
        self.one_pool()
        stamps = [T0 + 600 + 60 * k for k in range(500)]  # no candle at or before t0
        self.api.add("poolA", "minute", stamps)
        self.api.cap = 300
        self.run_candles()
        self.assertEqual(len(self.api.of("minute")), 3)  # 300 + 200 + empty
        self.assertEqual(self.meta("poolA")["candles"]["1m"], 500)
        self.assertTrue(self.meta("poolA")["minute_complete"])

    def test_the_literal_short_page_rule_is_available(self) -> None:
        self.one_pool()
        self.api.add("poolA", "minute", [T0 + 60 * k for k in range(1_000)])
        self.api.cap = 300
        self.run_candles(self.client(), stop_on_short_page=True)
        self.assertEqual(len(self.api.of("minute")), 1)

    def test_a_15s_series_is_one_call_even_if_it_does_not_reach_t0(self) -> None:
        self.one_pool()
        self.api.add("poolA", "second", [T0 + 600, T0 + 615])
        self.run_candles()
        self.assertEqual(len(self.api.of("second")), 1)
        self.assertTrue(self.meta("poolA")["second_complete"])


class ErrorHandlingTests(CandleTestCase):
    def test_five_429_in_a_row_stop_the_run_and_a_rerun_resumes(self) -> None:
        self.one_pool()
        self.api.add("poolA", "second", [T0 + 15])
        self.api.add("poolA", "minute", [T0, T0 + 60])
        self.api.override = lambda n, c: (
            (429, {"error": "slow down"}) if c["timeframe"] == "minute" else None
        )
        summary = self.run_candles()
        self.assertEqual(summary["stopped"], "quota")
        self.assertIn("cuota agotada", summary["message"])
        self.assertEqual(len(self.api.of("second")), 1)
        self.assertEqual(len(self.api.of("minute")), 5)
        self.assertEqual(self.time.sleeps.count(60), 4)  # waits between the five 429
        self.assertFalse((self.out / "poolA.meta.json").exists())
        self.assertEqual([c["http"] for c in self.logged_calls()], [200] + [429] * 5)
        self.assertIn("cuota agotada", self.stream.getvalue())
        # Rerun with the quota back: the saved 15 s page is not requested again.
        again = FakeApi(self.time)
        again.add("poolA", "minute", [T0, T0 + 60])
        summary = self.run_candles(self.client(again))
        self.assertIsNone(summary["stopped"])
        self.assertEqual(again.of("second"), [])
        self.assertEqual(len(again.of("minute")), 1)
        self.assertEqual(self.meta("poolA")["status"], "complete")
        self.assertEqual(self.meta("poolA")["candles"]["15s"], 1)

    def test_a_429_followed_by_success_waits_and_retries(self) -> None:
        self.one_pool()
        self.api.add("poolA", "minute", [T0, T0 + 60])
        self.api.override = lambda n, c: (429, {}) if n in (1, 2) else None
        summary = self.run_candles()
        self.assertIsNone(summary["stopped"])
        self.assertEqual(self.meta("poolA")["status"], "complete")
        self.assertEqual(self.time.sleeps.count(60), 2)

    def test_a_180_day_error_marks_the_kind_unavailable_without_retrying(self) -> None:
        self.one_pool()
        self.api.add("poolA", "minute", [T0, T0 + 60])
        self.api.override = lambda n, c: (
            (401, {"status": {"error_message": ("You've exceeded the past 180 days of data")}})
            if c["timeframe"] == "second"
            else None
        )
        self.run_candles()
        self.assertEqual(len(self.api.of("second")), 1)
        meta = self.meta("poolA")
        self.assertEqual(meta["second_state"], "unavailable_180d")
        self.assertFalse(meta["second_complete"])
        self.assertEqual(meta["status"], "complete")
        self.assertEqual(meta["candles"]["15s"], 0)
        self.assertTrue(meta["minute_complete"])
        again = FakeApi(self.time)
        self.run_candles(self.client(again))
        self.assertEqual(again.calls, [])  # complete pools are not requested again

    def test_another_401_is_an_error_not_a_180_day_case(self) -> None:
        self.one_pool()
        self.api.override = lambda n, c: (401, {"error": "invalid key"})
        self.run_candles()
        self.assertEqual(len(self.api.calls), 1)
        self.assertEqual(self.meta("poolA")["status"], "error")

    def test_a_persistent_error_marks_the_pool_and_the_run_goes_on(self) -> None:
        write_cohort(self.cohort, {"2026-W22": [("bad", T0), ("good", T0)]})
        self.api.add("good", "minute", [T0, T0 + 60])
        self.api.add("bad", "minute", [T0, T0 + 60])

        def flaky(number: int, call: dict[str, Any]) -> Any:
            if call["pool"] == "bad":
                raise OSError(f"connection reset while talking to key {KEY}")
            return None

        self.api.override = flaky
        summary = self.run_candles()
        self.assertEqual(len(self.api.of("second", "bad")), 5)  # 1 + 4 retries
        bad = self.meta("bad")
        self.assertEqual(bad["status"], "error")
        self.assertNotIn(KEY, json.dumps(bad))
        self.assertEqual(self.meta("good")["status"], "complete")
        self.assertEqual(summary["status"], {"error": 1, "complete": 1})
        # The next run retries the failed pool and leaves the finished one alone.
        again = FakeApi(self.time)
        again.add("bad", "minute", [T0, T0 + 60])
        self.run_candles(self.client(again))
        self.assertEqual({c["pool"] for c in again.calls}, {"bad"})
        self.assertEqual(self.meta("bad")["status"], "complete")

    def test_a_server_error_is_retried(self) -> None:
        self.one_pool()
        self.api.add("poolA", "minute", [T0, T0 + 60])
        self.api.override = lambda n, c: (503, {}) if n == 1 else None
        self.run_candles()
        self.assertEqual(self.meta("poolA")["status"], "complete")
        self.assertEqual([c["http"] for c in self.logged_calls()][:2], [503, 200])

    def test_many_pools_failing_in_a_row_stop_the_run(self) -> None:
        write_cohort(self.cohort, {"2026-W22": [(f"p{n}", T0) for n in range(30)]})
        self.api.override = lambda n, c: (500, {})
        summary = self.run_candles(max_consecutive_errors=3)
        self.assertEqual(summary["stopped"], "errors")
        self.assertEqual(summary["status"]["error"], 3)


class OrderBudgetPaceTests(CandleTestCase):
    def test_old_weeks_first_and_15s_before_1m(self) -> None:
        write_cohort(
            self.cohort,
            {"2026-W23": [("w23a", T0), ("w23b", T0)], "2026-W22": [("w22a", T0), ("w22b", T0)]},
        )
        self.run_candles()
        order = [(c["pool"], c["timeframe"]) for c in self.api.calls]
        self.assertEqual(
            order,
            [
                ("w22a", "second"),
                ("w22a", "minute"),
                ("w22b", "second"),
                ("w22b", "minute"),
                ("w23a", "second"),
                ("w23a", "minute"),
                ("w23b", "second"),
                ("w23b", "minute"),
            ],
        )

    def test_weeks_and_max_pools_select_the_work(self) -> None:
        write_cohort(
            self.cohort, {"2026-W22": [("a", T0), ("b", T0)], "2026-W23": [("c", T0), ("d", T0)]}
        )
        summary = self.run_candles(weeks=["2026-W23"], max_pools=1)
        self.assertEqual({c["pool"] for c in self.api.calls}, {"c"})
        self.assertEqual(summary["status"]["complete"], 1)
        # A finished pool does not count against --max-pools on the next run.
        self.run_candles(weeks=["2026-W23"], max_pools=1)
        self.assertEqual({c["pool"] for c in self.api.calls}, {"c", "d"})

    def test_dry_run_lists_the_work_without_calling(self) -> None:
        write_cohort(self.cohort, {"2026-W22": [("a", T0), ("b", T0)]})
        self.run_candles(max_pools=1)
        again = FakeApi(self.time)
        summary = self.run_candles(self.client(again), dry_run=True)
        self.assertEqual(again.calls, [])
        self.assertEqual(
            summary["plan"], [{"week": "2026-W22", "pool": "b", "kinds": ["15s", "1m"]}]
        )
        self.assertTrue(summary["dry_run"])
        self.assertEqual(len(self.logged_calls()), 2)

    def test_the_global_call_budget_is_never_passed(self) -> None:
        write_cohort(self.cohort, {"2026-W22": [(f"p{n}", T0) for n in range(10)]})
        summary = self.run_candles(call_budget=5)
        self.assertEqual(summary["stopped"], "budget")
        self.assertEqual(len(self.api.calls), 5)
        self.assertEqual(len(self.logged_calls()), 5)
        self.assertEqual(summary["calls_total"], 5)
        # Calls of earlier runs count: nothing more is requested.
        again = FakeApi(self.time)
        summary = self.run_candles(self.client(again), call_budget=5)
        self.assertEqual(again.calls, [])
        self.assertEqual(summary["stopped"], "budget")
        # With room the run continues; the half-finished pool keeps its saved page.
        more = FakeApi(self.time)
        self.run_candles(self.client(more), call_budget=100)
        self.assertEqual(len(more.of("second", "p2")), 0)
        self.assertEqual(len(more.of("minute", "p2")), 1)
        self.assertEqual(self.meta("p9")["status"], "complete")

    def test_failed_and_rate_limited_attempts_count_toward_the_budget(self) -> None:
        self.one_pool()
        self.api.override = lambda n, c: (429, {})
        self.run_candles(call_budget=3)
        self.assertEqual(len(self.api.calls), 3)

    def test_calls_keep_the_minimum_interval(self) -> None:
        write_cohort(self.cohort, {"2026-W22": [("a", T0), ("b", T0), ("c", T0)]})
        self.run_candles()
        times = [c["at"] for c in self.api.calls]
        self.assertEqual(len(times), 6)
        gaps = [later - earlier for earlier, later in zip(times, times[1:])]
        self.assertTrue(all(gap >= 2.4 - 1e-9 for gap in gaps), gaps)
        self.assertGreaterEqual(sum(self.time.sleeps), 2.4 * 5 - 1e-9)
        self.assertEqual(candles.MIN_INTERVAL, 2.4)


class SecretTests(CandleTestCase):
    def test_the_key_is_in_no_file_and_no_log(self) -> None:
        write_cohort(self.cohort, {"2026-W22": [("a", T0), ("bad", T0)]})
        self.api.add("a", "second", [T0 + 15])
        self.api.add("a", "minute", [T0, T0 + 60])

        def broken(number: int, call: dict[str, Any]) -> Any:
            if call["pool"] == "bad":
                raise OSError(f"boom {KEY} {call['headers']}")
            return None

        self.api.override = broken
        self.run_candles()
        files = [p for p in self.out.rglob("*") if p.is_file()]
        self.assertTrue(any(p.name == "calls.jsonl" for p in files))
        raws = [p for p in files if p.suffix == ".gz"]
        self.assertTrue(raws)
        for path in files:
            data = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
            self.assertNotIn(KEY.encode(), data, path.name)
            self.assertNotIn(b"x-cg-demo-api-key", data, path.name)
        log_text = self.stream.getvalue()
        self.assertTrue(log_text)
        self.assertNotIn(KEY, log_text)
        self.assertNotIn("x-cg-demo-api-key", log_text)
        self.assertNotIn(KEY, repr(self.client()))
        raw = json.loads(
            gzip.decompress(next((self.out / "raw" / "a").glob("15s_*.json.gz")).read_bytes())
        )
        self.assertEqual(raw["params"]["pool"], "a")
        self.assertIn("received_at", raw)
        self.assertEqual(raw["http_status"], 200)

    def test_calls_jsonl_has_one_line_per_call(self) -> None:
        self.one_pool()
        self.api.add("poolA", "minute", [T0, T0 + 60])
        self.run_candles()
        lines = self.logged_calls()
        self.assertEqual(
            [(c["pool"], c["kind"], c["http"]) for c in lines],
            [("poolA", "15s", 200), ("poolA", "1m", 200)],
        )
        self.assertTrue(all("utc" in c for c in lines))


if __name__ == "__main__":
    unittest.main()
