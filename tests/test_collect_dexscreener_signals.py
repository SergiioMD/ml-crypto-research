"""DEX Screener signal recorder: causality contract, restarts, gaps, back-off (no network).

All payloads are synthetic. Time is a fake clock; nothing really sleeps.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cryptolab.solana.collect import dexscreener_signals as ds

BOOSTS = "token-boosts-latest"
TOP = "token-boosts-top"
PROFILES = "token-profiles"
TAKEOVERS = "community-takeovers"
ADS = "ads"
SLUGS = [TAKEOVERS, PROFILES, BOOSTS, TOP, ADS]
PATH = {slug: path for slug, path in ds.ENDPOINTS.items()}

SOL = "So1anaAddressCaseSensitive111111111111111111"
START = int(datetime(2026, 11, 12, 10, 0, 0, tzinfo=UTC).timestamp() * 1000)


class FakeClock:
    """One fake clock: ``monotonic`` in seconds, ``wall_ms`` derived from it; sleep advances."""

    def __init__(self, start_ms: int = START) -> None:
        self.t = 5_000.0
        self.t0 = self.t
        self.base_ms = start_ms
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.t

    def wall_ms(self) -> int:
        return self.base_ms + int((self.t - self.t0) * 1000)

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += max(seconds, 0.0)

    def jump(self, seconds: float) -> None:
        """Downtime: the process is off and time passes."""
        self.t += seconds


class FakeApi:
    """Serves ``responses[slug]`` (object, bytes, ``(status, bytes)`` or a callable) per URL."""

    def __init__(self, clock: FakeClock, latency: float = 0.2) -> None:
        self.clock = clock
        self.latency = latency
        self.responses: dict[str, Any] = {slug: [] for slug in SLUGS}
        self.calls: list[tuple[str, float]] = []  # (slug, monotonic at call)

    def __call__(self, url: str, timeout: float) -> tuple[int, bytes]:
        slug = next(s for s, p in PATH.items() if url == ds.BASE_URL + p)
        self.calls.append((slug, self.clock.monotonic()))
        self.clock.t += self.latency
        value = self.responses[slug]
        if callable(value):
            value = value()
        if isinstance(value, Exception):
            raise value
        if isinstance(value, tuple):
            return value
        if isinstance(value, bytes):
            return 200, value
        return 200, json.dumps(value).encode()


def boost(addr: str, amount: float, total: float, chain: str = "solana") -> dict[str, Any]:
    return {
        "url": f"https://dexscreener.com/{chain}/{addr}",
        "chainId": chain,
        "tokenAddress": addr,
        "description": "synthetic",
        "amount": amount,
        "totalAmount": total,
        "icon": "x",
        "links": [],
    }


def profile(addr: str, updated: int = 1, chain: str = "solana") -> dict[str, Any]:
    return {
        "url": "u",
        "chainId": chain,
        "tokenAddress": addr,
        "updatedAt": updated,
        "cto": False,
        "description": "",
        "links": [],
    }


def ad(addr: str, date: str, impressions: int = 100, chain: str = "solana") -> dict[str, Any]:
    return {
        "url": "u",
        "chainId": chain,
        "tokenAddress": addr,
        "date": date,
        "type": "tokenAd",
        "impressions": impressions,
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def read_gz(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "dexscreener"
        self.clock = FakeClock()
        self.api = FakeApi(self.clock)

    def recorder(self, **kwargs: Any) -> ds.Recorder:
        params: dict[str, Any] = dict(
            client=self.api,
            wall_ms=self.clock.wall_ms,
            monotonic=self.clock.monotonic,
            sleep=self.clock.sleep,
            interval=60.0,
            min_spacing=1.0,
            backoff=60.0,
        )
        params.update(kwargs)
        return ds.Recorder(self.root, **params)

    def events(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for path in sorted((self.root / "events").glob("*.jsonl")):
            out.extend(read_jsonl(path))
        return out

    def raw(self, slug: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for path in sorted((self.root / "raw").glob(f"*/{slug}.jsonl.gz")):
            out.extend(read_gz(path))
        return out


class FirstSeenTime(Base):
    def test_first_seen_is_reception_time_not_payload_time(self) -> None:
        item = boost(SOL, 10, 10)
        item["updatedAt"] = 1  # payload timestamps in 1970 must be ignored
        self.api.responses[BOOSTS] = [item]
        rec = self.recorder()
        rec.run_cycle()
        lines = self.raw(BOOSTS)
        self.assertEqual(len(lines), 1)
        events = [e for e in self.events() if e["endpoint"] == BOOSTS]
        self.assertEqual(len(events), 1)
        event = events[0]
        self.assertEqual(event["first_seen_ms"], lines[0]["received_ms"])
        self.assertGreater(lines[0]["received_ms"], lines[0]["request_ms"])
        self.assertEqual(event["chain_id"], "solana")
        self.assertEqual(event["token_address"], SOL)
        self.assertEqual(event["item"], item)
        self.assertEqual(lines[0]["http"], 200)
        self.assertEqual(lines[0]["payload"], [item])
        self.assertNotIn("changed_ms", event)

    def test_first_response_of_an_endpoint_is_marked_initial_snapshot(self) -> None:
        self.api.responses[BOOSTS] = [boost("A", 1, 1)]
        rec = self.recorder()
        rec.run_cycle()
        self.clock.sleep(60)
        self.api.responses[BOOSTS] = [boost("A", 1, 1), boost("B", 1, 1)]
        rec.run_cycle()
        by = {e["token_address"]: e for e in self.events()}
        self.assertTrue(by["A"]["initial_snapshot"])
        self.assertNotIn("initial_snapshot", by["B"])

    def test_second_token_arriving_later_gets_later_time(self) -> None:
        self.api.responses[BOOSTS] = [boost("A", 1, 1)]
        rec = self.recorder()
        rec.run_cycle()
        self.clock.sleep(60)
        self.api.responses[BOOSTS] = [boost("B", 1, 1), boost("A", 1, 1)]
        rec.run_cycle()
        by = {e["token_address"]: e for e in self.events() if e["endpoint"] == BOOSTS}
        self.assertLess(by["A"]["first_seen_ms"], by["B"]["first_seen_ms"])
        self.assertEqual(len(by), 2)


class SeenAgainAndChanges(Base):
    def test_repeat_gives_no_event_and_change_gives_one(self) -> None:
        rec = self.recorder()
        self.api.responses[BOOSTS] = [boost(SOL, 10, 10)]
        rec.run_cycle()
        for _ in range(3):
            self.clock.sleep(60)
            rec.run_cycle()
        self.assertEqual(len([e for e in self.events() if e["endpoint"] == BOOSTS]), 1)
        self.clock.sleep(60)
        self.api.responses[BOOSTS] = [boost(SOL, 50, 60)]
        rec.run_cycle()
        got = [e for e in self.events() if e["endpoint"] == BOOSTS]
        self.assertEqual(len(got), 2)
        change = got[1]
        self.assertEqual(change["changed_ms"], self.raw(BOOSTS)[-1]["received_ms"])
        self.assertNotIn("first_seen_ms", change)
        self.assertEqual(change["changed"]["totalAmount"], {"old": 10, "new": 60})
        self.assertEqual(change["changed"]["amount"], {"old": 10, "new": 50})
        self.assertEqual(change["item"]["totalAmount"], 60)

    def test_same_token_on_two_endpoints_is_two_first_seen(self) -> None:
        self.api.responses[BOOSTS] = [boost(SOL, 1, 1)]
        self.api.responses[TOP] = [boost(SOL, 1, 1)]
        self.recorder().run_cycle()
        self.assertEqual(sorted(e["endpoint"] for e in self.events()), [BOOSTS, TOP])

    def test_evm_address_case_is_one_item(self) -> None:
        rec = self.recorder()
        self.api.responses[BOOSTS] = [boost("0xAbC", 1, 1, chain="base")]
        rec.run_cycle()
        self.clock.sleep(60)
        self.api.responses[BOOSTS] = [boost("0xabc", 1, 1, chain="base")]
        rec.run_cycle()
        self.assertEqual(len(self.events()), 1)

    def test_one_token_with_several_ads_makes_one_event_per_ad(self) -> None:
        a1, a2 = ad(SOL, "2026-11-12T01:00:00.000Z"), ad(SOL, "2026-11-12T02:00:00.000Z")
        self.api.responses[ADS] = [a2, a1]
        rec = self.recorder()
        rec.run_cycle()
        self.assertEqual(len([e for e in self.events() if e["endpoint"] == ADS]), 2)
        self.clock.sleep(60)
        rec.run_cycle()
        self.assertEqual(len([e for e in self.events() if e["endpoint"] == ADS]), 2)
        self.clock.sleep(60)
        self.api.responses[ADS] = [ad(SOL, "2026-11-12T03:00:00.000Z"), a2, a1]
        rec.run_cycle()
        self.assertEqual(len([e for e in self.events() if e["endpoint"] == ADS]), 3)

    def test_profile_update_is_a_change(self) -> None:
        self.api.responses[PROFILES] = [profile(SOL, 1)]
        rec = self.recorder()
        rec.run_cycle()
        self.clock.sleep(60)
        self.api.responses[PROFILES] = [profile(SOL, 2)]
        rec.run_cycle()
        got = [e for e in self.events() if e["endpoint"] == PROFILES]
        self.assertEqual([("first_seen_ms" in e) for e in got], [True, False])
        self.assertEqual(got[1]["changed"]["updatedAt"], {"old": 1, "new": 2})

    def test_malformed_items_are_skipped_but_stored_raw(self) -> None:
        payload = [{"nothing": 1}, "text", boost(SOL, 1, 1)]
        self.api.responses[BOOSTS] = payload
        self.recorder().run_cycle()
        self.assertEqual(len(self.events()), 1)
        self.assertEqual(self.raw(BOOSTS)[0]["payload"], payload)

    def test_malformed_payload_is_stored_raw_and_skipped(self) -> None:
        self.api.responses[TOP] = b"<html>not json"
        self.api.responses[PROFILES] = {"not": "a list"}
        rec = self.recorder()
        rec.run_cycle()
        self.assertEqual(self.events(), [])
        top = self.raw(TOP)[0]
        self.assertEqual(top["http"], 200)
        self.assertEqual(top["payload"], "<html>not json")
        self.assertTrue(top["malformed"])
        self.assertTrue(self.raw(PROFILES)[0]["malformed"])
        cycle = read_jsonl(self.root / "cycles.jsonl")[0]
        self.assertEqual(cycle["endpoints"][TOP]["status"], "malformed")


class Restarts(Base):
    def test_restart_with_state_has_no_duplicates(self) -> None:
        self.api.responses[BOOSTS] = [boost(SOL, 1, 1)]
        rec = self.recorder()
        rec.run_cycle()
        first = self.events()
        rec.close()
        self.clock.jump(30)
        rec2 = self.recorder()
        rec2.run_cycle()
        self.assertEqual(self.events(), first)

    def test_restart_without_state_rebuilds_from_events(self) -> None:
        self.api.responses[BOOSTS] = [boost(SOL, 1, 1)]
        rec = self.recorder()
        rec.run_cycle()
        rec.close()
        (self.root / ds.STATE_NAME).unlink()
        self.clock.jump(30)
        rec2 = self.recorder()
        rec2.run_cycle()
        self.assertEqual(len(self.events()), 1)
        # a later change is still detected against the rebuilt state
        self.api.responses[BOOSTS] = [boost(SOL, 5, 6)]
        self.clock.sleep(60)
        rec2.run_cycle()
        got = self.events()
        self.assertEqual(len(got), 2)
        self.assertEqual(got[1]["changed"]["totalAmount"], {"old": 1, "new": 6})

    def test_corrupt_state_is_rebuilt(self) -> None:
        self.api.responses[BOOSTS] = [boost(SOL, 1, 1)]
        rec = self.recorder()
        rec.run_cycle()
        rec.close()
        (self.root / ds.STATE_NAME).write_text("{ broken", encoding="utf-8")
        self.clock.jump(30)
        self.recorder().run_cycle()
        self.assertEqual(len(self.events()), 1)

    def test_events_written_after_the_last_state_save_are_replayed(self) -> None:
        """Crash between the events and the (rare) state write: no duplicate either."""
        self.api.responses[BOOSTS] = [boost("A", 1, 1)]
        rec = self.recorder(state_every=1000)
        rec.run_cycle()
        rec.save_state()
        self.clock.sleep(60)
        self.api.responses[BOOSTS] = [boost("A", 1, 1), boost("B", 1, 1)]
        rec.run_cycle()  # "B" is in the events but not in the saved state; then the crash
        self.assertEqual(len(self.events()), 2)
        self.clock.jump(30)
        self.recorder().run_cycle()
        self.assertEqual(len(self.events()), 2)

    def test_partial_last_line_does_not_corrupt_next_event(self) -> None:
        self.api.responses[BOOSTS] = [boost("A", 1, 1)]
        rec = self.recorder()
        rec.run_cycle()
        rec.close()
        path = next((self.root / "events").glob("*.jsonl"))
        with path.open("ab") as handle:
            handle.write(b'{"endpoint": "tok')  # torn write
        (self.root / ds.STATE_NAME).unlink()
        self.api.responses[BOOSTS] = [boost("A", 1, 1), boost("B", 1, 1)]
        self.clock.jump(30)
        self.recorder().run_cycle()
        good = []
        for text in path.read_text(encoding="utf-8").splitlines():
            try:
                good.append(json.loads(text))  # the torn line stays, alone on its own line
            except ValueError:
                continue
        self.assertEqual(sorted(e["token_address"] for e in good), ["A", "B"])


class RawLog(Base):
    def test_identical_payload_is_stored_as_unchanged_with_hash(self) -> None:
        payload = [boost(SOL, 1, 1)]
        self.api.responses[BOOSTS] = payload
        rec = self.recorder()
        rec.run_cycle()
        self.clock.sleep(60)
        rec.run_cycle()
        self.clock.sleep(60)
        self.api.responses[BOOSTS] = [boost(SOL, 1, 2)]
        rec.run_cycle()
        lines = self.raw(BOOSTS)
        self.assertEqual(len(lines), 3)
        self.assertIn("payload", lines[0])
        self.assertNotIn("unchanged", lines[0])
        self.assertTrue(lines[1]["unchanged"])
        self.assertNotIn("payload", lines[1])
        expected = hashlib.sha256(json.dumps(payload).encode()).hexdigest()
        self.assertEqual(lines[1]["sha256"], expected)
        self.assertIn("payload", lines[2])
        self.assertNotIn("unchanged", lines[2])
        for line in lines:
            self.assertEqual(set(line) >= {"endpoint", "request_ms", "received_ms", "http"}, True)

    def test_first_line_after_restart_carries_the_payload(self) -> None:
        self.api.responses[BOOSTS] = [boost(SOL, 1, 1)]
        rec = self.recorder()
        rec.run_cycle()
        rec.close()
        self.clock.jump(30)
        rec2 = self.recorder()
        rec2.run_cycle()
        self.clock.sleep(60)
        rec2.run_cycle()
        self.assertEqual([("unchanged" in x) for x in self.raw(BOOSTS)], [False, False, True])

    def test_day_rotation_by_utc_reception_date(self) -> None:
        self.clock = FakeClock(
            int(datetime(2026, 11, 12, 23, 59, 30, tzinfo=UTC).timestamp() * 1000)
        )
        self.api = FakeApi(self.clock)
        self.api.responses[BOOSTS] = [boost("A", 1, 1)]
        rec = self.recorder()
        rec.run_cycle()
        self.clock.sleep(60)
        self.api.responses[BOOSTS] = [boost("A", 1, 1), boost("B", 1, 1)]
        rec.run_cycle()
        self.assertEqual(
            sorted(p.name for p in (self.root / "raw").iterdir()), ["2026-11-12", "2026-11-13"]
        )
        self.assertEqual(len(read_gz(self.root / "raw" / "2026-11-12" / f"{BOOSTS}.jsonl.gz")), 1)
        self.assertEqual(len(read_gz(self.root / "raw" / "2026-11-13" / f"{BOOSTS}.jsonl.gz")), 1)
        self.assertEqual(
            sorted(p.name for p in (self.root / "events").iterdir()),
            ["2026-11-12.jsonl", "2026-11-13.jsonl"],
        )
        self.assertEqual(
            [
                e["token_address"]
                for e in read_jsonl(self.root / "events" / "2026-11-13.jsonl")
                if e["endpoint"] == BOOSTS
            ],
            ["B"],
        )

    def test_first_line_of_a_day_is_never_unchanged(self) -> None:
        self.clock = FakeClock(
            int(datetime(2026, 11, 12, 23, 59, 30, tzinfo=UTC).timestamp() * 1000)
        )
        self.api = FakeApi(self.clock)
        self.api.responses[BOOSTS] = [boost("A", 1, 1)]
        rec = self.recorder()
        rec.run_cycle()
        self.clock.sleep(60)
        rec.run_cycle()
        second = read_gz(self.root / "raw" / "2026-11-13" / f"{BOOSTS}.jsonl.gz")
        self.assertEqual(len(second), 1)
        self.assertIn("payload", second[0])

    def test_non_200_body_is_kept_short_and_not_used_as_previous(self) -> None:
        self.api.responses[BOOSTS] = (500, b"x" * 10_000)
        rec = self.recorder()
        rec.run_cycle()
        line = self.raw(BOOSTS)[0]
        self.assertEqual(line["http"], 500)
        self.assertLessEqual(len(line["payload"]), 2_000)


class Robustness(Base):
    def test_429_skips_that_endpoint_until_backoff_ends(self) -> None:
        self.api.responses[BOOSTS] = (429, b'{"error":"rate"}')
        self.api.responses[TOP] = [boost(SOL, 1, 1)]
        rec = self.recorder()
        rec.run_cycle()
        self.assertEqual(len([e for e in self.events() if e["endpoint"] == TOP]), 1)
        cycle = read_jsonl(self.root / "cycles.jsonl")[0]
        self.assertEqual(cycle["endpoints"][BOOSTS]["status"], "http_429")
        self.assertEqual(cycle["endpoints"][TOP]["status"], "ok")
        calls = len([c for c in self.api.calls if c[0] == BOOSTS])
        # the next cycle starts 10 s later: still inside the 60 s back-off
        self.clock.sleep(10)
        self.api.responses[BOOSTS] = [boost("Z", 1, 1)]
        rec.run_cycle()
        self.assertEqual(len([c for c in self.api.calls if c[0] == BOOSTS]), calls)
        second = read_jsonl(self.root / "cycles.jsonl")[1]
        self.assertEqual(second["endpoints"][BOOSTS]["status"], "skipped_backoff")
        self.assertEqual(second["endpoints"][TOP]["status"], "ok")
        self.clock.sleep(60)
        rec.run_cycle()
        self.assertEqual(len([c for c in self.api.calls if c[0] == BOOSTS]), calls + 1)
        self.assertEqual(len([e for e in self.events() if e["endpoint"] == BOOSTS]), 1)

    def test_429_does_not_stop_the_other_endpoints(self) -> None:
        self.api.responses[TAKEOVERS] = (429, b"{}")
        for slug in (PROFILES, BOOSTS, TOP, ADS):
            self.api.responses[slug] = []
        self.recorder().run_cycle()
        self.assertEqual({slug for slug, _ in self.api.calls}, set(SLUGS))

    def test_exceptions_do_not_stop_the_cycle(self) -> None:
        self.api.responses[TAKEOVERS] = OSError("network down")
        self.api.responses[PROFILES] = TimeoutError("slow")
        self.api.responses[BOOSTS] = (503, b"unavailable")
        self.api.responses[TOP] = [boost(SOL, 1, 1)]
        self.api.responses[ADS] = []
        self.recorder().run_cycle()
        cycle = read_jsonl(self.root / "cycles.jsonl")[0]
        status = {slug: v["status"] for slug, v in cycle["endpoints"].items()}
        self.assertEqual(status[TAKEOVERS], "error:OSError")
        self.assertEqual(status[PROFILES], "error:TimeoutError")
        self.assertEqual(status[BOOSTS], "http_503")
        self.assertEqual(status[TOP], "ok")
        self.assertEqual(status[ADS], "ok")
        self.assertEqual(len(self.events()), 1)

    def test_internal_bug_in_one_endpoint_does_not_stop_the_cycle(self) -> None:
        self.api.responses[TAKEOVERS] = RuntimeError("boom in transport")
        self.api.responses[TOP] = [boost(SOL, 1, 1)]
        self.recorder().run_cycle()
        self.assertEqual(len(self.events()), 1)

    def test_request_spacing_is_respected(self) -> None:
        for slug in SLUGS:
            self.api.responses[slug] = []
        rec = self.recorder(min_spacing=1.0)
        self.api.latency = 0.0
        rec.run_cycle()
        times = [t for _, t in self.api.calls]
        self.assertEqual(len(times), 5)
        for a, b in zip(times, times[1:]):
            self.assertGreaterEqual(b - a, 1.0 - 1e-9)
        # and with a slower spacing
        self.api.calls.clear()
        rec2 = self.recorder(min_spacing=3.0)
        rec2.run_cycle()
        times = [t for _, t in self.api.calls]
        for a, b in zip(times, times[1:]):
            self.assertGreaterEqual(b - a, 3.0 - 1e-9)


class Gaps(Base):
    def test_events_after_long_downtime_carry_after_gap(self) -> None:
        self.api.responses[BOOSTS] = [boost("A", 1, 1)]
        rec = self.recorder()
        rec.run_cycle()
        self.clock.sleep(60)
        self.api.responses[BOOSTS] = [boost("A", 1, 1), boost("B", 1, 1)]
        rec.run_cycle()
        rec.close()
        self.assertNotIn("after_gap_ms", self.events()[1])
        last_end = read_jsonl(self.root / "cycles.jsonl")[-1]["cycle_end_ms"]
        self.clock.jump(1_000)  # downtime far beyond 3 intervals
        self.api.responses[BOOSTS] = [boost("A", 1, 1), boost("B", 1, 1), boost("C", 1, 1)]
        rec2 = self.recorder()
        rec2.run_cycle()
        events = {e["token_address"]: e for e in self.events()}
        self.assertEqual(len(events), 3)
        gap = events["C"]["after_gap_ms"]
        self.assertGreater(gap, 3 * 60_000)
        received = events["C"]["first_seen_ms"]
        # gap is the time since the last response that was successfully received
        prev_ok = max(x["received_ms"] for x in self.raw(BOOSTS) if x["received_ms"] < received)
        self.assertEqual(gap, received - prev_ok)
        self.assertGreater(received - last_end, 3 * 60_000)
        cycles = read_jsonl(self.root / "cycles.jsonl")
        self.assertGreater(cycles[-1]["cycle_start_ms"] - cycles[-2]["cycle_end_ms"], 180_000)
        # the next cycle is normal again
        self.clock.sleep(60)
        self.api.responses[BOOSTS].append(boost("D", 1, 1))
        rec2.run_cycle()
        self.assertNotIn("after_gap_ms", {e["token_address"]: e for e in self.events()}["D"])

    def test_short_pause_is_not_a_gap(self) -> None:
        self.api.responses[BOOSTS] = [boost("A", 1, 1)]
        rec = self.recorder()
        rec.run_cycle()
        self.clock.sleep(150)
        self.api.responses[BOOSTS] = [boost("A", 1, 1), boost("B", 1, 1)]
        rec.run_cycle()
        self.assertTrue(all("after_gap_ms" not in e for e in self.events()))

    def test_gap_also_found_when_state_was_deleted(self) -> None:
        self.api.responses[BOOSTS] = [boost("A", 1, 1)]
        rec = self.recorder()
        rec.run_cycle()
        rec.close()
        (self.root / ds.STATE_NAME).unlink()
        self.clock.jump(900)
        self.api.responses[BOOSTS] = [boost("A", 1, 1), boost("B", 1, 1)]
        self.recorder().run_cycle()
        events = {e["token_address"]: e for e in self.events()}
        self.assertIn("after_gap_ms", events["B"])

    def test_endpoint_failing_for_long_is_a_gap_for_that_endpoint_only(self) -> None:
        self.api.responses[BOOSTS] = [boost("A", 1, 1)]
        self.api.responses[TOP] = [boost("T", 1, 1)]
        rec = self.recorder()
        rec.run_cycle()
        self.api.responses[BOOSTS] = OSError("down")
        for _ in range(5):
            self.clock.sleep(60)
            rec.run_cycle()
        self.api.responses[BOOSTS] = [boost("A", 1, 1), boost("B", 1, 1)]
        self.api.responses[TOP] = [boost("T", 1, 1), boost("U", 1, 1)]
        self.clock.sleep(60)
        rec.run_cycle()
        events = {(e["endpoint"], e["token_address"]): e for e in self.events()}
        self.assertIn("after_gap_ms", events[(BOOSTS, "B")])
        self.assertNotIn("after_gap_ms", events[(TOP, "U")])


class Cycles(Base):
    def test_one_line_per_cycle_with_per_endpoint_status(self) -> None:
        self.api.responses[BOOSTS] = [boost(SOL, 1, 1)]
        self.api.responses[TOP] = (500, b"x")
        rec = self.recorder()
        rec.run_cycle()
        self.clock.sleep(60)
        rec.run_cycle()
        lines = read_jsonl(self.root / "cycles.jsonl")
        self.assertEqual(len(lines), 2)
        for line in lines:
            self.assertLessEqual(line["cycle_start_ms"], line["cycle_end_ms"])
            self.assertEqual(set(line["endpoints"]), set(SLUGS))
        self.assertEqual(lines[0]["endpoints"][BOOSTS]["status"], "ok")
        self.assertEqual(lines[0]["endpoints"][BOOSTS]["items"], 1)
        self.assertEqual(lines[0]["endpoints"][BOOSTS]["events"], 1)
        self.assertEqual(lines[1]["endpoints"][BOOSTS]["events"], 0)
        self.assertEqual(lines[0]["endpoints"][TOP]["status"], "http_500")
        self.assertEqual(lines[0]["endpoints"][TOP]["http"], 500)
        self.assertGreater(lines[1]["cycle_start_ms"], lines[0]["cycle_end_ms"])

    def test_run_loop_paces_cycles_by_interval(self) -> None:
        for slug in SLUGS:
            self.api.responses[slug] = []
        rec = self.recorder(interval=30.0)
        rec.run(max_cycles=3)
        starts = [c["cycle_start_ms"] for c in read_jsonl(self.root / "cycles.jsonl")]
        self.assertEqual(len(starts), 3)
        for a, b in zip(starts, starts[1:]):
            self.assertAlmostEqual((b - a) / 1000.0, 30.0, delta=0.01)

    def test_run_saves_state_at_the_end(self) -> None:
        self.api.responses[BOOSTS] = [boost(SOL, 1, 1)]
        self.recorder(interval=30.0).run(max_cycles=1)
        self.assertTrue((self.root / ds.STATE_NAME).exists())


class DryRun(unittest.TestCase):
    def test_dry_run_prints_plan_without_requests_or_files(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out):
            code = ds.main(["--dry-run"])
        self.assertEqual(code, 0)
        text = out.getvalue()
        for path in ds.ENDPOINTS.values():
            self.assertIn(ds.BASE_URL + path, text)


if __name__ == "__main__":
    unittest.main()
