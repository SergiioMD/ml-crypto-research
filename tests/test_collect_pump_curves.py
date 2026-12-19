"""pump.fun curve recorder: decoding, causality, polling, untracking, restarts (no network).

The two account samples are real bytes read from the public RPC on 2026-11-12; every other
payload is synthetic. Time is a fake clock and nothing really sleeps.
"""

from __future__ import annotations

import asyncio
import base64
import gzip
import json
import logging
import struct
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cryptolab.solana.collect import pump_curves as pc
from cryptolab.solana.collect.pump_curves import Collector, Settings

logging.getLogger("cryptolab.solana.collect.pump_curves").addHandler(logging.NullHandler())
START = int(datetime(2026, 11, 12, 10, 0, 0, tzinfo=UTC).timestamp() * 1000)

# A SOL-quoted curve with a little trading (real) and a migrated one (real, complete=1).
LIVE_HEX = (
    "17b7f83760d8ac603968d0a7c2ce0300c52335fe0600000039d0bd5b31d00200c5771102000000000080c6a47e8d"
    "030000b2eb987636bc178a039255605beb9ebbf16f5f73d8974c8f7541b60fed7f66150000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000ac8bb30100000000149db10200"
    "0000000000ac23fc0600000000000000000000000000000000000000"
)
MIGRATED_HEX = (
    "17b7f83760d8ac6000000000000000000000000000000000000000000000000000000000000000000080c6a47e8d"
    "030001d7f7da87fbac7cb9cf56f18d8a4e81fbd1b8c45ea54e5f121e096eeeacf205470000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000983c330f00000000e91f111800"
    "0000000000ac23fc0600000000000000000000000000000000000000"
)
# A fresh curve quoted in the "pump" token (virtual quote 975.0 units, not lamports).
PUMP_QUOTED_HEX = (
    "17b7f83760d8ac600010d847e3cf030057110a03e30000000078c5fb51d1020000000000000000000080c6a47e8d"
    "0300006a0a65adab96140140db08fbc30fccf08729eb2d0a96b361713b53b069104b0100000c45f7df8d9e729562"
    "84933f6d98b757032e83df84604fb5e117fff61d5b12f92c01000000000000000000000000000000000000000000"
    "0000000057110a03e300000000000000000000000000000000000000"
)


def b64(hex_text: str) -> str:
    return base64.b64encode(bytes.fromhex(hex_text)).decode()


def curve_bytes(
    *, real_quote: int = 0, real_tokens: int = 793_100_000_000_000, complete: bool = False
) -> str:
    """A synthetic SOL-quoted curve account as base64."""
    data = bytearray(bytes.fromhex(LIVE_HEX))
    struct.pack_into("<Q", data, 8 + 16, real_tokens)
    struct.pack_into("<Q", data, 8 + 24, real_quote)
    data[48] = 1 if complete else 0
    return base64.b64encode(bytes(data)).decode()


class FakeClock:
    def __init__(self, start_ms: int = START) -> None:
        self.t = 1_000.0
        self.t0 = self.t
        self.base_ms = start_ms
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.t

    def wall_ms(self) -> int:
        return self.base_ms + int((self.t - self.t0) * 1000)

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += max(seconds, 0.0)
        await asyncio.sleep(0)

    def jump(self, seconds: float) -> None:
        self.t += seconds


class FakeRpc:
    """Serves ``accounts[curve] -> base64 or None``; scripted failures come from ``script``."""

    def __init__(self, clock: FakeClock, latency: float = 0.2) -> None:
        self.clock, self.latency = clock, latency
        self.accounts: dict[str, str | None] = {}
        self.script: list[Any] = []  # items: (status, headers, body) or Exception, used in order
        self.calls: list[list[str]] = []
        self.call_times: list[float] = []
        self.slot = 400_000_000

    def __call__(self, keys: list[str]) -> tuple[int, dict[str, str], bytes]:
        self.calls.append(list(keys))
        self.call_times.append(self.clock.monotonic())
        self.clock.t += self.latency
        if self.script:
            item = self.script.pop(0)
            if isinstance(item, Exception):
                raise item
            if item is not None:
                return item
        self.slot += 25
        values = [
            None
            if self.accounts.get(k) is None
            else {
                "data": [self.accounts[k], "base64"],
                "lamports": 1,
                "owner": "P",
                "executable": False,
                "space": 166,
            }
            for k in keys
        ]
        body = {
            "jsonrpc": "2.0",
            "result": {"context": {"slot": self.slot}, "value": values},
            "id": 1,
        }
        return 200, {}, json.dumps(body).encode()


class FakeSocket:
    def __init__(self, owner: FakeConnect, script: list[Any]) -> None:
        self.owner, self.script = owner, script
        self.sent: list[dict[str, Any]] = []

    async def send(self, text: str) -> None:
        self.sent.append(json.loads(text))

    async def recv(self) -> str:
        if not self.script:
            await asyncio.Event().wait()  # nothing more to say: block until cancelled
        item = self.script.pop(0)
        if item == "HANG":
            await asyncio.Event().wait()
        if isinstance(item, Exception):
            raise item
        return item if isinstance(item, (str, bytes)) else json.dumps(item)


class FakeConnect:
    """``sessions``: one script per connection; records every socket and concurrent opens."""

    def __init__(self, sessions: list[list[Any]]) -> None:
        self.sessions = sessions
        self.sockets: list[FakeSocket] = []
        self.open_now = 0
        self.max_open = 0
        self.urls: list[str] = []

    def __call__(self, url: str) -> FakeConnect:
        self.urls.append(url)
        return self

    async def __aenter__(self) -> FakeSocket:
        index = len(self.sockets)
        if index >= len(self.sessions):
            raise OSError("no more scripted sessions")
        script = self.sessions[index]
        if script == "REFUSE":
            self.sockets.append(FakeSocket(self, []))
            raise OSError("refused")
        socket = FakeSocket(self, list(script))
        self.sockets.append(socket)
        self.open_now += 1
        self.max_open = max(self.max_open, self.open_now)
        return socket

    async def __aexit__(self, *exc: Any) -> None:
        if self.open_now:
            self.open_now -= 1


def create(mint: str, curve: str, pool: str = "pump", **extra: Any) -> dict[str, Any]:
    msg: dict[str, Any] = {
        "signature": "s" + mint,
        "mint": mint,
        "txType": "create",
        "bondingCurveKey": curve,
        "pool": pool,
        "vSolInBondingCurve": 30,
    }
    msg.update(extra)
    if pool != "pump":
        msg.pop("bondingCurveKey")
    return msg


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def read_gz(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


class Base(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "pump_curves"
        self.clock = FakeClock()
        self.rpc = FakeRpc(self.clock)

    def collector(self, connect: FakeConnect | None = None, **settings: Any) -> Collector:
        params: dict[str, Any] = dict(retry_base=1.0, ws_silence_s=0.05)
        params.update(settings)
        return Collector(
            self.root,
            Settings(**params),
            rpc=self.rpc,
            connect=connect,
            wall_ms=self.clock.wall_ms,
            monotonic=self.clock.monotonic,
            sleep=self.clock.sleep,
        )

    def add(self, c: Collector, n: int, prefix: str = "M", content: str | None = None) -> list[str]:
        mints = []
        for index in range(n):
            mint = f"{prefix}{index:04d}"
            self.rpc.accounts[f"C-{mint}"] = content or curve_bytes()
            c.handle_ws_text(json.dumps(create(mint, f"C-{mint}")), self.clock.wall_ms())
            self.clock.t += 0.01
            mints.append(mint)
        return mints

    def events(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for path in sorted((self.root / "events").glob("*.jsonl")):
            out.extend(read_jsonl(path))
        return out

    def curves(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for path in sorted((self.root / "curves").glob("*.jsonl.gz")):
            out.extend(read_gz(path))
        return out

    def polls(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for path in sorted((self.root / "polls").glob("*.jsonl")):
            out.extend(read_jsonl(path))
        return out

    def ws_lines(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for path in sorted((self.root / "ws").glob("*.jsonl.gz")):
            out.extend(read_gz(path))
        return out

    def of_type(self, etype: str, **match: Any) -> list[dict[str, Any]]:
        return [
            e
            for e in self.events()
            if e.get("type") == etype and all(e.get(k) == v for k, v in match.items())
        ]


class Decoding(unittest.TestCase):
    def test_live_sol_curve(self) -> None:
        decoded = pc.decode_curve(bytes.fromhex(LIVE_HEX))
        assert decoded is not None
        self.assertEqual(decoded["virtual_token_reserves"], 1_071_760_364_562_489)
        self.assertEqual(decoded["virtual_quote_reserves"], 30_034_699_205)
        self.assertEqual(decoded["real_token_reserves"], 791_860_364_562_489)
        self.assertEqual(decoded["real_quote_reserves"], 34_699_205)
        self.assertEqual(decoded["token_total_supply"], 1_000_000_000_000_000)
        self.assertFalse(decoded["complete"])
        self.assertTrue(decoded["quote_is_sol"])
        self.assertEqual(decoded["creator_fee_bps"], 0)
        self.assertEqual(decoded["initial_virtual_quote_reserves"], 30_000_000_000)
        self.assertAlmostEqual(pc.curve_progress(decoded), 0.034699205 / 85)

    def test_migrated_curve_is_complete_and_empty(self) -> None:
        decoded = pc.decode_curve(bytes.fromhex(MIGRATED_HEX))
        assert decoded is not None
        self.assertTrue(decoded["complete"])
        self.assertEqual(decoded["real_quote_reserves"], 0)
        self.assertEqual(pc.curve_progress(decoded), 1.0)

    def test_other_quote_token_is_flagged_and_progress_uses_tokens(self) -> None:
        decoded = pc.decode_curve(bytes.fromhex(PUMP_QUOTED_HEX))
        assert decoded is not None
        self.assertFalse(decoded["quote_is_sol"])
        self.assertEqual(decoded["quote_mint"], "pumpCmXqMfrsAkQ5r49WcJnRayYRqmXz6ae8H7H9Dfn")
        self.assertEqual(decoded["creator_fee_bps"], 300)
        self.assertEqual(decoded["virtual_quote_reserves"], 975_008_567_639)
        self.assertEqual(pc.curve_progress(decoded), 0.0)
        decoded["real_token_reserves"] = pc.INITIAL_REAL_TOKENS // 2
        self.assertAlmostEqual(pc.curve_progress(decoded), 0.5)

    def test_not_a_curve(self) -> None:
        self.assertIsNone(pc.decode_curve(b""))
        self.assertIsNone(pc.decode_curve(b"\x00" * 166))
        self.assertIsNone(pc.decode_curve(bytes.fromhex(LIVE_HEX)[:30]))


class WebsocketMessages(Base):
    async def test_create_is_tracked_at_reception_time_and_raw_is_kept(self) -> None:
        c = self.collector()
        msg = create("MINTA", "CURVEA", timestamp=1)  # a payload time of 1970 must be ignored
        c.handle_ws_text(json.dumps(msg), START + 5_000)
        self.assertEqual(c.tracked["MINTA"].curve, "CURVEA")
        self.assertEqual(c.tracked["MINTA"].tracked_ms, START + 5_000)
        line = self.ws_lines()[0]
        self.assertEqual(line, {"received_ms": START + 5_000, "msg": msg})
        self.assertEqual(
            self.of_type("tracked")[0],
            {"type": "tracked", "mint": "MINTA", "curve": "CURVEA", "received_ms": START + 5_000},
        )

    async def test_other_pools_acks_and_garbage_are_stored_but_not_tracked(self) -> None:
        c = self.collector()
        c.handle_ws_text(json.dumps(create("BONK1", "x", pool="bonk")), START)
        c.handle_ws_text(json.dumps({"message": "Subscribed to 'migration' events."}), START + 1)
        c.handle_ws_text("not json {", START + 2)
        c.handle_ws_text(
            json.dumps({"mint": "NOKEY", "txType": "create", "pool": "pump"}), START + 3
        )
        self.assertEqual(c.tracked, {})
        self.assertEqual(len(self.ws_lines()), 4)
        self.assertEqual(self.ws_lines()[2], {"received_ms": START + 2, "text": "not json {"})
        self.assertEqual(c.ws_counts, {"create": 2, "ack": 1, "bad": 1})

    async def test_duplicate_create_does_not_retrack(self) -> None:
        c = self.collector()
        c.handle_ws_text(json.dumps(create("M1", "C1")), START)
        c.handle_ws_text(json.dumps(create("M1", "C1")), START + 9_000)
        self.assertEqual(c.tracked["M1"].tracked_ms, START)
        self.assertEqual(len(self.of_type("tracked")), 1)

    async def test_migrate_is_recorded_once_for_tracked_mints_only(self) -> None:
        c = self.collector()
        c.handle_ws_text(json.dumps(create("M1", "C1")), START)
        mig = {"signature": "x", "mint": "M1", "txType": "migrate", "pool": "pump-amm"}
        c.handle_ws_text(json.dumps(mig), START + 100)
        c.handle_ws_text(json.dumps(mig), START + 200)
        c.handle_ws_text(json.dumps({**mig, "mint": "OTHER"}), START + 300)
        self.assertEqual(c.tracked["M1"].migrate_ms, START + 100)
        self.assertEqual(
            self.of_type("migrate_seen"),
            [{"type": "migrate_seen", "mint": "M1", "received_ms": START + 100}],
        )


class Polling(Base):
    async def test_first_poll_writes_every_curve_with_time_slot_and_raw_bytes(self) -> None:
        c = self.collector()
        self.add(c, 2)
        self.clock.jump(30)
        line = await c.poll_once()
        lines = self.curves()
        self.assertEqual(len(lines), 2)
        first = lines[0]
        self.assertEqual(first["mint"], "M0000")
        self.assertEqual(first["curve"], "C-M0000")
        self.assertTrue(first["exists"])
        self.assertEqual(first["data_b64"], curve_bytes())
        self.assertEqual(first["slot"], 400_000_025)
        self.assertAlmostEqual(first["received_ms"] - first["request_ms"], 200, delta=1)
        self.assertEqual(first["decoded"]["real_token_reserves"], 793_100_000_000_000)
        self.assertEqual(
            (line["tracked"], line["queried"], line["changed"], line["calls"]), (2, 2, 2, 1)
        )

    async def test_unchanged_curves_are_not_repeated_but_the_poll_is_recorded(self) -> None:
        c = self.collector()
        self.add(c, 3)
        await c.poll_once()
        self.rpc.accounts["C-M0001"] = curve_bytes(
            real_quote=5 * 10**9, real_tokens=700_000_000_000_000
        )
        line = await c.poll_once()
        self.assertEqual(line["changed"], 1)
        self.assertEqual(line["queried"], 3)
        self.assertEqual(len(self.curves()), 4)
        self.assertEqual(self.curves()[-1]["mint"], "M0001")
        self.assertAlmostEqual(self.curves()[-1]["decoded"]["progress"], 5 / 85)
        quiet = await c.poll_once()
        self.assertEqual((quiet["changed"], len(self.curves())), (0, 4))
        self.assertEqual(len(self.polls()), 3)
        self.assertEqual(len(quiet["batches"]), 1)

    async def test_batches_of_100_and_calls_are_paced(self) -> None:
        c = self.collector(max_calls_per_second=0.5)
        self.add(c, 250)
        line = await c.poll_once()
        self.assertEqual([len(call) for call in self.rpc.calls], [100, 100, 50])
        self.assertEqual(line["calls"], 3)
        gaps = [b - a for a, b in zip(self.rpc.call_times, self.rpc.call_times[1:])]
        self.assertTrue(all(g >= 2.0 - 1e-6 for g in gaps), gaps)  # 0.5 calls/s -> 2 s apart

    async def test_missing_account_is_one_exists_false_line(self) -> None:
        c = self.collector()
        self.add(c, 1)
        self.rpc.accounts["C-M0000"] = None
        await c.poll_once()
        await c.poll_once()
        lines = self.curves()
        self.assertEqual(len(lines), 1)
        self.assertFalse(lines[0]["exists"])
        self.assertNotIn("data_b64", lines[0])

    async def test_failed_batch_is_listed_and_the_rest_is_kept(self) -> None:
        c = self.collector(retries=0)
        mints = self.add(c, 150)
        self.rpc.script = [None, OSError("boom")]  # first batch fine, second fails
        line = await c.poll_once()
        self.assertEqual(line["failed_batches"], [mints[100:]])
        self.assertEqual((line["queried"], line["calls"], line["failed_calls"]), (100, 2, 1))
        self.assertEqual(len(self.curves()), 100)
        self.assertNotIn("failed_entirely", line)

    async def test_retry_then_success(self) -> None:
        c = self.collector(retries=2, retry_base=3.0)
        self.add(c, 1)
        self.rpc.script = [(503, {}, b"busy")]
        line = await c.poll_once()
        self.assertEqual((line["calls"], line["failed_calls"], line["queried"]), (2, 1, 1))
        self.assertEqual(line["failed_batches"], [])
        self.assertIn(3.0, self.clock.sleeps)

    async def test_429_honours_retry_after_and_slows_down_then_recovers(self) -> None:
        c = self.collector(retries=1)
        self.add(c, 1)
        self.rpc.script = [(429, {"retry-after": "7"}, b"slow down")]
        line = await c.poll_once()
        self.assertEqual((line["http_429"], line["queried"]), (1, 1))
        self.assertIn(7.0, self.clock.sleeps)
        self.assertEqual(c._spacing_mult, 2.0)
        for _ in range(20):
            await c.poll_once()
        self.assertEqual(c._spacing_mult, 1.0)

    async def test_whole_poll_failing_is_a_gap_event(self) -> None:
        c = self.collector(retries=0)
        self.add(c, 2)
        self.rpc.script = [OSError("down")]
        line = await c.poll_once()
        self.assertTrue(line["failed_entirely"])
        self.assertEqual(len(self.of_type("gap", kind="poll")), 1)
        self.assertEqual(self.curves(), [])

    async def test_malformed_body_counts_as_failure(self) -> None:
        c = self.collector(retries=0)
        self.add(c, 1)
        self.rpc.script = [(200, {}, b'{"result": {"value": []}}')]
        line = await c.poll_once()
        self.assertEqual(line["failed_calls"], 1)
        self.assertEqual(len(line["failed_batches"]), 1)

    async def test_gap_between_polls_is_flagged(self) -> None:
        c = self.collector()
        self.add(c, 1)
        await c.poll_once()
        self.clock.jump(600)
        line = await c.poll_once()
        self.assertGreaterEqual(line["after_gap_ms"], 600_000)


class Untracking(Base):
    async def test_stale_curve_below_25_percent_after_45_minutes(self) -> None:
        c = self.collector()
        self.add(c, 2)
        self.rpc.accounts["C-M0001"] = curve_bytes(real_quote=40 * 10**9)  # 47 %
        await c.poll_once()
        self.clock.jump(46 * 60)
        line = await c.poll_once()
        self.assertEqual(line["untracked"], ["M0000"])
        event = self.of_type("untracked")[0]
        self.assertEqual((event["mint"], event["reason"]), ("M0000", "stale"))
        self.assertEqual(event["last_progress"], 0.0)
        self.assertEqual(event["received_ms"], line["end_ms"])
        self.assertEqual(list(c.tracked), ["M0001"])

    async def test_expired_after_48_hours_even_if_advanced(self) -> None:
        c = self.collector(poll_seconds=3600)
        self.add(c, 1)
        self.rpc.accounts["C-M0000"] = curve_bytes(real_quote=60 * 10**9)
        await c.poll_once()
        self.clock.jump(48 * 3600 + 1)
        await c.poll_once()
        self.assertEqual(self.of_type("untracked")[0]["reason"], "expired")

    async def test_migrate_message_untracks_after_the_grace_not_before(self) -> None:
        c = self.collector()
        self.add(c, 1)
        self.rpc.accounts["C-M0000"] = curve_bytes(real_quote=80 * 10**9)
        await c.poll_once()
        c.handle_ws_text(
            json.dumps({"mint": "M0000", "txType": "migrate", "pool": "pump-amm"}),
            self.clock.wall_ms(),
        )
        self.clock.jump(300)
        await c.poll_once()
        self.assertIn("M0000", c.tracked)
        self.clock.jump(301)
        await c.poll_once()
        event = self.of_type("untracked")[0]
        self.assertEqual(event["reason"], "migrated")
        self.assertIsNotNone(event["migrate_ms"])

    async def test_complete_account_untracks_after_the_grace(self) -> None:
        c = self.collector()
        self.add(c, 1)
        await c.poll_once()
        self.rpc.accounts["C-M0000"] = curve_bytes(complete=True, real_tokens=0)
        await c.poll_once()
        self.assertIsNotNone(c.tracked["M0000"].complete_ms)
        self.clock.jump(601)
        await c.poll_once()
        self.assertEqual(self.of_type("untracked")[0]["reason"], "migrated")

    async def test_capacity_drops_the_least_advanced_of_the_oldest(self) -> None:
        c = self.collector(max_tracked=3, stale_age_s=10**9)
        self.add(c, 4)
        self.rpc.accounts["C-M0000"] = curve_bytes(real_quote=50 * 10**9)
        self.rpc.accounts["C-M0001"] = curve_bytes(real_quote=1 * 10**9)
        self.rpc.accounts["C-M0002"] = curve_bytes(real_quote=30 * 10**9)
        self.rpc.accounts["C-M0003"] = curve_bytes(real_quote=0)
        line = await c.poll_once()
        # oldest half of 4 = M0000, M0001; the less advanced of them goes (not the newest M0003)
        self.assertEqual(line["untracked"], ["M0001"])
        self.assertEqual(self.of_type("untracked")[0]["reason"], "capacity")
        self.assertEqual(len(c.tracked), 3)

    async def test_untracked_curve_is_no_longer_queried(self) -> None:
        c = self.collector()
        self.add(c, 1)
        await c.poll_once()
        self.clock.jump(46 * 60)
        await c.poll_once()
        calls = len(self.rpc.calls)
        line = await c.poll_once()
        self.assertEqual((len(self.rpc.calls), line["tracked"]), (calls, 0))

    async def test_thresholds_are_parameters(self) -> None:
        c = self.collector(stale_age_s=60, stale_progress=0.5)
        self.add(c, 1)
        self.rpc.accounts["C-M0000"] = curve_bytes(real_quote=30 * 10**9)  # 35 % < 50 %
        await c.poll_once()
        self.clock.jump(61)
        await c.poll_once()
        self.assertEqual(self.of_type("untracked")[0]["reason"], "stale")


class Restarts(Base):
    async def test_restart_keeps_tracked_curves_and_does_not_duplicate_lines(self) -> None:
        c = self.collector()
        self.add(c, 3)
        await c.poll_once()
        c.write_heartbeat()
        c.save_state()
        self.clock.jump(120)
        c2 = self.collector()
        self.assertEqual(sorted(c2.tracked), ["M0000", "M0001", "M0002"])
        before = len(self.curves())
        line = await c2.poll_once()
        self.assertEqual((line["changed"], len(self.curves())), (0, before))
        gap = self.of_type("gap", kind="restart")
        self.assertEqual(len(gap), 1)
        self.assertGreaterEqual(gap[0]["end_ms"] - gap[0]["start_ms"], 120_000)

    async def test_first_start_has_no_restart_gap(self) -> None:
        self.collector()
        self.assertEqual(self.of_type("gap"), [])

    async def test_crash_without_state_save_replays_events(self) -> None:
        c = self.collector()
        self.add(c, 2)
        c.save_state()
        self.add(c, 1, prefix="N")  # tracked after the save, then "crash"
        self.clock.jump(5)
        c.handle_ws_text(
            json.dumps({"mint": "M0000", "txType": "migrate", "pool": "x"}), self.clock.wall_ms()
        )
        self.clock.jump(46 * 60)
        await c.poll_once()  # untracks stale curves, no save yet (state_every_polls = 5)
        c2 = self.collector()
        self.assertEqual(sorted(c2.tracked), sorted(c.tracked))
        self.assertNotIn("M0001", c2.tracked)

    async def test_corrupt_state_is_rebuilt_from_events_and_rewrites_contents(self) -> None:
        c = self.collector()
        self.add(c, 2)
        await c.poll_once()
        c.save_state()
        (self.root / "state.json").write_text("{ torn", encoding="utf-8")
        c2 = self.collector()
        self.assertEqual(sorted(c2.tracked), ["M0000", "M0001"])
        line = await c2.poll_once()
        self.assertEqual(line["changed"], 2)  # last contents lost: written again, never lost

    async def test_state_file_survives_and_is_atomic(self) -> None:
        c = self.collector()
        self.add(c, 1)
        c.save_state()
        state = json.loads((self.root / "state.json").read_text(encoding="utf-8"))
        self.assertEqual(state["tracked"]["M0000"]["curve"], "C-M0000")
        self.assertFalse((self.root / "state.json.tmp").exists())

    async def test_state_is_saved_every_few_polls(self) -> None:
        c = self.collector(state_every_polls=2)
        self.add(c, 1)
        await c.poll_once()
        self.assertFalse((self.root / "state.json").exists())
        await c.poll_once()
        self.assertTrue((self.root / "state.json").exists())


class WebsocketLoop(Base):
    async def drive(self, c: Collector, connect: FakeConnect, sessions: int) -> None:
        c._stop = asyncio.Event()
        task = asyncio.create_task(c.ws_loop())
        for _ in range(2000):
            await asyncio.sleep(0)
            if len(connect.sockets) >= sessions and all(not s.script for s in connect.sockets):
                await asyncio.sleep(0.2)  # let the last session consume and the silence fire
                break
        c._stop.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    async def test_subscribes_to_new_tokens_and_migrations_on_one_connection(self) -> None:
        connect = FakeConnect([[create("M1", "C1")]])
        c = self.collector(connect)
        await self.drive(c, connect, 1)
        self.assertEqual(
            [m["method"] for m in connect.sockets[0].sent],
            ["subscribeNewToken", "subscribeMigration"],
        )
        self.assertEqual(connect.urls[0], pc.WS_URL)
        self.assertIn("M1", c.tracked)
        self.assertEqual(connect.max_open, 1)

    async def test_reconnect_resubscribes_and_records_the_gap(self) -> None:
        connect = FakeConnect(
            [[create("M1", "C1"), ConnectionError("dropped")], [create("M2", "C2")]]
        )
        c = self.collector(connect, ws_backoff_initial=5.0)
        await self.drive(c, connect, 2)
        self.assertEqual(len(connect.sockets), 2)
        self.assertEqual(connect.max_open, 1)
        self.assertEqual(
            [m["method"] for m in connect.sockets[1].sent],
            ["subscribeNewToken", "subscribeMigration"],
        )
        gaps = self.of_type("gap", kind="ws")
        self.assertEqual(len(gaps), 1)
        first, second = [line["received_ms"] for line in self.ws_lines()]
        self.assertEqual((gaps[0]["start_ms"], gaps[0]["end_ms"]), (first, second))
        self.assertGreaterEqual(second - first, 5_000)  # it waited before reconnecting
        self.assertEqual(sorted(c.tracked), ["M1", "M2"])

    async def test_silence_forces_a_reconnect(self) -> None:
        connect = FakeConnect([["HANG"], [create("M2", "C2")]])
        c = self.collector(connect)
        await self.drive(c, connect, 2)
        self.assertEqual(len(connect.sockets), 2)
        self.assertEqual(connect.max_open, 1)
        self.assertIn("M2", c.tracked)

    async def test_waits_grow_when_the_connection_keeps_failing(self) -> None:
        connect = FakeConnect(["REFUSE", "REFUSE", "REFUSE", [create("M1", "C1")]])
        c = self.collector(connect, ws_backoff_initial=1.0, ws_backoff_max=3.0)
        await self.drive(c, connect, 4)
        self.assertEqual(self.clock.sleeps[:3], [1.0, 2.0, 3.0])
        self.assertEqual(len(self.of_type("gap", kind="ws")), 1)  # one open gap, closed once

    async def test_bytes_messages_are_decoded(self) -> None:
        connect = FakeConnect([[json.dumps(create("M1", "C1")).encode()]])
        c = self.collector(connect)
        await self.drive(c, connect, 1)
        self.assertIn("M1", c.tracked)


class HeartbeatAndRun(Base):
    async def test_heartbeat_line(self) -> None:
        c = self.collector()
        self.add(c, 2)
        await c.poll_once()
        self.clock.jump(60)
        line = c.write_heartbeat()
        stored = read_jsonl(next((self.root / "heartbeat").glob("*.jsonl")))[0]
        self.assertEqual(stored, line)
        self.assertEqual(line["tracked"], 2)
        self.assertEqual(line["ws_msgs"], {"create": 2})
        self.assertEqual(line["polls"], 1)
        self.assertEqual(line["last_ws_ms"], self.ws_lines()[-1]["received_ms"])
        self.assertIsNotNone(line["last_poll_end_ms"])
        self.assertFalse(line["ws_connected"])

    async def test_run_for_a_while_writes_everything_and_stops_cleanly(self) -> None:
        connect = FakeConnect([[create("M1", "C1")]])
        self.rpc.accounts["C1"] = curve_bytes()
        c = self.collector(connect, poll_seconds=0.05, heartbeat_s=0.05, ws_silence_s=30)
        await c.run(max_seconds=0.4)
        self.assertGreaterEqual(len(self.polls()), 1)
        self.assertEqual(len(self.curves()), 1)
        beats = read_jsonl(next((self.root / "heartbeat").glob("*.jsonl")))
        self.assertGreaterEqual(len(beats), 2)
        self.assertTrue(beats[-1].get("stopping"))
        self.assertTrue((self.root / "state.json").exists())
        self.assertFalse(c.ws_connected)
        self.assertEqual(connect.open_now, 0)
        # the state saved at exit holds the curve and what was last seen
        again = self.collector()
        self.assertEqual(again.tracked["M1"].last_key, curve_bytes())

    async def test_request_stop_ends_run(self) -> None:
        connect = FakeConnect([[]])
        c = self.collector(connect, ws_silence_s=30)
        runner = asyncio.create_task(c.run())
        await asyncio.sleep(0.05)
        c.request_stop()
        await asyncio.wait_for(runner, timeout=5)


class Cli(unittest.TestCase):
    def test_dry_run_prints_configuration_and_touches_nothing(self) -> None:
        import io
        from contextlib import redirect_stdout

        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = pc.main(["--dry-run", "--max-tracked", "10"])
        self.assertEqual(code, 0)
        info = json.loads(buffer.getvalue())
        self.assertEqual(info["settings"]["max_tracked"], 10)
        self.assertTrue(info["root"].endswith("pump_curves"))
        self.assertEqual(info["settings"]["rpc_url"], "https://api.mainnet-beta.solana.com")


if __name__ == "__main__":
    unittest.main()
