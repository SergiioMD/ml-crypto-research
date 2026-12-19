"""Pool watcher: migration source, resolution, budgeted polling, restarts (no network).

The two migration transactions and their pool accounts in ``fixtures/pool_watch_migrations.json``
are real (public RPC, 2026-11-12): a standard pool and a mayhem pool. Vault accounts and every
other payload are synthetic. Time is a fake clock and nothing really sleeps.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import gzip
import json
import logging
import struct
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cryptolab.solana.chain.pumpswap import PUMP_AMM_PROGRAM, WSOL, decode_pool
from cryptolab.solana.collect import pool_watch as pw
from cryptolab.solana.collect.pool_watch import Pending, Pool, Settings, Watcher

logging.getLogger("cryptolab.solana.collect.pool_watch").addHandler(logging.NullHandler())
START = int(datetime(2026, 11, 12, 10, 0, 0, tzinfo=UTC).timestamp() * 1000)
FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "pool_watch_migrations.json").read_text(encoding="utf-8")
)
STANDARD, MAYHEM = FIXTURE["standard"], FIXTURE["mayhem"]
STD_POOL = "FUsn1YA2gxeEzF27Zzyh11FuezX1qRyswALPP5JR69MK"
STD_BASE_VAULT = "es6Pa2jthUErq4YRL181dgQrV2Ff8nJ6mGcqGGxDoUR"
STD_QUOTE_VAULT = "5EptCQ2xEVceNm6BrPCHtggDLmuaC47am2ncaEsovdPk"
STD_MINT = "A1D74fA9RqeQcxdJNC67pzanVaiySyJPwcTUoyPBpump"
MAY_POOL = "HhVHEV7RK5CgCMb5NgQDNMxtj56zBeU5CmypZbNYwK6M"


def token_account(amount: int) -> str:
    """A synthetic token account (165 bytes) with ``amount`` at byte 64, as base64."""
    data = bytearray(165)
    struct.pack_into("<Q", data, 64, amount)
    return base64.b64encode(bytes(data)).decode()


def pool_account(virtual_quote: int = 17_584_005_064, base: str | None = None) -> str:
    """The real standard pool account with ``virtual_quote_reserves`` replaced."""
    data = bytearray(base64.b64decode(base or STANDARD["pool_account"]["value"]["data"][0]))
    struct.pack_into("<q", data, 245, virtual_quote)  # i128 little endian, small positive value
    return base64.b64encode(bytes(data)).decode()


def write_source(
    root: Path, day: str, messages: list[tuple[int, dict[str, Any]]], *, tail_cut: int = 0
) -> Path:
    """One gzip member per message, as pump_curves writes them; ``tail_cut`` truncates the end."""
    path = root / "ws" / f"{day}.jsonl.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = b""
    for received_ms, msg in messages:
        line = json.dumps({"received_ms": received_ms, "msg": msg}).encode() + b"\n"
        blob += gzip.compress(line)
    with path.open("ab") as handle:
        handle.write(blob[: len(blob) - tail_cut] if tail_cut else blob)
    return path


def migrate(sig: str, mint: str = STD_MINT) -> dict[str, Any]:
    return {"signature": sig, "mint": mint, "txType": "migrate", "pool": "pump-amm"}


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
    """A fake public RPC: transactions, accounts, scripted failures; records every call."""

    def __init__(self, clock: FakeClock, latency: float = 0.2) -> None:
        self.clock, self.latency = clock, latency
        self.txs: dict[str, Any] = {}
        self.accounts: dict[str, str | None] = {}
        self.owners: dict[str, str] = {}
        self.script: list[Any] = []
        self.calls: list[tuple[str, Any]] = []
        self.call_times: list[float] = []
        self.slot = 500_000_000

    def __call__(self, payload: dict[str, Any]) -> tuple[int, dict[str, str], bytes]:
        method, params = payload["method"], payload["params"]
        self.calls.append((method, params))
        self.call_times.append(self.clock.monotonic())
        self.clock.t += self.latency
        if self.script:
            item = self.script.pop(0)
            if isinstance(item, Exception):
                raise item
            if item is not None:
                return item
        self.slot += 25
        if method == "getTransaction":
            result: Any = self.txs.get(params[0])
        elif method == "getAccountInfo":
            data = self.accounts.get(params[0])
            result = {
                "context": {"slot": self.slot},
                "value": None
                if data is None
                else {
                    "data": [data, "base64"],
                    "owner": self.owners.get(params[0], PUMP_AMM_PROGRAM),
                    "lamports": 1,
                    "executable": False,
                    "space": 1,
                },
            }
        elif method == "getMultipleAccounts":
            values = [
                None
                if self.accounts.get(k) is None
                else {
                    "data": [self.accounts[k], "base64"],
                    "owner": self.owners.get(k, "Tokenkeg"),
                    "lamports": 1,
                    "executable": False,
                    "space": 1,
                }
                for k in params[0]
            ]
            result = {"context": {"slot": self.slot}, "value": values}
        else:
            raise AssertionError(method)
        return 200, {}, json.dumps({"jsonrpc": "2.0", "result": result, "id": 1}).encode()

    def methods(self) -> list[str]:
        return [m for m, _ in self.calls]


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
        self.root = Path(self._tmp.name) / "pool_watch"
        self.source = Path(self._tmp.name) / "pump_curves"
        self.clock = FakeClock()
        self.rpc = FakeRpc(self.clock)
        self.rpc.txs[STANDARD["signature"]] = STANDARD["tx"]
        self.rpc.accounts[STD_POOL] = STANDARD["pool_account"]["value"]["data"][0]
        self.rpc.txs[MAYHEM["signature"]] = MAYHEM["tx"]
        self.rpc.accounts[MAY_POOL] = MAYHEM["pool_account"]["value"]["data"][0]

    def watcher(self, **settings: Any) -> Watcher:
        params: dict[str, Any] = dict(retry_base=1.0, resolve_retry_base_s=5.0)
        params.update(settings)
        return Watcher(
            self.root,
            self.source,
            Settings(**params),
            transport=self.rpc,
            wall_ms=self.clock.wall_ms,
            monotonic=self.clock.monotonic,
            sleep=self.clock.sleep,
        )

    def add_pools(
        self, w: Watcher, n: int, *, tracked_ms: int | None = None, prefix: str = "P"
    ) -> list[Pool]:
        out = []
        for index in range(n):
            ix = w.next_ix
            w.next_ix += 1
            name = f"{prefix}{index:04d}"
            pool = Pool(
                ix,
                name,
                f"mint-{name}",
                f"sig-{name}",
                f"B-{name}",
                f"Q-{name}",
                START,
                tracked_ms if tracked_ms is not None else self.clock.wall_ms(),
            )
            w.pools[name] = pool
            self.rpc.accounts[pool.base_vault] = token_account(1_000 + index)
            self.rpc.accounts[pool.quote_vault] = token_account(2_000 + index)
            self.rpc.accounts[name] = pool_account()
            self.rpc.owners[pool.base_vault] = "Tokenz"
            out.append(pool)
        w._dirty = True
        return out

    def events(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for path in sorted((self.root / "events").glob("*.jsonl")):
            out.extend(read_jsonl(path))
        return out

    def of_type(self, etype: str, **match: Any) -> list[dict[str, Any]]:
        return [
            e
            for e in self.events()
            if e.get("type") == etype and all(e.get(k) == v for k, v in match.items())
        ]

    def gz(self, folder: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for path in sorted((self.root / folder).glob("*.jsonl.gz")):
            out.extend(read_gz(path))
        return out


class Decoding(unittest.TestCase):
    def test_token_amount_at_byte_64(self) -> None:
        self.assertEqual(pw.decode_token_amount(base64.b64decode(token_account(123_456))), 123_456)
        self.assertIsNone(pw.decode_token_amount(b"\x00" * 71))

    def test_pool_state_from_real_account(self) -> None:
        raw = {
            "base": token_account(5),
            "quote": token_account(7),
            "pool": STANDARD["pool_account"]["value"]["data"][0],
        }
        state = pw.decode_pool_state(raw)
        self.assertEqual((state["base_amount"], state["quote_amount"]), (5, 7))
        self.assertEqual(state["virtual_quote_reserves"], 17_584_005_064)
        self.assertEqual(state["protocol_fees"], 4150)
        self.assertEqual(state["creator_fees"], 496259)

    def test_missing_accounts_decode_to_none(self) -> None:
        state = pw.decode_pool_state({"base": None, "quote": None, "pool": None})
        self.assertEqual(set(state.values()), {None})

    def test_pool_account_helper_patches_the_field(self) -> None:
        decoded = decode_pool(base64.b64decode(pool_account(42)))
        self.assertEqual(decoded["virtual_quote_reserves"], 42)


class Source(Base):
    async def test_reads_only_migrations_and_remembers_the_position(self) -> None:
        w = self.watcher()
        write_source(
            self.source,
            "2026-11-12",
            [
                (START, {"txType": "create", "mint": "X", "pool": "pump"}),
                (START + 5, migrate("S1")),
                (START + 9, {"message": "ack"}),
                (START + 11, migrate("S2", "M2")),
            ],
        )
        found, offsets = w.read_source()
        self.assertEqual(
            [(ms, m["signature"]) for ms, m in found], [(START + 5, "S1"), (START + 11, "S2")]
        )
        w.source_offsets = offsets
        self.assertEqual(w.read_source()[0], [])
        write_source(self.source, "2026-11-12", [(START + 20, migrate("S3", "M3"))])
        found, _ = w.read_source()
        self.assertEqual([m["signature"] for _, m in found], ["S3"])

    async def test_a_member_still_being_written_is_left_for_the_next_read(self) -> None:
        w = self.watcher()
        path = write_source(self.source, "2026-11-12", [(START, migrate("S1"))])
        write_source(self.source, "2026-11-12", [(START + 1, migrate("S2", "M2"))], tail_cut=6)
        found, offsets = w.read_source()
        self.assertEqual([m["signature"] for _, m in found], ["S1"])
        w.source_offsets = offsets
        with path.open("ab") as handle:  # the writer finishes the member
            handle.write(
                gzip.compress(
                    json.dumps({"received_ms": START + 1, "msg": migrate("S2", "M2")}).encode()
                    + b"\n"
                )[-6:]
            )
        found, _ = w.read_source()
        self.assertEqual([m["signature"] for _, m in found], ["S2"])

    async def test_source_files_are_never_modified(self) -> None:
        w = self.watcher()
        path = write_source(self.source, "2026-11-12", [(START, migrate("S1"))])
        before = path.read_bytes()
        w.read_source()
        await w.cycle()
        self.assertEqual(path.read_bytes(), before)

    async def test_missing_source_folder_is_harmless(self) -> None:
        w = self.watcher()
        self.assertEqual(w.read_source()[0], [])
        line = await w.cycle()
        self.assertEqual(line["queued"], 0)

    async def test_corrupt_member_is_counted_and_does_not_loop(self) -> None:
        w = self.watcher()
        path = self.source / "ws" / "2026-11-12.jsonl.gz"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"\x1f\x8b\x08\x00garbage-that-is-not-gzip" * 3)
        found, _ = w.read_source()
        self.assertEqual(found, [])
        self.assertEqual(w.stats["source_errors"], 1)

    async def test_queueing_writes_an_event_and_skips_known_signatures(self) -> None:
        w = self.watcher()
        write_source(self.source, "2026-11-12", [(START - 7_000, migrate("S1"))])
        self.assertEqual(w._queue_new(), 1)
        w.source_offsets = {}  # as if the position were lost
        self.assertEqual(w._queue_new(), 0)
        queued = self.of_type("queued")
        self.assertEqual(len(queued), 1)
        self.assertEqual(
            (queued[0]["migrate_ms"], queued[0]["received_ms"]), (START - 7_000, START)
        )


class Resolution(Base):
    async def resolve_one(
        self, w: Watcher, sig: str, mint: str = STD_MINT, migrate_ms: int | None = None
    ) -> None:
        now = self.clock.wall_ms()
        item = Pending(
            sig, mint, migrate_ms if migrate_ms is not None else now - 3_000, now, next_try_ms=now
        )
        w.pending[sig] = item
        w.known.add(sig)
        await w.resolve(item)

    async def test_standard_migration_is_resolved_stored_and_watched(self) -> None:
        w = self.watcher()
        await self.resolve_one(w, STANDARD["signature"])
        event = self.of_type("resolved")[0]
        self.assertEqual(event["pool"], STD_POOL)
        self.assertEqual(event["base_mint"], STD_MINT)
        self.assertEqual(event["quote_mint"], WSOL)
        self.assertEqual(event["pool_base_token_account"], STD_BASE_VAULT)
        self.assertEqual(event["pool_quote_token_account"], STD_QUOTE_VAULT)
        self.assertEqual(event["base_reserve_after_migration"], 206_420_247_129_577)
        self.assertEqual(event["quote_reserve_after_migration"], 67_604_935_956)
        self.assertEqual(event["virtual_quote_at_creation"], 17_584_505_473)
        self.assertEqual(event["virtual_quote_reserves"], 17_584_005_064)
        self.assertEqual(event["creator"], "2vc4ZNYuMZP82Ft4S6cZkzpeRPYUXqc87XGyLd5PeRNb")
        self.assertFalse(event["is_mayhem_mode"])
        self.assertTrue(event["watch"])
        self.assertEqual(event["skip_reasons"], [])
        self.assertEqual(event["ix"], 0)
        self.assertEqual(event["attempts"], 1)
        self.assertEqual(self.rpc.methods(), ["getTransaction", "getAccountInfo"])
        self.assertEqual(list(w.pools), [STD_POOL])
        self.assertEqual(w.pools[STD_POOL].tracked_ms, event["resolved_ms"])
        raw = self.gz("txs")[0]
        self.assertEqual(raw["tx"], STANDARD["tx"])
        self.assertEqual(raw["signature"], STANDARD["signature"])
        self.assertEqual(w.pending, {})

    async def test_mayhem_pool_is_resolved_and_stored_but_not_watched(self) -> None:
        w = self.watcher()
        await self.resolve_one(
            w, MAYHEM["signature"], "2csAvpzH4Y7jRUiVVK6D3Cv5AQ4tmx9sCh2Ygs73pump"
        )
        event = self.of_type("resolved")[0]
        self.assertFalse(event["watch"])
        self.assertEqual(event["skip_reasons"], ["mayhem"])
        self.assertNotIn("ix", event)
        self.assertEqual(w.pools, {})
        self.assertEqual(len(self.gz("txs")), 1)

    async def test_non_sol_quote_is_skipped_with_its_reason(self) -> None:
        tx = copy.deepcopy(STANDARD["tx"])
        other = "8nytata1aMp19E6FtCf4Sy2iCV9hY6M5Y49JHPJQpump"
        keys = tx["transaction"]["message"]["accountKeys"]
        loaded = tx["meta"].get("loadedAddresses") or {}
        for group in (keys, loaded.get("writable", []), loaded.get("readonly", [])):
            for index, key in enumerate(group):
                if key == WSOL:
                    group[index] = other
        self.rpc.txs["SIGQ"] = tx
        w = self.watcher()
        await self.resolve_one(w, "SIGQ")
        event = self.of_type("resolved")[0]
        self.assertFalse(event["watch"])
        self.assertIn("quote_not_sol", event["skip_reasons"])

    async def test_watch_non_standard_polls_them_too(self) -> None:
        w = self.watcher(watch_non_standard=True)
        await self.resolve_one(w, MAYHEM["signature"], "m")
        event = self.of_type("resolved")[0]
        self.assertTrue(event["watch"])
        self.assertEqual(event["skip_reasons"], ["mayhem"])
        self.assertEqual(list(w.pools), [MAY_POOL])

    async def test_late_resolution_is_flagged_as_backlog(self) -> None:
        w = self.watcher()
        await self.resolve_one(w, STANDARD["signature"], migrate_ms=START - 3_600_000)
        self.assertTrue(self.of_type("resolved")[0]["backlog"])

    async def test_unreadable_transaction_retries_with_growing_waits_then_gives_up(self) -> None:
        w = self.watcher(resolve_give_up_s=60.0)
        w.known.add("LATE")
        now = self.clock.wall_ms()
        item = Pending("LATE", "M", now, now, next_try_ms=now)
        w.pending["LATE"] = item
        delays = []
        for _ in range(8):
            if "LATE" not in w.pending:
                break
            before = self.clock.wall_ms()
            await w.resolve(item)
            if "LATE" in w.pending:
                delays.append((item.next_try_ms - before) // 1000)
                self.clock.jump(item.next_try_ms / 1000 - self.clock.wall_ms() / 1000 + 0.1)
        self.assertEqual(delays[:3], [5, 10, 20])
        failed = self.of_type("resolve_failed")
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0]["reason"], "gave_up:tx_not_found")
        self.assertEqual(w.pending, {})

    async def test_transient_rpc_errors_are_retried_then_succeed(self) -> None:
        w = self.watcher(retries=0)
        self.rpc.script = [OSError("down")]
        await self.resolve_one(w, STANDARD["signature"])
        self.assertIn(STANDARD["signature"], w.pending)
        self.assertEqual(w.pending[STANDARD["signature"]].last_reason, "rpc_error")
        self.clock.jump(10)
        await w.resolve(w.pending[STANDARD["signature"]])
        self.assertEqual(len(self.of_type("resolved")), 1)
        self.assertEqual(w.pending, {})

    async def test_missing_pool_account_is_retried_without_losing_the_transaction(self) -> None:
        w = self.watcher()
        self.rpc.accounts[STD_POOL] = None
        await self.resolve_one(w, STANDARD["signature"])
        self.assertIn(STANDARD["signature"], w.pending)
        self.assertEqual(self.of_type("resolved"), [])
        self.assertEqual(len(self.gz("txs")), 1)

    async def test_noop_and_failed_transactions_are_recorded_as_failures(self) -> None:
        noop = copy.deepcopy(STANDARD["tx"])
        noop["meta"]["innerInstructions"] = []
        noop["transaction"]["message"]["instructions"] = []
        noop["meta"]["logMessages"] = ["Program log: already migrated"]
        self.rpc.txs["NOOP"] = noop
        failed = copy.deepcopy(STANDARD["tx"])
        failed["meta"]["err"] = {"InstructionError": [0, "Custom"]}
        self.rpc.txs["FAILED"] = failed
        w = self.watcher()
        await self.resolve_one(w, "NOOP")
        await self.resolve_one(w, "FAILED")
        reasons = {e["signature"]: e["reason"] for e in self.of_type("resolve_failed")}
        self.assertEqual(
            reasons, {"NOOP": "not_a_migration:noop", "FAILED": "not_a_migration:other"}
        )
        self.assertEqual(w.pending, {})

    async def test_due_resolutions_respect_the_call_budget(self) -> None:
        w = self.watcher()
        for index in range(6):
            sig = f"X{index}"
            self.rpc.txs[sig] = STANDARD["tx"]
            w.pending[sig] = Pending(sig, "m", START + index, START, next_try_ms=START)
        used = await w._resolve_due(4)
        self.assertEqual(used, 4)
        self.assertEqual(len(w.pending), 4)  # two pools resolved (two calls each)


class Polling(Base):
    async def test_first_look_stores_the_raw_accounts_slot_and_time(self) -> None:
        w = self.watcher()
        [pool] = self.add_pools(w, 1)
        self.clock.jump(30)
        line = await w.cycle()
        out = self.gz("accounts")
        self.assertEqual(len(out), 1)
        first = out[0]
        self.assertEqual((first["pool"], first["ix"]), ("P0000", pool.ix))
        self.assertEqual(set(first["accounts"]), {"base", "quote", "pool"})
        self.assertEqual(first["accounts"]["base"], token_account(1_000))
        self.assertEqual(first["decoded"]["base_amount"], 1_000)
        self.assertEqual(first["decoded"]["quote_amount"], 2_000)
        self.assertEqual(first["decoded"]["virtual_quote_reserves"], 17_584_005_064)
        self.assertEqual(first["owners"], ["Tokenz", "Tokenkeg"])
        self.assertEqual(first["slot"], self.rpc.slot)
        self.assertAlmostEqual(first["received_ms"] - first["request_ms"], 200, delta=1)
        self.assertEqual(line["batches"][0]["pools"], [pool.ix])
        self.assertEqual(line["batches"][0]["ms"], first["received_ms"])
        self.assertEqual((line["young_read"], line["old_read"], line["changed"]), (1, 0, 1))

    async def test_unchanged_pool_is_not_repeated_and_only_changed_accounts_are_stored(
        self,
    ) -> None:
        w = self.watcher()
        self.add_pools(w, 2)
        await w.cycle()
        self.rpc.accounts["Q-P0001"] = token_account(2_999)
        line = await w.cycle()
        self.assertEqual(line["changed"], 1)
        lines = self.gz("accounts")
        self.assertEqual(len(lines), 3)
        last = lines[-1]
        self.assertEqual((last["pool"], list(last["accounts"])), ("P0001", ["quote"]))
        self.assertEqual(last["decoded"]["quote_amount"], 2_999)
        self.assertEqual(last["decoded"]["base_amount"], 1_001)  # carried values are current
        self.assertNotIn("owners", last)
        quiet = await w.cycle()
        self.assertEqual((quiet["changed"], len(self.gz("accounts"))), (0, 3))
        self.assertEqual(len(quiet["batches"]), 1)

    async def test_pool_account_change_is_a_change(self) -> None:
        w = self.watcher()
        self.add_pools(w, 1)
        await w.cycle()
        self.rpc.accounts["P0000"] = pool_account(17_000_000_000)
        await w.cycle()
        last = self.gz("accounts")[-1]
        self.assertEqual(list(last["accounts"]), ["pool"])
        self.assertEqual(last["decoded"]["virtual_quote_reserves"], 17_000_000_000)

    async def test_missing_account_is_null_and_stored_once(self) -> None:
        w = self.watcher()
        self.add_pools(w, 1)
        self.rpc.accounts["Q-P0000"] = None
        await w.cycle()
        await w.cycle()
        lines = self.gz("accounts")
        self.assertEqual(len(lines), 1)
        self.assertIsNone(lines[0]["accounts"]["quote"])
        self.assertIsNone(lines[0]["decoded"]["quote_amount"])

    async def test_33_pools_per_call_and_calls_are_paced(self) -> None:
        w = self.watcher(max_calls_per_second=0.5)
        self.add_pools(w, 70)
        line = await w.cycle()
        sizes = [
            len(params[0]) for method, params in self.rpc.calls if method == "getMultipleAccounts"
        ]
        self.assertEqual(sizes, [99, 99, 12])
        self.assertEqual([len(b["pools"]) for b in line["batches"]], [33, 33, 4])
        gaps = [b - a for a, b in zip(self.rpc.call_times, self.rpc.call_times[1:])]
        self.assertTrue(all(g >= 2.0 - 1e-6 for g in gaps), gaps)

    async def test_fixed_call_budget_and_young_pools_first(self) -> None:
        w = self.watcher(calls_per_cycle=3)
        old = self.add_pools(w, 40, tracked_ms=START - 40 * 86_400_000, prefix="O")
        young = self.add_pools(w, 70, tracked_ms=START - 3_600_000, prefix="Y")
        line = await w.cycle()
        self.assertEqual(line["calls"], 3)
        self.assertEqual((line["young_total"], line["young_read"], line["old_read"]), (70, 70, 29))
        read = {ix for b in line["batches"] for ix in b["pools"]}
        self.assertTrue({p.ix for p in young} <= read)
        self.assertEqual(len(read & {p.ix for p in old}), 29)

    async def test_old_pools_rotate_longest_unlooked_first_and_the_delay_is_reported(self) -> None:
        w = self.watcher(calls_per_cycle=1)
        old = self.add_pools(w, 66, tracked_ms=START - 30 * 86_400_000)
        first = await w.cycle()
        second = await w.cycle()
        third = await w.cycle()
        ix = lambda line: set(line["batches"][0]["pools"])  # noqa: E731
        self.assertEqual(ix(first), {p.ix for p in old[:33]})
        self.assertEqual(ix(second), {p.ix for p in old[33:]})
        self.assertEqual(ix(third), ix(first))  # the turn comes round again
        self.assertEqual((first["old_total"], first["old_read"]), (66, 33))
        self.assertGreater(first["old_max_look_age_s"], 29 * 86_400)  # 33 never looked at
        self.assertLess(third["old_max_look_age_s"], 10)

    async def test_pool_is_young_until_24_hours_after_tracking(self) -> None:
        w = self.watcher(calls_per_cycle=1)
        self.add_pools(w, 40, tracked_ms=START - 3_600_000, prefix="Y")
        self.add_pools(w, 33, tracked_ms=START - 2 * 86_400_000, prefix="O")
        line = await w.cycle()
        self.assertEqual((line["young_total"], line["old_total"]), (40, 33))
        self.assertEqual((line["young_read"], line["old_read"]), (33, 0))

    async def test_failed_batch_is_listed_and_the_rest_is_kept(self) -> None:
        w = self.watcher(retries=0)
        pools = self.add_pools(w, 70)
        self.rpc.script = [None, OSError("boom"), None]
        line = await w.cycle()
        self.assertEqual(line["failed_batches"], [[p.ix for p in pools[33:66]]])
        self.assertEqual([len(b["pools"]) for b in line["batches"]], [33, 4])
        self.assertEqual((line["failed_calls"], line["calls"]), (1, 3))
        self.assertEqual(len(self.gz("accounts")), 37)
        self.assertNotIn("failed_entirely", line)

    async def test_whole_cycle_failing_is_a_gap_event(self) -> None:
        w = self.watcher(retries=0)
        self.add_pools(w, 2)
        self.rpc.script = [OSError("down")]
        line = await w.cycle()
        self.assertTrue(line["failed_entirely"])
        self.assertEqual(len(self.of_type("gap", kind="poll")), 1)

    async def test_429_honours_retry_after_and_slows_down(self) -> None:
        w = self.watcher(retries=1)
        self.add_pools(w, 1)
        self.rpc.script = [(429, {"retry-after": "7"}, b"slow")]
        line = await w.cycle()
        self.assertEqual((line["http_429"], len(line["batches"])), (1, 1))
        self.assertIn(7.0, self.clock.sleeps)
        self.assertEqual(w._spacing_mult, 2.0)

    async def test_malformed_response_counts_as_failure(self) -> None:
        w = self.watcher(retries=0)
        self.add_pools(w, 1)
        self.rpc.script = [(200, {}, b'{"result": {"value": []}}')]
        line = await w.cycle()
        self.assertEqual(len(line["failed_batches"]), 1)

    async def test_cycle_resolves_new_migrations_and_then_polls_them(self) -> None:
        w = self.watcher()
        write_source(self.source, "2026-11-12", [(START - 2_000, migrate("S1"))])
        self.rpc.txs["S1"] = STANDARD["tx"]
        self.rpc.accounts[STD_BASE_VAULT] = token_account(9)
        self.rpc.accounts[STD_QUOTE_VAULT] = token_account(10)
        line = await w.cycle()
        self.assertEqual((line["queued"], line["resolved"], line["watched"]), (1, 1, 1))
        self.assertEqual(
            self.rpc.methods(), ["getTransaction", "getAccountInfo", "getMultipleAccounts"]
        )
        self.assertEqual(line["resolve_calls"], 2)
        looked = self.gz("accounts")[0]
        self.assertEqual(looked["pool"], STD_POOL)
        self.assertEqual(looked["decoded"]["base_amount"], 9)

    async def test_resolution_calls_are_capped_per_cycle(self) -> None:
        w = self.watcher(resolve_calls_per_cycle=4, calls_per_cycle=40)
        for index in range(5):
            self.rpc.txs[f"S{index}"] = STANDARD["tx"]
        write_source(
            self.source, "2026-11-12", [(START + i, migrate(f"S{i}", f"m{i}")) for i in range(5)]
        )
        line = await w.cycle()
        self.assertEqual((line["resolve_calls"], line["pending"]), (4, 3))

    async def test_pools_are_untracked_after_the_age_limit(self) -> None:
        w = self.watcher(untrack_days=60)
        self.add_pools(w, 1, tracked_ms=START - 61 * 86_400_000, prefix="A")
        self.add_pools(w, 1, tracked_ms=START - 59 * 86_400_000, prefix="B")
        line = await w.cycle()
        self.assertEqual(line["untracked"], ["A0000"])
        event = self.of_type("untracked")[0]
        self.assertEqual((event["pool"], event["reason"]), ("A0000", "age_limit"))
        self.assertEqual(list(w.pools), ["B0000"])
        await w.cycle()
        self.assertEqual(self.rpc.calls[-1][1][0], ["B-B0000", "Q-B0000", "B0000"])


class Restarts(Base):
    async def test_state_round_trip_keeps_pools_pending_and_positions(self) -> None:
        w = self.watcher()
        self.add_pools(w, 3)
        write_source(self.source, "2026-11-12", [(START, migrate("S1"))])
        self.rpc.txs["S1"] = None
        await w.cycle()
        w.write_heartbeat()
        w.save_state()
        self.clock.jump(120)
        w2 = self.watcher()
        self.assertEqual(sorted(w2.pools), ["P0000", "P0001", "P0002"])
        self.assertEqual(w2.next_ix, 3)
        self.assertEqual(list(w2.pending), ["S1"])
        self.assertEqual(w2.source_offsets, w.source_offsets)
        self.assertIn("S1", w2.known)
        line = await w2.cycle()
        self.assertEqual(line["changed"], 0)  # last seen digests survived: no duplicate lines
        gap = self.of_type("gap", kind="restart")
        self.assertEqual(len(gap), 1)
        self.assertGreaterEqual(gap[0]["end_ms"] - gap[0]["start_ms"], 120_000)

    async def test_first_start_has_no_restart_gap(self) -> None:
        self.watcher()
        self.assertEqual(self.of_type("gap"), [])

    async def test_crash_replays_events_written_after_the_saved_state(self) -> None:
        w = self.watcher()
        write_source(self.source, "2026-11-12", [(START, migrate(STANDARD["signature"]))])
        w.save_state()
        self.rpc.accounts[STD_BASE_VAULT] = token_account(1)
        await w.cycle()  # queues and resolves after the save, then "crash" before saving again
        self.assertIn(STD_POOL, w.pools)
        w2 = self.watcher()
        self.assertEqual(list(w2.pools), [STD_POOL])
        self.assertEqual(w2.pools[STD_POOL].ix, 0)
        self.assertEqual(w2.pending, {})
        self.assertEqual(w2.next_ix, 1)
        # the source position in the old state is behind: the signature is known, not re-queued
        self.assertEqual(w2._queue_new(), 0)

    async def test_corrupt_state_is_rebuilt_from_events(self) -> None:
        w = self.watcher()
        write_source(
            self.source,
            "2026-11-12",
            [(START, migrate(STANDARD["signature"])), (START + 1, migrate("PENDING", "mp"))],
        )
        self.rpc.txs["PENDING"] = None
        await w.cycle()
        w.save_state()
        (self.root / "state.json").write_text("{ torn", encoding="utf-8")
        w2 = self.watcher()
        self.assertEqual(list(w2.pools), [STD_POOL])
        self.assertEqual(list(w2.pending), ["PENDING"])
        line = await w2.cycle()
        self.assertEqual(line["queued"], 0)  # source read again from zero, all signatures known
        self.assertEqual(line["changed"], 1)  # digests lost: the pool is written again

    async def test_untracked_pool_is_not_resurrected_by_the_replay(self) -> None:
        w = self.watcher(untrack_days=1)
        write_source(self.source, "2026-11-12", [(START, migrate(STANDARD["signature"]))])
        await w.cycle()
        self.clock.jump(2 * 86_400)
        await w.cycle()
        self.assertEqual(w.pools, {})
        (self.root / "state.json").unlink(missing_ok=True)
        self.assertEqual(self.watcher().pools, {})

    async def test_state_is_saved_every_few_cycles_and_atomically(self) -> None:
        w = self.watcher(state_every_cycles=2)
        self.add_pools(w, 1)
        await w.cycle()
        self.assertFalse((self.root / "state.json").exists())
        await w.cycle()
        state = json.loads((self.root / "state.json").read_text(encoding="utf-8"))
        self.assertEqual(state["pools"]["P0000"]["ix"], 0)
        self.assertFalse((self.root / "state.json.tmp").exists())


class HeartbeatAndRun(Base):
    async def test_heartbeat_line(self) -> None:
        w = self.watcher()
        self.add_pools(w, 2)
        await w.cycle()
        self.clock.jump(60)
        line = w.write_heartbeat()
        stored = read_jsonl(next((self.root / "heartbeat").glob("*.jsonl")))[0]
        self.assertEqual(stored, line)
        self.assertEqual((line["watched"], line["cycles"], line["calls"]), (2, 1, 1))
        self.assertIsNotNone(line["last_cycle_end_ms"])

    async def test_run_for_a_while_writes_everything_and_stops_cleanly(self) -> None:
        write_source(self.source, "2026-11-12", [(START, migrate(STANDARD["signature"]))])
        self.rpc.accounts[STD_BASE_VAULT] = token_account(1)
        w = self.watcher(cycle_seconds=0.05, heartbeat_s=0.05)
        await w.run(max_seconds=0.4)
        self.assertGreaterEqual(len(self.gz("polls")), 1)
        self.assertEqual(len(self.of_type("resolved")), 1)
        beats = read_jsonl(next((self.root / "heartbeat").glob("*.jsonl")))
        self.assertGreaterEqual(len(beats), 2)
        self.assertTrue(beats[-1].get("stopping"))
        self.assertTrue((self.root / "state.json").exists())
        self.assertEqual(self.watcher().pools.keys(), {STD_POOL})

    async def test_request_stop_ends_run(self) -> None:
        w = self.watcher()
        runner = asyncio.create_task(w.run())
        await asyncio.sleep(0.05)
        w.request_stop()
        await asyncio.wait_for(runner, timeout=5)


class Cli(unittest.TestCase):
    def test_dry_run_prints_configuration_and_touches_nothing(self) -> None:
        import io
        from contextlib import redirect_stdout

        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = pw.main(["--dry-run", "--calls-per-cycle", "7"])
        self.assertEqual(code, 0)
        info = json.loads(buffer.getvalue())
        self.assertEqual(info["settings"]["calls_per_cycle"], 7)
        self.assertTrue(info["root"].endswith("pool_watch"))
        self.assertTrue(info["migrations_root"].endswith("pump_curves"))
        self.assertEqual(info["settings"]["rpc_url"], "https://api.mainnet-beta.solana.com")


if __name__ == "__main__":
    unittest.main()
