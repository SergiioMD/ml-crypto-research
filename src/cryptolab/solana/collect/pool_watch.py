"""Watcher of graduated PumpSwap pools: ``python -m cryptolab.solana.collect.pool_watch``.

Free sources only: the public Solana JSON-RPC and the ``migrate`` messages that
``cryptolab.solana.collect.pump_curves`` already stores (``<migrations_root>/ws/*.jsonl.gz``, read-only and
incrementally; no second websocket is ever opened and ``pump_curves`` needs no change).

1. Each ``migrate`` (mint + signature) is RESOLVED: ``getTransaction`` gives the migration
   transaction, classified with :func:`cryptolab.solana.study.classify.classify_transaction` (pool, vaults,
   quote mint, reserves after migration, virtual reserves at creation, creator, mayhem flag), and
   ``getAccountInfo`` of the pool completes it with :func:`complete_with_account`. The raw
   transaction is stored. A transaction that is not readable yet is retried with growing waits
   for ``resolve_give_up_s``; then ``resolve_failed`` is written with the reason.
2. Standard pools (SOL quote, not mayhem, pool account consistent) are WATCHED: every cycle a
   fixed budget of ``getMultipleAccounts`` calls reads, per pool, its two vault token accounts and
   the pool account (33 pools per call). Pools younger than ``young_hours`` come first, every
   cycle; the rest of the budget goes to the other pools, the ones looked at longest ago first.
   Others are resolved and stored but not polled (``watch_non_standard`` turns that on).

CAUSALITY CONTRACT: every datum carries the local time at which the response was RECEIVED
(``received_ms``, UTC epoch ms); the ``slot`` of the response is information, never the time. Nothing
is back-filled. Nothing here computes prices, returns or labels; it only records.

Outputs in ``<data_root>/signals/pool_watch``:

* ``txs/YYYY-MM-DD.jsonl.gz``: the raw migration transaction (``signature, mint, migrate_ms,
  request_ms, received_ms, tx``).
* ``accounts/YYYY-MM-DD.jsonl.gz``: one line per pool per look in which something CHANGED:
  ``pool, ix, request_ms, received_ms, slot, accounts`` (raw base64 of only the changed accounts
  among ``base``, ``quote`` and ``pool``; the first line has all three) and ``decoded`` (current
  ``base_amount``, ``quote_amount`` read from byte 64 of the vault accounts, and the pool account's
  ``virtual_quote_reserves``, ``protocol_fees``, ``creator_fees``). ``owners`` (token programs of
  the vaults) appears on the first line. A missing account is ``null``.
* ``polls/YYYY-MM-DD.jsonl.gz``: one line per cycle: ``start_ms, end_ms``, call counts and
  ``batches`` (``ms, slot, pools``: the ``ix`` of every pool read in that call) and
  ``failed_batches`` (``ix`` lists). "Looked at and unchanged" is reconstructable: a pool was
  looked at at ``batch.ms`` iff its ``ix`` is in a good batch. The line also counts young and old
  pools read, and the oldest age of the last look of the pools not read (``old_max_look_age_s``).
* ``events/YYYY-MM-DD.jsonl``: ``queued`` (a migrate was read), ``resolved`` (the whole record,
  ``watch`` and ``skip_reasons``; ``ix`` if watched), ``resolve_failed`` (``reason``),
  ``untracked`` (``reason``) and ``gap`` (``restart`` / ``poll``).
* ``heartbeat/YYYY-MM-DD.jsonl``: one line every ``heartbeat_s``.
* ``state.json``: watched pools, pending resolutions and the position in each source file, written
  atomically. The events are the ground truth; those written after the saved state are replayed.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import binascii
import hashlib
import json
import logging
import os
import signal
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cryptolab.solana.chain.pumpswap import WSOL, decode_pool
from cryptolab.solana.collect.dexscreener_signals import (
    _append_line,
    _day,
    _dumps,
    _read_json_lines,
)
from cryptolab.solana.collect.pump_curves import (
    BODY_LIMIT,
    RETRY_AFTER_CAP,
    _append_gz,
    _last_line,
    _retry_after,
)
from cryptolab.solana.study.classify import TX_OPTIONS, classify_transaction, complete_with_account

RPC_URL = "https://api.mainnet-beta.solana.com"
USER_AGENT = "research-client/1.0 (read-only; no trading)"
STATE_NAME = "state.json"
STATE_VERSION = 1
GAP_INTERVALS = 3
ACCOUNTS_PER_POOL = 3  # base vault, quote vault, pool account
SLOTS = ("base", "quote", "pool")

log = logging.getLogger("cryptolab.solana.collect.pool_watch")

# payload -> (HTTP status, lower-cased headers, body bytes). May raise on network problems.
Transport = Callable[[dict[str, Any]], tuple[int, Mapping[str, str], bytes]]
Sleep = Callable[[float], Any]


@dataclass(frozen=True)
class Settings:
    """Every threshold is a parameter; nothing is buried in the code."""

    rpc_url: str = RPC_URL
    cycle_seconds: float = 60.0
    calls_per_cycle: int = 40
    max_calls_per_second: float = 1.0
    resolve_calls_per_cycle: int = 10
    accounts_per_call: int = 100
    young_hours: float = 24.0
    untrack_days: float = 60.0
    watch_non_standard: bool = False
    resolve_give_up_s: float = 600.0
    resolve_retry_base_s: float = 5.0
    resolve_retry_cap_s: float = 120.0
    rpc_timeout: float = 30.0
    retries: int = 2
    retry_base: float = 2.0
    account_commitment: str = "confirmed"
    heartbeat_s: float = 60.0
    state_every_cycles: int = 10

    @property
    def pools_per_call(self) -> int:
        return max(1, self.accounts_per_call // ACCOUNTS_PER_POOL)


# --------------------------------------------------------------------------- decoding


def decode_token_amount(data: bytes) -> int | None:
    """Amount (u64 at byte 64) of an SPL Token or Token-2022 account; ``None`` if too short."""
    if len(data) < 72:
        return None
    return int(struct.unpack_from("<Q", data, 64)[0])


def _digest(text: str | None) -> str:
    return "" if text is None else hashlib.sha1(text.encode("ascii")).hexdigest()[:16]


def _b64_bytes(text: str | None) -> bytes | None:
    if text is None:
        return None
    try:
        return base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        return None


def decode_pool_state(raw: Mapping[str, str | None]) -> dict[str, Any]:
    """The convenience fields of one look, from the raw base64 of its three accounts."""
    out: dict[str, Any] = {}
    for slot, name in (("base", "base_amount"), ("quote", "quote_amount")):
        data = _b64_bytes(raw.get(slot))
        out[name] = None if data is None else decode_token_amount(data)
    data = _b64_bytes(raw.get("pool"))
    if data is None or len(data) < 8 + 3 + 6 * 32 + 8:
        out.update(virtual_quote_reserves=None, protocol_fees=None, creator_fees=None)
    else:
        pool = decode_pool(data)
        out.update(
            virtual_quote_reserves=pool["virtual_quote_reserves"],
            protocol_fees=pool["protocol_fees"],
            creator_fees=pool["creator_fees"],
        )
    return out


# --------------------------------------------------------------------------- state objects


@dataclass
class Pool:
    """One watched pool. ``last_keys`` are short digests of the last seen raw accounts."""

    ix: int
    pool: str
    mint: str
    signature: str
    base_vault: str
    quote_vault: str
    migrate_ms: int
    tracked_ms: int
    last_look_ms: int | None = None
    last_keys: list[str] = field(default_factory=lambda: ["?", "?", "?"])
    owners_written: bool = False

    def keys(self) -> list[str]:
        return [self.base_vault, self.quote_vault, self.pool]


@dataclass
class Pending:
    """A migrate waiting to be resolved."""

    signature: str
    mint: str
    migrate_ms: int
    queued_ms: int
    attempts: int = 0
    next_try_ms: int = 0
    last_reason: str | None = None


class Watcher:
    """Resolves migrations and polls the pools; every piece is also callable alone.

    ``transport``, ``wall_ms``, ``monotonic`` and ``sleep`` are injectable so tests need neither
    network nor real waiting.
    """

    def __init__(
        self,
        root: Path,
        source_root: Path,
        settings: Settings | None = None,
        *,
        transport: Transport | None = None,
        wall_ms: Callable[[], int] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        self.root, self.source_root = root, source_root
        self.settings = settings or Settings()
        self._transport = transport or self._http
        self._wall_ms = wall_ms or (lambda: time.time_ns() // 1_000_000)
        self._mono, self._sleep = monotonic, sleep
        self.pools: dict[str, Pool] = {}
        self.pending: dict[str, Pending] = {}
        self.known: set[str] = set()
        self.next_ix = 0
        self.source_offsets: dict[str, int] = {}
        self.stats: dict[str, int] = {
            "cycles": 0,
            "calls": 0,
            "failed_calls": 0,
            "http_429": 0,
            "account_lines": 0,
            "resolved": 0,
            "resolve_failed": 0,
            "queued": 0,
            "untracked": 0,
            "source_errors": 0,
            "rpc_bytes": 0,
            "rpc_wire_bytes": 0,
        }
        self._spacing_mult = 1.0
        self._ok_streak = 0
        self._last_call: float | None = None
        self._last_cycle_end_ms: int | None = None
        self._last_migrate_ms: int | None = None
        self._dirty = False
        self._cycles_since_save = 0
        self._in_cycle = False
        self._stop: asyncio.Event | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self.started_ms = self._wall_ms()
        self._load_state()
        self._note_restart()

    # ------------------------------------------------------------------ paths and events

    def _dated(self, folder: str, ms: int, suffix: str) -> Path:
        return self.root / folder / f"{_day(ms)}{suffix}"

    @property
    def _events_dir(self) -> Path:
        return self.root / "events"

    @property
    def _state_path(self) -> Path:
        return self.root / STATE_NAME

    def _event(self, event: dict[str, Any], ms: int) -> None:
        _append_line(self._dated("events", ms, ".jsonl"), _dumps(event))

    # ------------------------------------------------------------------ state

    def _apply_event(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "queued":
            sig = event["signature"]
            self.known.add(sig)
            if sig not in self.pending:
                self.pending[sig] = Pending(
                    sig, event["mint"], int(event["migrate_ms"]), int(event["received_ms"])
                )
        elif kind in ("resolved", "resolve_failed"):
            sig = event["signature"]
            self.known.add(sig)
            self.pending.pop(sig, None)
            if kind == "resolved" and event.get("watch") and event["pool"] not in self.pools:
                self.pools[event["pool"]] = Pool(
                    int(event["ix"]),
                    event["pool"],
                    event["base_mint"],
                    sig,
                    event["pool_base_token_account"],
                    event["pool_quote_token_account"],
                    int(event["migrate_ms"]),
                    int(event["resolved_ms"]),
                )
                self.next_ix = max(self.next_ix, int(event["ix"]) + 1)
        elif kind == "untracked":
            self.pools.pop(event["pool"], None)

    def _replay(self, path: Path, offset: int = 0) -> None:
        for event in _read_json_lines(path, offset):
            try:
                self._apply_event(event)
            except (KeyError, TypeError, ValueError):
                continue

    def _scan_known(self) -> None:
        """Every signature ever queued: stops a re-read of the source from queueing it again."""
        for path in sorted(self._events_dir.glob("*.jsonl")):
            for event in _read_json_lines(path):
                sig = event.get("signature")
                if isinstance(sig, str):
                    self.known.add(sig)

    def _load_state(self) -> None:
        self._state_saved_ms: int | None = None
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
            if raw["version"] != STATE_VERSION:
                raise ValueError("state version")
            pools = {
                name: Pool(
                    int(p["ix"]),
                    name,
                    p["mint"],
                    p["signature"],
                    p["base_vault"],
                    p["quote_vault"],
                    int(p["migrate_ms"]),
                    int(p["tracked_ms"]),
                    p.get("last_look_ms"),
                    list(p["last_keys"]),
                    bool(p.get("owners_written")),
                )
                for name, p in raw["pools"].items()
            }
            pending = {
                sig: Pending(
                    sig,
                    p["mint"],
                    int(p["migrate_ms"]),
                    int(p["queued_ms"]),
                    int(p.get("attempts", 0)),
                    int(p.get("next_try_ms", 0)),
                    p.get("last_reason"),
                )
                for sig, p in raw["pending"].items()
            }
            sizes = {str(n): int(s) for n, s in raw["events_files"].items()}
            offsets = {str(n): int(o) for n, o in raw["source_offsets"].items()}
            next_ix, saved = int(raw["next_ix"]), int(raw["saved_ms"])
        except FileNotFoundError:
            self._rebuild()
            return
        except (ValueError, KeyError, TypeError, AttributeError, OSError) as error:
            log.warning(
                "state unreadable: rebuilding from events", extra={"error": type(error).__name__}
            )
            self._rebuild()
            return
        self.pools, self.pending, self.next_ix = pools, pending, next_ix
        self.source_offsets, self._state_saved_ms = offsets, saved
        for path in sorted(self._events_dir.glob("*.jsonl")):
            size = path.stat().st_size
            if size > sizes.get(path.name, 0):
                self._replay(path, sizes.get(path.name, 0))
                self._dirty = True
        self._scan_known()

    def _rebuild(self) -> None:
        """No usable state: replay every event. Last-seen digests are lost, so the first look of
        every pool writes its three raw accounts again (a duplicate, never a loss); the source is
        read from the beginning and the known signatures stop it from queueing twice."""
        paths = sorted(self._events_dir.glob("*.jsonl"))
        for path in paths:
            self._replay(path)
        self._dirty = bool(paths)
        self._scan_known()

    def save_state(self) -> None:
        sizes = {p.name: p.stat().st_size for p in self._events_dir.glob("*.jsonl")}
        document = {
            "version": STATE_VERSION,
            "saved_ms": self._wall_ms(),
            "next_ix": self.next_ix,
            "events_files": sizes,
            "source_offsets": self.source_offsets,
            "pools": {
                name: {
                    "ix": p.ix,
                    "mint": p.mint,
                    "signature": p.signature,
                    "base_vault": p.base_vault,
                    "quote_vault": p.quote_vault,
                    "migrate_ms": p.migrate_ms,
                    "tracked_ms": p.tracked_ms,
                    "last_look_ms": p.last_look_ms,
                    "last_keys": p.last_keys,
                    "owners_written": p.owners_written,
                }
                for name, p in self.pools.items()
            },
            "pending": {
                sig: {
                    "mint": p.mint,
                    "migrate_ms": p.migrate_ms,
                    "queued_ms": p.queued_ms,
                    "attempts": p.attempts,
                    "next_try_ms": p.next_try_ms,
                    "last_reason": p.last_reason,
                }
                for sig, p in self.pending.items()
            },
        }
        tmp = self._state_path.with_name(self._state_path.name + ".tmp")
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            with tmp.open("w", encoding="utf-8", newline="\n") as handle:
                handle.write(_dumps(document))
                handle.flush()
                os.fsync(handle.fileno())
            tmp.replace(self._state_path)
        except OSError as error:
            log.warning("state not saved", extra={"error": type(error).__name__})
            return
        self._dirty = False
        self._cycles_since_save = 0

    def _note_restart(self) -> None:
        last = None
        files = sorted((self.root / "heartbeat").glob("*.jsonl")) if self.root.exists() else []
        for path in reversed(files):
            line = _last_line(path)
            if line is not None and isinstance(line.get("ms"), int):
                last = line["ms"]
                break
        if last is None:
            last = self._state_saved_ms
        if last is not None:
            self._event(
                {
                    "type": "gap",
                    "kind": "restart",
                    "start_ms": last,
                    "end_ms": self.started_ms,
                    "received_ms": self.started_ms,
                },
                self.started_ms,
            )

    # ------------------------------------------------------------------ migration source

    def read_source(self) -> tuple[list[tuple[int, dict[str, Any]]], dict[str, int]]:
        """New ``migrate`` messages in the files of ``pump_curves`` and the offsets after them.

        Each message is its own gzip member, so the position is always a member boundary; a
        member still being written is left for the next call. Nothing is modified.
        """
        found: list[tuple[int, dict[str, Any]]] = []
        offsets = dict(self.source_offsets)
        for path in sorted((self.source_root / "ws").glob("*.jsonl.gz")):
            offset = offsets.get(path.name, 0)
            try:
                size = path.stat().st_size
                if size <= offset:
                    continue
                with path.open("rb") as handle:
                    handle.seek(offset)
                    buffer = handle.read(size - offset)
            except OSError:
                self.stats["source_errors"] += 1
                continue
            consumed = 0
            while buffer:
                decoder = zlib.decompressobj(wbits=31)
                try:
                    raw = decoder.decompress(buffer)
                except zlib.error:
                    self.stats["source_errors"] += 1
                    log.warning("source file unreadable", extra={"file": path.name})
                    break
                if not decoder.eof:
                    break  # a member that is still being written
                consumed += len(buffer) - len(decoder.unused_data)
                buffer = decoder.unused_data
                for line in raw.splitlines():
                    try:
                        item = json.loads(line)
                    except ValueError:
                        continue
                    msg = item.get("msg") if isinstance(item, dict) else None
                    if (
                        isinstance(msg, dict)
                        and msg.get("txType") == "migrate"
                        and isinstance(msg.get("signature"), str)
                        and isinstance(msg.get("mint"), str)
                        and isinstance(item.get("received_ms"), int)
                    ):
                        found.append((item["received_ms"], msg))
            offsets[path.name] = offset + consumed
        return found, offsets

    def _queue_new(self) -> int:
        found, offsets = self.read_source()
        now = self._wall_ms()
        added = 0
        for migrate_ms, msg in found:
            sig = msg["signature"]
            self._last_migrate_ms = max(self._last_migrate_ms or 0, migrate_ms)
            if sig in self.known:
                continue
            self.known.add(sig)
            self.pending[sig] = Pending(sig, msg["mint"], migrate_ms, now, next_try_ms=now)
            self._event(
                {
                    "type": "queued",
                    "signature": sig,
                    "mint": msg["mint"],
                    "migrate_ms": migrate_ms,
                    "received_ms": now,
                },
                now,
            )
            added += 1
        self.stats["queued"] += added
        if offsets != self.source_offsets:
            self.source_offsets = offsets
            self._dirty = True
        return added

    # ------------------------------------------------------------------ rpc

    def _http(self, payload: dict[str, Any]) -> tuple[int, Mapping[str, str], bytes]:
        request = urllib.request.Request(
            self.settings.rpc_url,
            data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json",
                "User-Agent": USER_AGENT,
                "Accept-Encoding": "gzip",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.settings.rpc_timeout) as response:
                status, headers, data = response.status, response.headers, response.read()
        except urllib.error.HTTPError as error:
            status, headers = error.code, error.headers
            try:
                data = error.read(BODY_LIMIT * 8)
            except OSError:
                data = b""
        self.stats["rpc_wire_bytes"] += len(data)
        lowered = {key.lower(): value for key, value in headers.items()}
        if lowered.get("content-encoding") == "gzip":
            try:
                data = zlib.decompress(data, 31)
            except zlib.error:
                pass
        return status, lowered, data

    async def _pace(self) -> None:
        spacing = self._spacing_mult / max(self.settings.max_calls_per_second, 1e-6)
        if self._last_call is not None:
            wait = spacing - (self._mono() - self._last_call)
            if wait > 0:
                await self._sleep(wait)
        self._last_call = self._mono()

    async def _rpc(self, method: str, params: list[Any]) -> tuple[int, int, Any] | None:
        """One JSON-RPC call with retries: ``(request_ms, received_ms, result)`` or ``None``.

        A ``result`` of ``None`` is a valid answer ("not found"). 429 honours ``Retry-After`` and
        slows every later call down; the pace recovers after 20 good calls in a row.
        """
        s = self.settings
        payload = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        for attempt in range(s.retries + 1):
            await self._pace()
            self.stats["calls"] += 1
            request_ms = self._wall_ms()
            delay = s.retry_base * (2**attempt)
            try:
                status, headers, body = await asyncio.to_thread(self._transport, payload)
            except Exception as error:
                log.warning(
                    "rpc call failed", extra={"method": method, "error": type(error).__name__}
                )
            else:
                received_ms = self._wall_ms()
                self.stats["rpc_bytes"] += len(body)
                parsed = None
                if status == 200:
                    try:
                        parsed = json.loads(body)
                    except ValueError:
                        parsed = None
                if isinstance(parsed, dict) and "error" not in parsed and "result" in parsed:
                    self._ok_streak += 1
                    if self._ok_streak >= 20 and self._spacing_mult > 1.0:
                        self._spacing_mult = max(1.0, self._spacing_mult / 2)
                        self._ok_streak = 0
                    return request_ms, received_ms, parsed["result"]
                if status == 429:
                    self.stats["http_429"] += 1
                    self._spacing_mult = min(self._spacing_mult * 2, 16.0)
                    after = _retry_after(headers)
                    if after is not None:
                        delay = min(after, RETRY_AFTER_CAP)
                    log.warning(
                        "rpc rate limited: slowing down",
                        extra={"retry_after": after, "mult": self._spacing_mult},
                    )
                else:
                    log.warning("rpc bad response", extra={"method": method, "http": status})
            self._ok_streak = 0
            self.stats["failed_calls"] += 1
            if attempt < s.retries and not self._stopping():
                await self._sleep(delay)
        return None

    # ------------------------------------------------------------------ resolution

    def _fail(self, item: Pending, reason: str, now: int, detail: str | None = None) -> None:
        self.pending.pop(item.signature, None)
        self.stats["resolve_failed"] += 1
        event = {
            "type": "resolve_failed",
            "signature": item.signature,
            "mint": item.mint,
            "migrate_ms": item.migrate_ms,
            "reason": reason,
            "attempts": item.attempts,
            "received_ms": now,
        }
        if detail:
            event["detail"] = detail
        self._event(event, now)
        self._dirty = True

    def _retry_later(self, item: Pending, reason: str, now: int) -> None:
        item.attempts += 1
        item.last_reason = reason
        waited = (now - item.queued_ms) / 1000.0
        if waited >= self.settings.resolve_give_up_s:
            self._fail(item, "gave_up:" + reason, now)
            return
        delay = min(
            self.settings.resolve_retry_base_s * (2 ** (item.attempts - 1)),
            self.settings.resolve_retry_cap_s,
        )
        item.next_try_ms = now + int(delay * 1000)
        self._dirty = True

    async def resolve(self, item: Pending) -> None:
        """Resolve one migrate: 1 ``getTransaction`` and, for a migration, 1 ``getAccountInfo``."""
        got = await self._rpc("getTransaction", [item.signature, TX_OPTIONS])
        if got is None:
            return self._retry_later(item, "rpc_error", self._wall_ms())
        request_ms, received_ms, tx = got
        if tx is None:
            return self._retry_later(item, "tx_not_found", received_ms)
        try:
            record = classify_transaction(tx)
        except (KeyError, IndexError, TypeError, ValueError) as error:
            _append_gz(
                self._dated("txs", received_ms, ".jsonl.gz"),
                _dumps(
                    {
                        "signature": item.signature,
                        "mint": item.mint,
                        "migrate_ms": item.migrate_ms,
                        "request_ms": request_ms,
                        "received_ms": received_ms,
                        "tx": tx,
                    }
                ),
            )
            return self._fail(item, "unclassifiable", received_ms, type(error).__name__)
        _append_gz(
            self._dated("txs", received_ms, ".jsonl.gz"),
            _dumps(
                {
                    "signature": item.signature,
                    "mint": item.mint,
                    "migrate_ms": item.migrate_ms,
                    "request_ms": request_ms,
                    "received_ms": received_ms,
                    "tx": tx,
                }
            ),
        )
        if record["kind"] != "migration":
            return self._fail(item, "not_a_migration:" + str(record["kind"]), received_ms)
        got = await self._rpc(
            "getAccountInfo",
            [
                record["pool"],
                {"encoding": "base64", "commitment": self.settings.account_commitment},
            ],
        )
        if got is None:
            return self._retry_later(item, "rpc_error", self._wall_ms())
        request_ms, received_ms, account = got
        try:
            record = complete_with_account(record, account)
        except (LookupError, KeyError, TypeError, ValueError, binascii.Error) as error:
            return self._retry_later(item, f"pool_account:{type(error).__name__}", received_ms)
        skip = []
        if record["quote_mint"] != WSOL:
            skip.append("quote_not_sol")
        if record["is_mayhem_mode"]:
            skip.append("mayhem")
        if not record["account_consistent"]:
            skip.append("account_inconsistent")
        watch = not skip or self.settings.watch_non_standard
        event: dict[str, Any] = {
            "type": "resolved",
            "signature": item.signature,
            "mint": item.mint,
            "migrate_ms": item.migrate_ms,
            "resolved_ms": received_ms,
            "received_ms": received_ms,
            "attempts": item.attempts + 1,
            "watch": watch,
            "skip_reasons": skip,
            "backlog": received_ms - item.migrate_ms > 300_000,
            **record,
        }
        if watch:
            event["ix"] = self.next_ix
            self.pools[record["pool"]] = Pool(
                self.next_ix,
                record["pool"],
                record["base_mint"],
                item.signature,
                record["pool_base_token_account"],
                record["pool_quote_token_account"],
                item.migrate_ms,
                received_ms,
            )
            self.next_ix += 1
        self.pending.pop(item.signature, None)
        self.stats["resolved"] += 1
        self._event(event, received_ms)
        self._dirty = True

    async def _resolve_due(self, budget: int) -> int:
        """Resolve the pending migrates that are due, within ``budget`` calls; return the calls."""
        used0 = self.stats["calls"]
        now = self._wall_ms()
        due = sorted(
            (p for p in self.pending.values() if p.next_try_ms <= now), key=lambda p: p.migrate_ms
        )
        for item in due:
            if self.stats["calls"] - used0 >= budget or self._stopping():
                break
            await self.resolve(item)
        return self.stats["calls"] - used0

    # ------------------------------------------------------------------ polling

    def _record(
        self,
        pool: Pool,
        values: list[Any],
        request_ms: int,
        received_ms: int,
        slot: int,
        out: list[str],
    ) -> bool:
        """Compare the three accounts with the last look; queue a line in ``out`` if any changed."""
        raw: dict[str, str | None] = {}
        for name, value in zip(SLOTS, values):
            data = value.get("data") if isinstance(value, dict) else None
            raw[name] = (
                data[0] if isinstance(data, list) and data and isinstance(data[0], str) else None
            )
        keys = [_digest(raw[name]) if raw[name] is not None else "" for name in SLOTS]
        changed = [name for name, key, last in zip(SLOTS, keys, pool.last_keys) if key != last]
        pool.last_look_ms = received_ms
        if not changed:
            return False
        line: dict[str, Any] = {
            "pool": pool.pool,
            "ix": pool.ix,
            "request_ms": request_ms,
            "received_ms": received_ms,
            "slot": slot,
            "accounts": {name: raw[name] for name in changed},
            "decoded": decode_pool_state(raw),
        }
        if not pool.owners_written:
            line["owners"] = [v.get("owner") if isinstance(v, dict) else None for v in values[:2]]
            pool.owners_written = True
        out.append(_dumps(line))
        pool.last_keys = keys
        self.stats["account_lines"] += 1
        self._dirty = True
        return True

    def _order(self, now_ms: int) -> tuple[list[Pool], list[Pool]]:
        """Young pools and the rest, each with the longest unlooked first (never looked: first)."""
        young_ms = self.settings.young_hours * 3_600_000

        def key(pool: Pool) -> tuple[int, int]:
            return (0, pool.tracked_ms) if pool.last_look_ms is None else (1, pool.last_look_ms)

        young = [p for p in self.pools.values() if now_ms - p.tracked_ms < young_ms]
        old = [p for p in self.pools.values() if now_ms - p.tracked_ms >= young_ms]
        return sorted(young, key=key), sorted(old, key=key)

    def _policies(self, now_ms: int) -> list[str]:
        limit = self.settings.untrack_days * 86_400_000
        gone = []
        for pool in list(self.pools.values()):
            if now_ms - pool.tracked_ms >= limit:
                self._event(
                    {
                        "type": "untracked",
                        "pool": pool.pool,
                        "ix": pool.ix,
                        "mint": pool.mint,
                        "reason": "age_limit",
                        "tracked_ms": pool.tracked_ms,
                        "last_look_ms": pool.last_look_ms,
                        "received_ms": now_ms,
                    },
                    now_ms,
                )
                self.pools.pop(pool.pool, None)
                self.stats["untracked"] += 1
                self._dirty = True
                gone.append(pool.pool)
        return gone

    async def cycle(self) -> dict[str, Any]:
        self._in_cycle = True
        try:
            return await self._cycle()
        finally:
            self._in_cycle = False

    async def _cycle(self) -> dict[str, Any]:
        s = self.settings
        start_ms = self._wall_ms()
        calls0, failed0, r429_0 = (
            self.stats["calls"],
            self.stats["failed_calls"],
            self.stats["http_429"],
        )
        queued = self._queue_new()
        resolved0, rfailed0 = self.stats["resolved"], self.stats["resolve_failed"]
        resolve_calls = await self._resolve_due(min(s.resolve_calls_per_cycle, s.calls_per_cycle))
        young, old = self._order(self._wall_ms())
        plan = [(p, True) for p in young] + [(p, False) for p in old]
        batches: list[dict[str, Any]] = []
        failed: list[list[int]] = []
        read_young = read_old = changed = 0
        for index in range(0, len(plan), s.pools_per_call):
            chunk = plan[index : index + s.pools_per_call]
            if self.stats["calls"] - calls0 >= s.calls_per_cycle or self._stopping():
                break
            keys = [key for pool, _ in chunk for key in pool.keys()]
            got = await self._rpc(
                "getMultipleAccounts",
                [keys, {"encoding": "base64", "commitment": s.account_commitment}],
            )
            result = got[2] if got is not None else None
            values = result.get("value") if isinstance(result, dict) else None
            if got is None or not isinstance(values, list) or len(values) != len(keys):
                failed.append([pool.ix for pool, _ in chunk])
                continue
            request_ms, received_ms, _ = got
            slot = int((result.get("context") or {}).get("slot", 0))
            lines: list[str] = []
            for position, (pool, is_young) in enumerate(chunk):
                triple = values[position * ACCOUNTS_PER_POOL : (position + 1) * ACCOUNTS_PER_POOL]
                changed += self._record(pool, triple, request_ms, received_ms, slot, lines)
                if is_young:
                    read_young += 1
                else:
                    read_old += 1
            if lines:  # one write per call: all its lines share one reception time
                _append_gz(self._dated("accounts", received_ms, ".jsonl.gz"), "\n".join(lines))
            batches.append({"ms": received_ms, "slot": slot, "pools": [p.ix for p, _ in chunk]})
        end_ms = self._wall_ms()
        calls = self.stats["calls"] - calls0
        old_ages = [
            end_ms - (p.last_look_ms if p.last_look_ms is not None else p.tracked_ms) for p in old
        ]
        line: dict[str, Any] = {
            "start_ms": start_ms,
            "end_ms": end_ms,
            "calls": calls,
            "failed_calls": self.stats["failed_calls"] - failed0,
            "http_429": self.stats["http_429"] - r429_0,
            "resolve_calls": resolve_calls,
            "queued": queued,
            "resolved": self.stats["resolved"] - resolved0,
            "resolve_failed": self.stats["resolve_failed"] - rfailed0,
            "pending": len(self.pending),
            "watched": len(self.pools),
            "young_total": len(young),
            "young_read": read_young,
            "old_total": len(old),
            "old_read": read_old,
            "changed": changed,
            "old_max_look_age_s": round(max(old_ages) / 1000.0, 1) if old_ages else None,
            "batches": batches,
            "failed_batches": failed,
        }
        prev = self._last_cycle_end_ms
        if prev is not None and start_ms - prev > GAP_INTERVALS * s.cycle_seconds * 1000:
            line["after_gap_ms"] = start_ms - prev
        if plan and not batches and failed and not self._stopping():
            line["failed_entirely"] = True
            self._event(
                {
                    "type": "gap",
                    "kind": "poll",
                    "start_ms": prev or start_ms,
                    "end_ms": end_ms,
                    "received_ms": end_ms,
                },
                end_ms,
            )
        line["untracked"] = self._policies(end_ms)
        _append_gz(self._dated("polls", start_ms, ".jsonl.gz"), _dumps(line))
        self.stats["cycles"] += 1
        self._last_cycle_end_ms = end_ms
        self._cycles_since_save += 1
        if self._dirty and self._cycles_since_save >= s.state_every_cycles:
            self.save_state()
        log.info(
            "cycle",
            extra={
                "calls": calls,
                "watched": len(self.pools),
                "pending": len(self.pending),
                "changed": changed,
                "failed_batches": len(failed),
            },
        )
        return line

    async def cycle_loop(self) -> None:
        next_start = self._mono()
        while not self._stopping():
            wait = next_start - self._mono()
            if wait > 0:
                await self._sleep(wait)
            if self._stopping():
                return
            started = self._mono()
            try:
                await self.cycle()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("cycle failed")
            next_start = max(started + self.settings.cycle_seconds, self._mono())

    # ------------------------------------------------------------------ heartbeat

    def write_heartbeat(self, *, stopping: bool = False) -> dict[str, Any]:
        now = self._wall_ms()
        line: dict[str, Any] = {
            "ms": now,
            "started_ms": self.started_ms,
            "watched": len(self.pools),
            "pending": len(self.pending),
            "last_cycle_end_ms": self._last_cycle_end_ms,
            "last_migrate_ms": self._last_migrate_ms,
            "spacing_mult": self._spacing_mult,
            **self.stats,
        }
        if stopping:
            line["stopping"] = True
        _append_line(self._dated("heartbeat", now, ".jsonl"), _dumps(line))
        return line

    async def heartbeat_loop(self) -> None:
        while not self._stopping():
            try:
                self.write_heartbeat()
            except Exception:
                log.exception("heartbeat failed")
            await self._sleep(self.settings.heartbeat_s)

    # ------------------------------------------------------------------ lifecycle

    def _stopping(self) -> bool:
        return self._stop is not None and self._stop.is_set()

    def request_stop(self) -> None:
        """Ask ``run`` to finish; safe to call from a signal handler thread."""
        if self._loop is not None and self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)

    async def run(self, max_seconds: float | None = None, *, grace: float = 10.0) -> None:
        """Run until stopped (or ``max_seconds``); a cycle in progress finishes its current call."""
        self._stop = asyncio.Event()
        self._loop = asyncio.get_running_loop()
        beat = asyncio.create_task(self.heartbeat_loop())
        work = asyncio.create_task(self.cycle_loop())
        try:
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=max_seconds)
            except TimeoutError:
                pass
        finally:
            self._stop.set()
            beat.cancel()
            if self._in_cycle:
                try:
                    await asyncio.wait_for(work, timeout=grace)
                except (TimeoutError, asyncio.CancelledError):
                    pass
                except Exception:
                    log.exception("cycle task ended with an error")
            work.cancel()
            await asyncio.gather(beat, work, return_exceptions=True)
            self.write_heartbeat(stopping=True)
            self.save_state()


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    from cryptolab.config import load_config
    from cryptolab.logging_setup import configure_logging

    d = Settings()
    parser = argparse.ArgumentParser(
        prog="python -m cryptolab.solana.collect.pool_watch", description=__doc__.splitlines()[0]
    )
    parser.add_argument("--cycle-seconds", type=float, default=d.cycle_seconds)
    parser.add_argument("--calls-per-cycle", type=int, default=d.calls_per_cycle)
    parser.add_argument("--max-calls-per-second", type=float, default=d.max_calls_per_second)
    parser.add_argument("--resolve-calls-per-cycle", type=int, default=d.resolve_calls_per_cycle)
    parser.add_argument("--young-hours", type=float, default=d.young_hours)
    parser.add_argument("--untrack-days", type=float, default=d.untrack_days)
    parser.add_argument("--resolve-give-up-minutes", type=float, default=d.resolve_give_up_s / 60)
    parser.add_argument(
        "--watch-non-standard", action="store_true", help="also poll quote-not-SOL and mayhem pools"
    )
    parser.add_argument(
        "--rpc-url",
        default=d.rpc_url,
        help="public Solana RPC (default: api.mainnet-beta.solana.com)",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="output folder (default: <data_root>/signals/pool_watch)",
    )
    parser.add_argument(
        "--migrations-root",
        type=Path,
        default=None,
        help="pump_curves folder to read migrations from "
        "(default: <data_root>/signals/pump_curves)",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="stop cleanly after N seconds (default: run forever)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print the configuration; no request, no files"
    )
    args = parser.parse_args(argv)
    settings = Settings(
        rpc_url=args.rpc_url,
        cycle_seconds=args.cycle_seconds,
        calls_per_cycle=args.calls_per_cycle,
        max_calls_per_second=args.max_calls_per_second,
        resolve_calls_per_cycle=args.resolve_calls_per_cycle,
        young_hours=args.young_hours,
        untrack_days=args.untrack_days,
        watch_non_standard=args.watch_non_standard,
        resolve_give_up_s=args.resolve_give_up_minutes * 60,
    )

    config = load_config()
    data_root = config.paths.data_root
    root = args.root or data_root / "signals" / "pool_watch"
    source = args.migrations_root or data_root / "signals" / "pump_curves"
    if args.dry_run:
        print(
            json.dumps(
                {
                    "root": str(root),
                    "migrations_root": str(source),
                    "max_seconds": args.max_seconds,
                    "settings": settings.__dict__,
                },
                indent=1,
                default=str,
            )
        )
        return 0
    stamp = datetime.now(UTC).strftime("%Y%m%d")
    configure_logging(
        config.logging.level,
        log_file=data_root / config.logging.directory / f"pool_watch_{stamp}.jsonl",
    )
    watcher = Watcher(root, source, settings)

    def _stop(signum: int, _frame: Any) -> None:
        log.info("signal received: stopping", extra={"signal": signum})
        watcher.request_stop()

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    try:
        asyncio.run(watcher.run(max_seconds=args.max_seconds))
    except KeyboardInterrupt:
        log.info("interrupted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
