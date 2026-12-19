"""Recorder of pump.fun bonding-curve states: ``python -m cryptolab.solana.collect.pump_curves``.

Two free sources, no key, no payment:

1. PumpPortal's public websocket (ONE connection): ``subscribeNewToken`` and
   ``subscribeMigration``. Each ``create`` carries the mint and its ``bondingCurveKey``; each
   message is stored raw. (The per-token trade stream needs a funded key and is not used.)
2. The public Solana JSON-RPC (``getMultipleAccounts``, up to 100 accounts per call): the account
   of every tracked curve is polled every ``poll_seconds``.

The one rule is the CAUSALITY CONTRACT: every datum is stored with the local time at which it was
RECEIVED (``received_ms``, UTC epoch ms). That is the only time usable later. The ``slot`` of the
RPC response is stored next to it as information, never as a replacement. Nothing is back-filled.
Nothing here computes returns or labels; it only records.

Outputs in ``<data_root>/signals/pump_curves``:

* ``ws/YYYY-MM-DD.jsonl.gz``: one line per websocket message: ``received_ms`` and ``msg`` (the
  parsed message; ``text`` instead if it was not JSON). Acks and creates of other pools included.
* ``curves/YYYY-MM-DD.jsonl.gz``: one line per curve whose account CONTENT changed since the
  previous poll (``request_ms, received_ms, slot, mint, curve, exists, data_b64, decoded``). The
  raw bytes are the truth; ``decoded`` is a convenience (see :func:`decode_curve`). A curve that
  did not change is not repeated. ``exists=false`` (account missing) is also a change.
* ``polls/YYYY-MM-DD.jsonl``: one line per poll: ``start_ms, end_ms, tracked, queried, changed,
  calls, failed_calls, http_429, batches`` (``ms, slot, n`` per good call) and ``failed_batches``
  (the mints of every batch that could not be read). RECONSTRUCTING "it was looked at and had not
  changed": a curve was looked at in a poll iff ``tracked_ms < start_ms``, it was not untracked
  before ``end_ms`` (untracking happens only at the end of a poll) and it is in no failed batch.
* ``events/YYYY-MM-DD.jsonl``: ``tracked`` (a curve enters), ``untracked`` (leaves, with
  ``reason``: ``migrated``, ``stale``, ``expired`` or ``capacity``), ``migrate_seen`` and ``gap``
  (``kind`` ``ws``: tokens created in [start, end] are missing; ``poll``: a poll with no good call;
  ``restart``: the process was down). After an untracking nothing is known about the token: the
  event is how analysis tells "no change" from "stopped looking".
* ``heartbeat/YYYY-MM-DD.jsonl``: one line every ``heartbeat_s``: counters since process start,
  tracked curves, last websocket and last poll times. Gaps in it show downtime.
* ``state.json``: tracked curves and their last seen content, written atomically; the events are
  the ground truth and the ones written after the saved state are replayed on start.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import binascii
import gzip
import json
import logging
import math
import os
import signal
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cryptolab.solana.chain.codec import Reader
from cryptolab.solana.collect.dexscreener_signals import (
    _append_line,
    _day,
    _dumps,
    _read_json_lines,
)

WS_URL = "wss://pumpportal.fun/api/data"
RPC_URL = "https://api.mainnet-beta.solana.com"
USER_AGENT = "research-client/1.0 (read-only; no trading)"

#: Anchor discriminator of the pump.fun ``BondingCurve`` account (from the program IDL).
CURVE_DISCRIMINATOR = bytes.fromhex("17b7f83760d8ac60")
#: Bytes up to and including ``complete``; shorter accounts are not decoded.
CURVE_MIN_LEN = 49
#: The ``real_token_reserves`` of a fresh curve (793.1 M tokens, 6 decimals).
INITIAL_REAL_TOKENS = 793_100_000_000_000
LAMPORTS = 1_000_000_000
STATE_NAME = "state.json"
STATE_VERSION = 1
GAP_INTERVALS = 3
RETRY_AFTER_CAP = 120.0
BODY_LIMIT = 500

log = logging.getLogger("cryptolab.solana.collect.pump_curves")

# keys -> (HTTP status, lower-cased headers, body bytes). May raise on network problems.
RpcCall = Callable[[list[str]], tuple[int, Mapping[str, str], bytes]]
Connect = Callable[[str], AbstractAsyncContextManager[Any]]
Sleep = Callable[[float], Any]


@dataclass(frozen=True)
class Settings:
    """Every threshold is a parameter; nothing is buried in the code."""

    ws_url: str = WS_URL
    rpc_url: str = RPC_URL
    poll_seconds: float = 60.0
    batch_size: int = 100
    max_calls_per_second: float = 1.0
    rpc_timeout: float = 30.0
    retries: int = 2
    retry_base: float = 2.0
    commitment: str = "confirmed"
    migrated_grace_s: float = 600.0
    stale_age_s: float = 45 * 60.0
    stale_progress: float = 0.25
    expired_s: float = 48 * 3600.0
    max_tracked: int = 3000
    full_curve_sol: float = 85.0
    heartbeat_s: float = 60.0
    state_every_polls: int = 5
    ws_silence_s: float = 180.0
    ws_backoff_initial: float = 1.0
    ws_backoff_max: float = 60.0
    ws_healthy_s: float = 60.0


# --------------------------------------------------------------------------- account decoding


def decode_curve(data: bytes) -> dict[str, Any] | None:
    """Decode a ``BondingCurve`` account (little-endian); ``None`` if it is not one.

    Layout (verified against the live program, 166 bytes): 8 discriminator, then u64
    ``virtual_token_reserves`` (6 decimals), ``virtual_quote_reserves``, ``real_token_reserves``,
    ``real_quote_reserves``, ``token_total_supply``; ``complete`` (1); ``creator`` (32);
    ``is_mayhem_mode`` (1); ``is_cashback_coin`` (1); ``quote_mint`` (32, all zeros = native
    SOL, in lamports); ``creator_fee_bps`` (u64); and later fields, of which only
    ``initial_virtual_quote_reserves`` (offset 142) is read here. For a curve quoted in another
    token the ``*_quote_*`` values are in that token's units, not lamports.
    """
    if len(data) < CURVE_MIN_LEN or data[:8] != CURVE_DISCRIMINATOR:
        return None
    reader = Reader(data, 8)
    decoded: dict[str, Any] = {
        "virtual_token_reserves": reader.uint(8),
        "virtual_quote_reserves": reader.uint(8),
        "real_token_reserves": reader.uint(8),
        "real_quote_reserves": reader.uint(8),
        "token_total_supply": reader.uint(8),
        "complete": reader.bool(),
    }
    if len(data) >= 115:
        reader.key()  # creator
        decoded["is_mayhem_mode"] = reader.bool()
        decoded["is_cashback_coin"] = reader.bool()
        decoded["quote_mint"] = reader.key()
        decoded["quote_is_sol"] = data[83:115] == bytes(32)
        decoded["creator_fee_bps"] = reader.uint(8)
    if len(data) >= 150:
        decoded["initial_virtual_quote_reserves"] = int.from_bytes(data[142:150], "little")
    return decoded


def curve_progress(decoded: Mapping[str, Any], full_curve_sol: float = 85.0) -> float:
    """Fraction of the way to graduation, 1.0 once ``complete``.

    SOL-quoted curves: real SOL / ``full_curve_sol``. A curve quoted in another token has no SOL
    to count, so the share of its curve tokens already sold is used instead (the two agree at 0
    and at 1, not in between).
    """
    if decoded.get("complete"):
        return 1.0
    if decoded.get("quote_is_sol", True):
        return decoded["real_quote_reserves"] / (full_curve_sol * LAMPORTS)
    return 1.0 - decoded["real_token_reserves"] / INITIAL_REAL_TOKENS


# --------------------------------------------------------------------------- small helpers


def _append_gz(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "ab") as handle:
        handle.write(line.encode("utf-8") + b"\n")


def _last_line(path: Path) -> dict[str, Any] | None:
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            handle.seek(max(0, size - 64 * 1024))
            lines = handle.read().splitlines()
    except OSError:
        return None
    for raw in reversed(lines):
        try:
            value = json.loads(raw)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return None


@dataclass
class Tracked:
    """One tracked curve. ``last_key`` is the last seen content (base64, ``""`` if missing)."""

    mint: str
    curve: str
    tracked_ms: int
    last_key: str | None = None
    last_progress: float | None = None
    last_slot: int | None = None
    last_change_ms: int | None = None
    migrate_ms: int | None = None
    complete_ms: int | None = None


class Collector:
    """Runs the websocket, the poller and the heartbeat; every piece is also callable alone.

    ``rpc``, ``connect``, ``wall_ms``, ``monotonic`` and ``sleep`` are injectable so tests need
    neither network nor real waiting.
    """

    def __init__(
        self,
        root: Path,
        settings: Settings | None = None,
        *,
        rpc: RpcCall | None = None,
        connect: Connect | None = None,
        wall_ms: Callable[[], int] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        self.root = root
        self.settings = settings or Settings()
        self._rpc = rpc or self._http_rpc
        self._connect = connect or _default_connect
        self._wall_ms = wall_ms or (lambda: time.time_ns() // 1_000_000)
        self._mono, self._sleep = monotonic, sleep
        self.tracked: dict[str, Tracked] = {}
        self.stats: dict[str, int] = {
            "polls": 0,
            "calls": 0,
            "failed_calls": 0,
            "http_429": 0,
            "curve_lines": 0,
            "untracked": 0,
            "rpc_bytes": 0,
            "rpc_wire_bytes": 0,
        }
        self.ws_counts: dict[str, int] = {}
        self.ws_connected = False
        self._last_ws_ms: int | None = None
        self._ws_gap_start: int | None = None
        self._last_poll_end_ms: int | None = None
        self._spacing_mult = 1.0
        self._ok_streak = 0
        self._last_call: float | None = None
        self._dirty = False
        self._polls_since_save = 0
        self._in_poll = False
        self._stop: asyncio.Event | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self.started_ms = self._wall_ms()
        self._load_state()
        self._note_restart()

    # ------------------------------------------------------------------ paths

    def _dated(self, folder: str, ms: int, suffix: str) -> Path:
        return self.root / folder / f"{_day(ms)}{suffix}"

    @property
    def _events_dir(self) -> Path:
        return self.root / "events"

    @property
    def _state_path(self) -> Path:
        return self.root / STATE_NAME

    # ------------------------------------------------------------------ events

    def _event(self, event: dict[str, Any], ms: int) -> None:
        _append_line(self._dated("events", ms, ".jsonl"), _dumps(event))

    def _track(self, mint: str, curve: str, ms: int, *, write: bool = True) -> None:
        self.tracked[mint] = Tracked(mint, curve, ms)
        self._dirty = True
        if write:
            self._event({"type": "tracked", "mint": mint, "curve": curve, "received_ms": ms}, ms)

    def _untrack(self, tracked: Tracked, reason: str, ms: int) -> None:
        self._event(
            {
                "type": "untracked",
                "mint": tracked.mint,
                "curve": tracked.curve,
                "reason": reason,
                "received_ms": ms,
                "tracked_ms": tracked.tracked_ms,
                "last_progress": tracked.last_progress,
                "last_slot": tracked.last_slot,
                "last_change_ms": tracked.last_change_ms,
                "migrate_ms": tracked.migrate_ms,
                "complete_ms": tracked.complete_ms,
            },
            ms,
        )
        self.tracked.pop(tracked.mint, None)
        self.stats["untracked"] += 1
        self._dirty = True

    # ------------------------------------------------------------------ state

    def _apply_event(self, event: dict[str, Any]) -> None:
        kind, mint = event.get("type"), event.get("mint")
        if not isinstance(mint, str):
            return
        if kind == "tracked":
            if mint not in self.tracked:
                self.tracked[mint] = Tracked(mint, str(event["curve"]), int(event["received_ms"]))
        elif kind == "untracked":
            self.tracked.pop(mint, None)
        elif kind == "migrate_seen" and mint in self.tracked:
            if self.tracked[mint].migrate_ms is None:
                self.tracked[mint].migrate_ms = int(event["received_ms"])

    def _replay(self, path: Path, offset: int = 0) -> None:
        for event in _read_json_lines(path, offset):
            try:
                self._apply_event(event)
            except (KeyError, TypeError, ValueError):
                continue

    def _load_state(self) -> None:
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
            if raw["version"] != STATE_VERSION:
                raise ValueError("state version")
            tracked = {
                mint: Tracked(
                    mint,
                    str(entry["curve"]),
                    int(entry["tracked_ms"]),
                    entry.get("last_key"),
                    entry.get("last_progress"),
                    entry.get("last_slot"),
                    entry.get("last_change_ms"),
                    entry.get("migrate_ms"),
                    entry.get("complete_ms"),
                )
                for mint, entry in raw["tracked"].items()
            }
            sizes = {str(name): int(size) for name, size in raw["events_files"].items()}
            self._state_saved_ms: int | None = int(raw["saved_ms"])
        except FileNotFoundError:
            self._state_saved_ms = None
            self._rebuild()
            return
        except (ValueError, KeyError, TypeError, AttributeError, OSError) as error:
            log.warning(
                "state unreadable: rebuilding from events", extra={"error": type(error).__name__}
            )
            self._state_saved_ms = None
            self._rebuild()
            return
        self.tracked = tracked
        for path in sorted(self._events_dir.glob("*.jsonl")):
            size = path.stat().st_size
            offset = sizes.get(path.name, 0)
            if size > offset:
                self._replay(path, offset)
                self._dirty = True

    def _rebuild(self) -> None:
        """No usable state: replay every event. Last-seen contents are lost, so the first poll
        writes one line per curve again (a duplicate, never a loss)."""
        self.tracked = {}
        paths = sorted(self._events_dir.glob("*.jsonl"))
        for path in paths:
            self._replay(path)
        self._dirty = bool(paths)

    def save_state(self) -> None:
        """Write the state atomically; a failure is logged and retried later, never raised."""
        sizes = {path.name: path.stat().st_size for path in self._events_dir.glob("*.jsonl")}
        tracked = {
            mint: {
                "curve": t.curve,
                "tracked_ms": t.tracked_ms,
                "last_key": t.last_key,
                "last_progress": t.last_progress,
                "last_slot": t.last_slot,
                "last_change_ms": t.last_change_ms,
                "migrate_ms": t.migrate_ms,
                "complete_ms": t.complete_ms,
            }
            for mint, t in self.tracked.items()
        }
        document = {
            "version": STATE_VERSION,
            "saved_ms": self._wall_ms(),
            "events_files": sizes,
            "tracked": tracked,
        }
        tmp = self._state_path.with_name(self._state_path.name + ".tmp")
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            with tmp.open("w", encoding="utf-8", newline="\n") as handle:
                handle.write(_dumps(document))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self._state_path)
        except OSError as error:
            log.warning("state not saved", extra={"error": type(error).__name__})
            return
        self._dirty = False
        self._polls_since_save = 0

    def _note_restart(self) -> None:
        """Record the downtime since the previous process, if there was one."""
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
        self._last_ws_ms = self.started_ms

    # ------------------------------------------------------------------ websocket

    def handle_ws_text(self, text: str, received_ms: int) -> None:
        """Store one websocket message raw and act on creates and migrations."""
        line: dict[str, Any] = {"received_ms": received_ms}
        msg: Any = None
        try:
            msg = json.loads(text)
            line["msg"] = msg
        except ValueError:
            line["text"] = text
        _append_gz(self._dated("ws", received_ms, ".jsonl.gz"), _dumps(line))
        self._last_ws_ms = received_ms
        if self._ws_gap_start is not None:
            self._event(
                {
                    "type": "gap",
                    "kind": "ws",
                    "start_ms": self._ws_gap_start,
                    "end_ms": received_ms,
                    "received_ms": received_ms,
                },
                received_ms,
            )
            self._ws_gap_start = None
        if not isinstance(msg, dict):
            kind = "bad"
        elif "txType" in msg:
            kind = str(msg["txType"])
        else:
            kind = "ack" if "message" in msg else "other"
        self.ws_counts[kind] = self.ws_counts.get(kind, 0) + 1
        mint = msg.get("mint") if isinstance(msg, dict) else None
        if not isinstance(mint, str) or not mint:
            return
        if kind == "create":
            curve = msg.get("bondingCurveKey")
            if (
                msg.get("pool") == "pump"
                and isinstance(curve, str)
                and curve
                and mint not in self.tracked
            ):
                self._track(mint, curve, received_ms)
        elif kind == "migrate" and mint in self.tracked:
            if self.tracked[mint].migrate_ms is None:
                self.tracked[mint].migrate_ms = received_ms
                self._dirty = True
                self._event(
                    {"type": "migrate_seen", "mint": mint, "received_ms": received_ms}, received_ms
                )

    async def ws_loop(self) -> None:
        """One connection, reconnecting with growing waits; subscribes again after each drop."""
        s = self.settings
        backoff = s.ws_backoff_initial
        while not self._stopping():
            began = self._mono()
            try:
                async with self._connect(s.ws_url) as socket:
                    await socket.send(json.dumps({"method": "subscribeNewToken"}))
                    await socket.send(json.dumps({"method": "subscribeMigration"}))
                    self.ws_connected = True
                    while not self._stopping():
                        text = await asyncio.wait_for(socket.recv(), timeout=s.ws_silence_s)
                        if isinstance(text, bytes):
                            text = text.decode("utf-8", "replace")
                        self.handle_ws_text(text, self._wall_ms())
            except asyncio.CancelledError:
                raise
            except Exception as error:  # drop, silence or anything: reconnect
                log.warning("websocket down", extra={"error": type(error).__name__})
            finally:
                self.ws_connected = False
            if self._stopping():
                return
            if self._ws_gap_start is None:
                self._ws_gap_start = self._last_ws_ms
            if self._mono() - began >= s.ws_healthy_s:
                backoff = s.ws_backoff_initial
            await self._sleep(backoff)
            backoff = min(backoff * 2, s.ws_backoff_max)

    # ------------------------------------------------------------------ rpc

    def _http_rpc(self, keys: list[str]) -> tuple[int, Mapping[str, str], bytes]:
        s = self.settings
        body = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "getMultipleAccounts",
                "params": [keys, {"encoding": "base64", "commitment": s.commitment}],
            }
        ).encode()
        request = urllib.request.Request(
            s.rpc_url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "User-Agent": USER_AGENT,
                "Accept-Encoding": "gzip",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=s.rpc_timeout) as response:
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
                data = gzip.decompress(data)
            except OSError:
                pass
        return status, lowered, data

    async def _pace(self) -> None:
        spacing = self._spacing_mult / max(self.settings.max_calls_per_second, 1e-6)
        if self._last_call is not None:
            wait = spacing - (self._mono() - self._last_call)
            if wait > 0:
                await self._sleep(wait)
        self._last_call = self._mono()

    async def _fetch(self, keys: list[str]) -> tuple[int, int, int, list[Any]] | None:
        """One batch with retries: ``(request_ms, received_ms, slot, values)`` or ``None``."""
        s = self.settings
        for attempt in range(s.retries + 1):
            await self._pace()
            self.stats["calls"] += 1
            request_ms = self._wall_ms()
            delay = s.retry_base * (2**attempt)
            try:
                status, headers, body = await asyncio.to_thread(self._rpc, keys)
            except Exception as error:
                log.warning("rpc call failed", extra={"error": type(error).__name__})
            else:
                received_ms = self._wall_ms()
                self.stats["rpc_bytes"] += len(body)
                parsed = _parse_accounts(body, len(keys)) if status == 200 else None
                if parsed is not None:
                    self._ok_streak += 1
                    if self._ok_streak >= 20 and self._spacing_mult > 1.0:
                        self._spacing_mult = max(1.0, self._spacing_mult / 2)
                        self._ok_streak = 0
                    return request_ms, received_ms, parsed[0], parsed[1]
                if status == 429:
                    self.stats["http_429"] += 1
                    self._spacing_mult = min(self._spacing_mult * 2, 16.0)
                    retry_after = _retry_after(headers)
                    if retry_after is not None:
                        delay = retry_after
                    log.warning(
                        "rpc rate limited: slowing down",
                        extra={"retry_after": retry_after, "mult": self._spacing_mult},
                    )
                else:
                    log.warning("rpc bad response", extra={"http": status})
            self._ok_streak = 0
            self.stats["failed_calls"] += 1
            if attempt < s.retries and not self._stopping():
                await self._sleep(delay)
        return None

    # ------------------------------------------------------------------ polling

    def _record_account(
        self,
        tracked: Tracked,
        value: Any,
        request_ms: int,
        received_ms: int,
        slot: int,
        out: list[str],
    ) -> bool:
        """Compare with the last content; queue a line in ``out`` if it changed."""
        data_b64: str | None = None
        if isinstance(value, dict):
            data = value.get("data")
            if isinstance(data, list) and data and isinstance(data[0], str):
                data_b64 = data[0]
        key = data_b64 if data_b64 is not None else ""
        if key == tracked.last_key:
            tracked.last_slot = slot
            return False
        line: dict[str, Any] = {
            "mint": tracked.mint,
            "curve": tracked.curve,
            "request_ms": request_ms,
            "received_ms": received_ms,
            "slot": slot,
            "exists": data_b64 is not None,
        }
        if data_b64 is not None:
            line["data_b64"] = data_b64
            try:
                decoded = decode_curve(base64.b64decode(data_b64, validate=True))
            except (binascii.Error, ValueError):
                decoded = None
            if decoded is not None:
                progress = curve_progress(decoded, self.settings.full_curve_sol)
                decoded["progress"] = progress
                line["decoded"] = decoded
                tracked.last_progress = progress
                if decoded["complete"] and tracked.complete_ms is None:
                    tracked.complete_ms = received_ms
        out.append(_dumps(line))
        tracked.last_key, tracked.last_slot, tracked.last_change_ms = key, slot, received_ms
        self.stats["curve_lines"] += 1
        self._dirty = True
        return True

    def _policies(self, now_ms: int) -> None:
        """Untrack: migrated, expired, stale, then capacity (see the module docstring)."""
        s = self.settings
        for tracked in list(self.tracked.values()):
            age = (now_ms - tracked.tracked_ms) / 1000.0
            marks = [m for m in (tracked.migrate_ms, tracked.complete_ms) if m is not None]
            if marks and (now_ms - min(marks)) / 1000.0 >= s.migrated_grace_s:
                self._untrack(tracked, "migrated", now_ms)
            elif age >= s.expired_s:
                self._untrack(tracked, "expired", now_ms)
            elif age > s.stale_age_s and (tracked.last_progress or 0.0) < s.stale_progress:
                self._untrack(tracked, "stale", now_ms)
        while len(self.tracked) > s.max_tracked:
            ordered = sorted(self.tracked.values(), key=lambda t: t.tracked_ms)
            oldest = ordered[: max(1, math.ceil(len(ordered) / 2))]
            victim = min(oldest, key=lambda t: (t.last_progress or 0.0, t.tracked_ms))
            self._untrack(victim, "capacity", now_ms)

    async def poll_once(self) -> dict[str, Any]:
        """Read every tracked curve once, write the changes and the poll line."""
        self._in_poll = True
        try:
            return await self._poll()
        finally:
            self._in_poll = False

    async def _poll(self) -> dict[str, Any]:
        s = self.settings
        start_ms = self._wall_ms()
        snapshot = sorted(self.tracked.values(), key=lambda t: t.tracked_ms)
        calls0, failed0, r429_0 = (
            self.stats["calls"],
            self.stats["failed_calls"],
            self.stats["http_429"],
        )
        batches: list[dict[str, Any]] = []
        failed: list[list[str]] = []
        queried = changed = 0
        aborted = False
        for index in range(0, len(snapshot), s.batch_size):
            batch = snapshot[index : index + s.batch_size]
            if self._stopping():
                aborted = True
                failed.append([t.mint for t in snapshot[index:]])
                break
            result = await self._fetch([t.curve for t in batch])
            if result is None:
                failed.append([t.mint for t in batch])
                continue
            request_ms, received_ms, slot, values = result
            batches.append({"ms": received_ms, "slot": slot, "n": len(batch)})
            queried += len(batch)
            lines: list[str] = []
            for tracked, value in zip(batch, values):
                changed += self._record_account(
                    tracked, value, request_ms, received_ms, slot, lines
                )
            if lines:  # one write per batch: all its lines share one reception time
                _append_gz(self._dated("curves", received_ms, ".jsonl.gz"), "\n".join(lines))
        end_ms = self._wall_ms()
        line: dict[str, Any] = {
            "start_ms": start_ms,
            "end_ms": end_ms,
            "tracked": len(snapshot),
            "queried": queried,
            "changed": changed,
            "calls": self.stats["calls"] - calls0,
            "failed_calls": self.stats["failed_calls"] - failed0,
            "http_429": self.stats["http_429"] - r429_0,
            "batches": batches,
            "failed_batches": failed,
        }
        if aborted:
            line["aborted"] = True
        prev = self._last_poll_end_ms
        if prev is not None and start_ms - prev > GAP_INTERVALS * s.poll_seconds * 1000:
            line["after_gap_ms"] = start_ms - prev
        if snapshot and not batches and not aborted:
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
        before = set(self.tracked)
        self._policies(end_ms)
        line["untracked"] = sorted(before - set(self.tracked))
        _append_line(self._dated("polls", start_ms, ".jsonl"), _dumps(line))
        self.stats["polls"] += 1
        self._last_poll_end_ms = end_ms
        self._polls_since_save += 1
        if self._dirty and self._polls_since_save >= s.state_every_polls:
            self.save_state()
        log.info(
            "poll",
            extra={
                "tracked": len(snapshot),
                "changed": changed,
                "failed_batches": len(failed),
                "untracked": len(line["untracked"]),
            },
        )
        return line

    async def poll_loop(self) -> None:
        s = self.settings
        next_start = self._mono()
        while not self._stopping():
            wait = next_start - self._mono()
            if wait > 0:
                await self._sleep(wait)
            if self._stopping():
                return
            started = self._mono()
            try:
                await self.poll_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("poll failed")
            next_start = max(started + s.poll_seconds, self._mono())

    # ------------------------------------------------------------------ heartbeat

    def write_heartbeat(self, *, stopping: bool = False) -> dict[str, Any]:
        now = self._wall_ms()
        line: dict[str, Any] = {
            "ms": now,
            "started_ms": self.started_ms,
            "ws_connected": self.ws_connected,
            "ws_msgs": dict(self.ws_counts),
            "tracked": len(self.tracked),
            "last_ws_ms": self._last_ws_ms,
            "last_poll_end_ms": self._last_poll_end_ms,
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

    async def run(self, max_seconds: float | None = None, *, poll_grace: float = 10.0) -> None:
        """Run until stopped (or ``max_seconds``); the state is saved and a last heartbeat written."""
        self._stop = asyncio.Event()
        self._loop = asyncio.get_running_loop()
        ws = asyncio.create_task(self.ws_loop())
        beat = asyncio.create_task(self.heartbeat_loop())
        poll = asyncio.create_task(self.poll_loop())
        try:
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=max_seconds)
            except TimeoutError:
                pass
        finally:
            self._stop.set()
            for task in (ws, beat):
                task.cancel()
            if self._in_poll:  # let a poll in progress finish (it checks the stop flag)
                try:
                    await asyncio.wait_for(poll, timeout=poll_grace)
                except (TimeoutError, asyncio.CancelledError):
                    pass
                except Exception:
                    log.exception("poll task ended with an error")
            poll.cancel()
            await asyncio.gather(ws, beat, poll, return_exceptions=True)
            self.write_heartbeat(stopping=True)
            self.save_state()


# --------------------------------------------------------------------------- helpers


def _parse_accounts(body: bytes, expected: int) -> tuple[int, list[Any]] | None:
    try:
        result = json.loads(body)["result"]
        values, slot = result["value"], int(result["context"]["slot"])
    except (ValueError, KeyError, TypeError):
        return None
    if not isinstance(values, list) or len(values) != expected:
        return None
    return slot, values


def _retry_after(headers: Mapping[str, str]) -> float | None:
    try:
        return min(max(float(headers.get("retry-after", "")), 0.0), RETRY_AFTER_CAP)
    except ValueError:
        return None


def _default_connect(url: str) -> AbstractAsyncContextManager[Any]:
    import websockets

    return websockets.connect(url, ping_interval=20, open_timeout=20, max_size=2**22)


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    from cryptolab.config import load_config
    from cryptolab.logging_setup import configure_logging

    defaults = Settings()
    parser = argparse.ArgumentParser(
        prog="python -m cryptolab.solana.collect.pump_curves", description=__doc__.splitlines()[0]
    )
    parser.add_argument("--poll-seconds", type=float, default=defaults.poll_seconds)
    parser.add_argument("--max-calls-per-second", type=float, default=defaults.max_calls_per_second)
    parser.add_argument("--max-tracked", type=int, default=defaults.max_tracked)
    parser.add_argument(
        "--idle-stale-minutes",
        type=float,
        default=defaults.stale_age_s / 60,
        help="age after which a curve under --stale-progress is dropped",
    )
    parser.add_argument("--stale-progress", type=float, default=defaults.stale_progress)
    parser.add_argument("--expired-hours", type=float, default=defaults.expired_s / 3600)
    parser.add_argument(
        "--migrated-grace-minutes", type=float, default=defaults.migrated_grace_s / 60
    )
    parser.add_argument("--full-curve-sol", type=float, default=defaults.full_curve_sol)
    parser.add_argument(
        "--rpc-url",
        default=defaults.rpc_url,
        help="public Solana RPC (default: api.mainnet-beta.solana.com)",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="output folder (default: <data_root>/signals/pump_curves)",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="stop cleanly after N seconds (default: run forever)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print the configuration; no connection, no files"
    )
    args = parser.parse_args(argv)
    settings = Settings(
        rpc_url=args.rpc_url,
        poll_seconds=args.poll_seconds,
        max_calls_per_second=args.max_calls_per_second,
        max_tracked=args.max_tracked,
        stale_age_s=args.idle_stale_minutes * 60,
        stale_progress=args.stale_progress,
        expired_s=args.expired_hours * 3600,
        migrated_grace_s=args.migrated_grace_minutes * 60,
        full_curve_sol=args.full_curve_sol,
    )

    config = load_config()
    data_root = config.paths.data_root
    root = args.root or data_root / "signals" / "pump_curves"
    if args.dry_run:
        print(
            json.dumps(
                {"root": str(root), "max_seconds": args.max_seconds, "settings": settings.__dict__},
                indent=1,
                default=str,
            )
        )
        return 0
    stamp = datetime.now(UTC).strftime("%Y%m%d")
    configure_logging(
        config.logging.level,
        log_file=data_root / config.logging.directory / f"pump_curves_{stamp}.jsonl",
    )
    collector = Collector(root, settings)

    def _stop(signum: int, _frame: Any) -> None:
        log.info("signal received: stopping", extra={"signal": signum})
        collector.request_stop()

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    try:
        asyncio.run(collector.run(max_seconds=args.max_seconds))
    except KeyboardInterrupt:
        log.info("interrupted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
