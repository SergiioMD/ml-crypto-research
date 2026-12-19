"""Recorder of DEX Screener "attention" signals: ``python -m cryptolab.solana.collect.dexscreener_signals``.

Five public endpoints (no key, 60 requests per minute each) are polled once per cycle:
community takeovers, token profiles, latest boosts, top boosts and ads. These signals cannot be
rebuilt later, so the one rule is the CAUSALITY CONTRACT: every item is stored with the local
time at which the response that first contained it was RECEIVED (``received_ms``, UTC epoch
ms). That time, never a timestamp inside the payload, is when the information became available.
Nothing is ever back-filled or re-dated.

Outputs in ``<data_root>/signals/dexscreener``:

* ``raw/YYYY-MM-DD/{endpoint}.jsonl.gz``: one JSON line per response (UTC date of reception):
  ``endpoint, request_ms, received_ms, http, sha256, payload``. A payload byte-identical to the
  previous one of that endpoint in the same day file is replaced by ``"unchanged": true`` (the
  hash stays); the first line of a day, and of a restart, always carries the payload.
* ``events/YYYY-MM-DD.jsonl``: one line the first time an item appears (``first_seen_ms``) and
  one more whenever a tracked field of it changes (``changed_ms``). An item is
  ``(endpoint, chainId, tokenAddress)`` and an endpoint may list several entries of the same
  token (several ads, successive boosts): each distinct tuple of tracked values is an entry, and
  a never-seen tuple is a change event (``changed`` holds old/new against the previous new
  entry; ``tracked`` holds the whole tuple). ``after_gap_ms`` appears when the recorder had not
  received a good response of that endpoint for more than three intervals: the item may have
  appeared during that gap. ``initial_snapshot`` marks the events of the very first response
  of an endpoint (a backlog: ``first_seen_ms`` is only an upper bound of their real time).
* ``cycles.jsonl``: one heartbeat line per cycle (start/end ms and a status per endpoint).
  Gaps in it are how later code knows the recorder was down.
* ``state.json``: what was already seen, written atomically every few cycles and at exit. The
  events files are the ground truth: after a crash, a missing or a corrupt state the events
  written after the saved state (or all of them) are replayed, so a restart never re-dates an
  item.

Nothing here trades, signs or sends anything; only GET requests to ``api.dexscreener.com``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

BASE_URL = "https://api.dexscreener.com"
USER_AGENT = "research-client/1.0 (read-only; no trading)"

#: slug -> path. The slug names the raw file and the ``endpoint`` field.
ENDPOINTS: dict[str, str] = {
    "community-takeovers": "/community-takeovers/latest/v1",
    "token-profiles": "/token-profiles/latest/v1",
    "token-boosts-latest": "/token-boosts/latest/v1",
    "token-boosts-top": "/token-boosts/top/v1",
    "ads": "/ads/latest/v1",
}

#: Fields whose change (or a new distinct combination) is an event, per endpoint. Discovered
#: from the real responses (2026-11-12): boosts carry ``amount``/``totalAmount`` (top boosts
#: only ``totalAmount``), profiles ``updatedAt``/``cto``, takeovers ``claimDate``, and an ad is
#: identified by ``type``/``date`` with ``impressions`` or ``durationHours``.
TRACKED: dict[str, tuple[str, ...]] = {
    "community-takeovers": ("claimDate",),
    "token-profiles": ("updatedAt", "cto"),
    "token-boosts-latest": ("amount", "totalAmount"),
    "token-boosts-top": ("amount", "totalAmount"),
    "ads": ("type", "date", "impressions", "durationHours"),
}

STATE_NAME = "state.json"
STATE_VERSION = 1
GAP_INTERVALS = 3  # a gap is longer than this many intervals
BODY_LIMIT = 2_000  # characters kept of a non-200 body
CYCLES_TAIL_BYTES = 512 * 1024

log = logging.getLogger("cryptolab.solana.collect.dexscreener_signals")

# (url, timeout) -> (HTTP status, body bytes). Raises OSError on network problems.
Transport = Callable[[str, float], tuple[int, bytes]]

Signature = tuple[Any, ...]


def urllib_transport(url: str, timeout: float) -> tuple[int, bytes]:
    """GET ``url``; return (HTTP status, raw body). HTTP errors are returned, not raised."""
    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        try:
            return error.code, error.read(BODY_LIMIT * 4)
        except OSError:
            return error.code, b""


# --------------------------------------------------------------------------- small helpers


def _day(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, UTC).strftime("%Y-%m-%d")


def _scalar(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return json.dumps(value, sort_keys=True)


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"))


def _item_key(chain: str, address: str) -> str:
    """EVM addresses differ only in case between responses; Solana ones are case sensitive."""
    return f"{chain}|{address.lower() if address.lower().startswith('0x') else address}"


def _append_line(path: Path, line: str) -> None:
    """Append one line durably; a torn previous line is closed first so it cannot swallow it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    prefix = b""
    if path.exists() and path.stat().st_size > 0:
        with path.open("rb") as probe:
            probe.seek(-1, os.SEEK_END)
            if probe.read(1) != b"\n":
                prefix = b"\n"
    with path.open("ab") as handle:
        handle.write(prefix + line.encode("utf-8") + b"\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read_json_lines(path: Path, offset: int = 0) -> Iterable[dict[str, Any]]:
    with path.open("rb") as handle:
        handle.seek(offset)
        for raw in handle:
            try:
                value = json.loads(raw)
            except ValueError:
                continue
            if isinstance(value, dict):
                yield value


class _ItemState:
    """Seen entries of one item: the set of tracked tuples and the last new one."""

    __slots__ = ("first_ms", "sigs", "last")

    def __init__(self, first_ms: int, sig: Signature) -> None:
        self.first_ms = first_ms
        self.sigs: set[Signature] = {sig}
        self.last = sig


# --------------------------------------------------------------------------- recorder


class Recorder:
    """Polls the endpoints and writes the raw log, the events and the heartbeat.

    ``client`` is a :data:`Transport`; ``wall_ms``, ``monotonic`` and ``sleep`` are injectable
    so tests need no network and no real waiting.
    """

    def __init__(
        self,
        root: Path,
        *,
        client: Transport | None = None,
        wall_ms: Callable[[], int] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        interval: float = 60.0,
        min_spacing: float = 1.0,
        backoff: float = 60.0,
        timeout: float = 30.0,
        state_every: int = 5,
        endpoints: Mapping[str, str] | None = None,
    ) -> None:
        self.root = root
        self._client = client or urllib_transport
        self._wall_ms = wall_ms or (lambda: time.time_ns() // 1_000_000)
        self._mono, self._sleep = monotonic, sleep
        self.interval, self.min_spacing, self.backoff = interval, min_spacing, backoff
        self.timeout, self.state_every = timeout, max(1, state_every)
        self.endpoints = dict(endpoints or ENDPOINTS)
        self.gap_ms = int(GAP_INTERVALS * interval * 1000)
        self._last_request: float | None = None
        self._backoff_until: dict[str, float] = {}
        self._last_hash: dict[str, tuple[str, str]] = {}  # slug -> (sha256, UTC day), memory only
        self._last_ok_ms: dict[str, int] = {}
        self._prev_cycle_end: int | None = None
        self._items: dict[str, dict[str, _ItemState]] = {slug: {} for slug in self.endpoints}
        self._dirty = False
        self._cycles_since_save = 0
        self._load_state()
        self._load_heartbeat()

    # ------------------------------------------------------------------ paths

    @property
    def _events_dir(self) -> Path:
        return self.root / "events"

    @property
    def _cycles_path(self) -> Path:
        return self.root / "cycles.jsonl"

    @property
    def _state_path(self) -> Path:
        return self.root / STATE_NAME

    # ------------------------------------------------------------------ state

    def _apply(self, slug: str, key: str, ms: int, sig: Signature) -> None:
        """Idempotently register one entry (live or replayed from an event)."""
        items = self._items.setdefault(slug, {})
        state = items.get(key)
        if state is None:
            items[key] = _ItemState(ms, sig)
            return
        state.first_ms = min(state.first_ms, ms)
        if sig not in state.sigs:
            state.sigs.add(sig)
            state.last = sig

    def _replay(self, path: Path, offset: int = 0) -> None:
        for event in _read_json_lines(path, offset):
            try:
                slug = event["endpoint"]
                fields = TRACKED[slug]
                tracked = event["tracked"]
                key = _item_key(event["chain_id"], event["token_address"])
                ms = int(
                    event["first_seen_ms"] if "first_seen_ms" in event else event["changed_ms"]
                )
                sig = tuple(_scalar(tracked.get(name)) for name in fields)
            except (KeyError, TypeError, ValueError, AttributeError):
                continue
            self._apply(slug, key, ms, sig)

    def _rebuild(self) -> None:
        self._items = {slug: {} for slug in self.endpoints}
        for path in sorted(self._events_dir.glob("*.jsonl")):
            self._replay(path)
        self._dirty = True

    def _load_state(self) -> None:
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
            if raw["version"] != STATE_VERSION:
                raise ValueError("state version")
            items: dict[str, dict[str, _ItemState]] = {slug: {} for slug in self.endpoints}
            for slug, entries in raw["items"].items():
                for key, entry in entries.items():
                    state = _ItemState(int(entry["f"]), tuple(entry["l"]))
                    state.sigs = {tuple(sig) for sig in entry["s"]}
                    state.sigs.add(state.last)
                    items.setdefault(slug, {})[key] = state
            sizes = {str(name): int(size) for name, size in raw["events_files"].items()}
        except FileNotFoundError:
            self._rebuild()
            return
        except (ValueError, KeyError, TypeError, AttributeError, OSError) as error:
            log.warning(
                "state unreadable: rebuilding from events", extra={"error": type(error).__name__}
            )
            self._rebuild()
            return
        self._items = items
        for path in sorted(self._events_dir.glob("*.jsonl")):
            size = path.stat().st_size
            offset = sizes.get(path.name, 0)
            if size > offset:
                self._replay(path, offset)
                self._dirty = True

    def save_state(self) -> None:
        """Write the state atomically; a failure is logged and retried later, never raised."""
        sizes = {path.name: path.stat().st_size for path in self._events_dir.glob("*.jsonl")}
        items = {
            slug: {
                key: {
                    "f": state.first_ms,
                    "l": list(state.last),
                    "s": [list(sig) for sig in sorted(state.sigs, key=repr)],
                }
                for key, state in entries.items()
            }
            for slug, entries in self._items.items()
        }
        document = {
            "version": STATE_VERSION,
            "saved_ms": self._wall_ms(),
            "events_files": sizes,
            "items": items,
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
        self._cycles_since_save = 0

    def close(self) -> None:
        if self._dirty:
            self.save_state()

    # ------------------------------------------------------------------ heartbeat

    def _load_heartbeat(self) -> None:
        """Last good reception per endpoint and end of the last cycle, from ``cycles.jsonl``."""
        path = self._cycles_path
        if not path.exists():
            return
        try:
            size = path.stat().st_size
            with path.open("rb") as handle:
                handle.seek(max(0, size - CYCLES_TAIL_BYTES))
                lines = handle.read().splitlines()
        except OSError:
            return
        for raw in reversed(lines):
            try:
                line = json.loads(raw)
                end = int(line["cycle_end_ms"])
                endpoints = line["endpoints"]
            except (ValueError, KeyError, TypeError):
                continue
            if self._prev_cycle_end is None:
                self._prev_cycle_end = end
            for slug, info in endpoints.items():
                if slug in self.endpoints and slug not in self._last_ok_ms:
                    if (
                        isinstance(info, dict)
                        and info.get("status") == "ok"
                        and isinstance(info.get("received_ms"), int)
                    ):
                        self._last_ok_ms[slug] = info["received_ms"]
            if len(self._last_ok_ms) == len(self.endpoints):
                break

    # ------------------------------------------------------------------ one request

    def _pace(self) -> None:
        if self._last_request is not None:
            wait = self.min_spacing - (self._mono() - self._last_request)
            if wait > 0:
                self._sleep(wait)
        self._last_request = self._mono()

    def _write_raw(
        self, slug: str, request_ms: int, received_ms: int, status: int, body: bytes
    ) -> tuple[Any, bool]:
        """Append the raw line; return (parsed payload or ``None`` if malformed, is_list)."""
        day = _day(received_ms)
        line: dict[str, Any] = {
            "endpoint": slug,
            "request_ms": request_ms,
            "received_ms": received_ms,
            "http": status,
        }
        parsed: Any = None
        good = False
        if status == 200:
            sha = hashlib.sha256(body).hexdigest()
            line["sha256"] = sha
            try:
                parsed = json.loads(body)
                good = isinstance(parsed, list)
            except ValueError:
                parsed = None
            if not good:
                line["malformed"] = True
            previous = self._last_hash.get(slug)
            if previous == (sha, day):
                line["unchanged"] = True
            elif good:
                line["payload"] = parsed
            elif parsed is not None:
                line["payload"] = parsed
            else:
                line["payload"] = body.decode("utf-8", "replace")
            self._last_hash[slug] = (sha, day)
        else:
            text = body.decode("utf-8", "replace")
            line["payload"] = text[:BODY_LIMIT]
            if len(text) > BODY_LIMIT:
                line["truncated"] = True
        path = self.root / "raw" / day / f"{slug}.jsonl.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "ab") as handle:
            handle.write(_dumps(line).encode("utf-8") + b"\n")
        return (parsed if good else None), good

    def _events_for(
        self, slug: str, payload: list[Any], received_ms: int, gap: int | None
    ) -> list[dict[str, Any]]:
        fields = TRACKED[slug]
        # The very first response of an endpoint is a backlog: those items appeared at some
        # unknown earlier time, so their first_seen_ms is only an upper bound.
        initial = not self._items.get(slug)
        view: dict[str, tuple[set[Signature], Signature]] = {}
        out: list[dict[str, Any]] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            chain, address = item.get("chainId"), item.get("tokenAddress")
            if (
                not isinstance(chain, str)
                or not isinstance(address, str)
                or not chain
                or not address
            ):
                continue
            key = _item_key(chain, address)
            sig = tuple(_scalar(item.get(name)) for name in fields)
            if key in view:
                sigs, last = view[key]
            elif key in self._items.get(slug, {}):
                state = self._items[slug][key]
                sigs, last = set(state.sigs), state.last
            else:
                sigs, last = set(), ()
            if sig in sigs:
                continue
            event: dict[str, Any] = {"endpoint": slug, "chain_id": chain, "token_address": address}
            if not sigs:
                event["first_seen_ms"] = received_ms
                event["changed"] = {
                    name: {"old": None, "new": value}
                    for name, value in zip(fields, sig)
                    if value is not None
                }
            else:
                event["changed_ms"] = received_ms
                event["changed"] = {
                    name: {"old": old, "new": new}
                    for name, old, new in zip(fields, last, sig)
                    if old != new
                }
            event["tracked"] = dict(zip(fields, sig))
            if gap is not None:
                event["after_gap_ms"] = gap
            if initial:
                event["initial_snapshot"] = True
            event["received_ms"] = received_ms
            event["item"] = item
            out.append(event)
            sigs.add(sig)
            view[key] = (sigs, sig)
        return out

    def _poll(self, slug: str, path: str) -> dict[str, Any]:
        """Request one endpoint and store what came back; return its heartbeat entry."""
        if self._mono() < self._backoff_until.get(slug, float("-inf")):
            return {"status": "skipped_backoff", "http": None}
        url = BASE_URL + path
        self._pace()
        request_ms = self._wall_ms()
        try:
            status, body = self._client(url, self.timeout)
        except Exception as error:  # network, timeout, anything: the loop must go on
            log.warning("request failed", extra={"endpoint": slug, "error": type(error).__name__})
            return {"status": f"error:{type(error).__name__}", "http": None}
        received_ms = self._wall_ms()
        if status == 429:
            self._backoff_until[slug] = self._mono() + self.backoff
            log.warning(
                "rate limited: backing off", extra={"endpoint": slug, "seconds": self.backoff}
            )
        payload, good = self._write_raw(slug, request_ms, received_ms, status, body)
        entry: dict[str, Any] = {"status": "", "http": status, "received_ms": received_ms}
        if status != 200:
            entry["status"] = f"http_{status}"
            return entry
        if not good:
            entry["status"] = "malformed"
            return entry
        previous_ok = self._last_ok_ms.get(slug)
        gap = (
            received_ms - previous_ok
            if previous_ok is not None and received_ms - previous_ok > self.gap_ms
            else None
        )
        events = self._events_for(slug, payload, received_ms, gap)
        for event in events:
            _append_line(self._events_dir / f"{_day(received_ms)}.jsonl", _dumps(event))
        for event in events:
            sig = tuple(event["tracked"].values())
            self._apply(
                slug, _item_key(event["chain_id"], event["token_address"]), received_ms, sig
            )
        if events:
            self._dirty = True
        self._last_ok_ms[slug] = received_ms
        entry.update(status="ok", items=len(payload), events=len(events))
        if gap is not None:
            entry["after_gap_ms"] = gap
        return entry

    # ------------------------------------------------------------------ cycles

    def run_cycle(self) -> dict[str, Any]:
        """One pass over the endpoints; never raises for a problem of one endpoint."""
        start = self._wall_ms()
        report: dict[str, Any] = {}
        for slug, path in self.endpoints.items():
            try:
                report[slug] = self._poll(slug, path)
            except Exception as error:
                log.exception("endpoint failed", extra={"endpoint": slug})
                report[slug] = {"status": f"error:{type(error).__name__}", "http": None}
        end = self._wall_ms()
        line: dict[str, Any] = {
            "cycle_start_ms": start,
            "cycle_end_ms": end,
            "interval_s": self.interval,
            "endpoints": report,
        }
        if self._prev_cycle_end is not None and start - self._prev_cycle_end > self.gap_ms:
            line["after_gap_ms"] = start - self._prev_cycle_end
        self._cycles_since_save += 1
        if self._dirty and self._cycles_since_save >= self.state_every:
            self.save_state()
        _append_line(self._cycles_path, _dumps(line))
        self._prev_cycle_end = end
        counts = {slug: info.get("events", 0) for slug, info in report.items()}
        log.info(
            "cycle", extra={"status": {s: i["status"] for s, i in report.items()}, "events": counts}
        )
        return line

    def run(self, max_cycles: int | None = None) -> int:
        """Loop until ``max_cycles`` (forever when ``None``); the state is saved at the end."""
        done = 0
        next_start = self._mono()
        try:
            while max_cycles is None or done < max_cycles:
                wait = next_start - self._mono()
                if wait > 0:
                    self._sleep(wait)
                started = self._mono()
                self.run_cycle()
                done += 1
                next_start = max(started + self.interval, self._mono())
        finally:
            self.close()
        return done


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    from cryptolab.config import load_config
    from cryptolab.logging_setup import configure_logging

    parser = argparse.ArgumentParser(
        prog="python -m cryptolab.solana.collect.dexscreener_signals",
        description=__doc__.splitlines()[0],
    )
    parser.add_argument("--interval", type=float, default=60.0, help="seconds between cycles")
    parser.add_argument(
        "--max-cycles", type=int, default=None, help="stop after N cycles (default: run forever)"
    )
    parser.add_argument(
        "--min-spacing", type=float, default=1.0, help="minimum seconds between two requests"
    )
    parser.add_argument("--backoff", type=float, default=60.0, help="seconds after an HTTP 429")
    parser.add_argument(
        "--dry-run", action="store_true", help="print what would be requested; no request, no files"
    )
    args = parser.parse_args(argv)

    config = load_config()
    data_root = config.paths.data_root
    root = data_root / "signals" / "dexscreener"
    if args.dry_run:
        print(
            json.dumps(
                {
                    "root": str(root),
                    "interval_s": args.interval,
                    "min_spacing_s": args.min_spacing,
                    "max_cycles": args.max_cycles,
                    "requests_per_cycle": [BASE_URL + path for path in ENDPOINTS.values()],
                },
                indent=1,
            )
        )
        return 0
    stamp = datetime.now(UTC).strftime("%Y%m%d")
    configure_logging(
        config.logging.level,
        log_file=data_root / config.logging.directory / f"dexscreener_signals_{stamp}.jsonl",
    )
    recorder = Recorder(
        root, interval=args.interval, min_spacing=args.min_spacing, backoff=args.backoff
    )
    try:
        recorder.run(max_cycles=args.max_cycles)
    except KeyboardInterrupt:
        log.info("interrupted: state saved")
    return 0


if __name__ == "__main__":
    sys.exit(main())
