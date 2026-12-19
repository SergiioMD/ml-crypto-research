"""Deterministic, resumable cohort of standard PumpSwap pools: ``python -m cryptolab.solana.study.cohort``.

For each ISO week 2026-W22..2026-W44 (Monday 00:00 to Sunday 23:59:59 UTC) the successful
signatures of the migration account are sorted by their text and shuffled with
``random.Random(f"20261111:{week}")``. They are classified in that order until 100 standard,
non-excluded pools are found or 1,000 signatures are classified (errors do not count).

Outputs in ``<data_root>/puerta_a/cohort``:

* ``population/``: per-week sorted signature lists and a slot-by-time index, built in one
  streaming pass over the signatures file (reused while the file is unchanged);
* ``classified.jsonl``: append-only, one row per classification attempt (the last row of a
  signature wins, so a later success supersedes an earlier error);
* ``cohort.json``: per week, the ordered standard pools (``part_a`` for the first 60). It is
  a pure function of the shuffled order and the classifications, so interrupting and
  resuming gives the same file. A week whose walk reaches a signature without a final
  classification is ``incomplete`` and lists only the pools before it, which are already
  final (a prefix of the complete list);
* ``manifest.json``: seed, hash and row count of the signatures file, counts per week and
  class, credits spent, budget state, date.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import sys
from array import array
from collections import Counter
from collections.abc import Iterable, Mapping
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from cryptolab.config import REPO_ROOT, load_config
from cryptolab.solana.study.classify import classify_signature

SEED = 20261111
WEEKS = tuple(f"2026-W{number}" for number in range(22, 45))
TARGET_PER_WEEK = 100
CAP_PER_WEEK = 1_000
PART_A_PER_WEEK = 60
BUDGET_CREDITS = 25_000
WINDOW_SECONDS = 7_800  # 130 minutes of exact swaps (part A)
CREDITS_PER_SIGNATURE_MAX = 2
DEFAULT_SIGNATURES = Path("spike_0_5") / "withdraw_authority_signatures.jsonl"
EXCLUDED_POOLS = frozenset(
    {
        "9m5HMyN1SGR31ZhbrihBq2Bivv2iyrXJAPvsp57HE1PS",
        "7Ure49YjbJ1pZaq7pvA6gPygYgZegjpWne2bQsbkbwn5",
        "HBwKxBL2UjGdAuRZRgifqeN4PupLcdu3ma5tBp6jSad6",
        "AdtwHUWEzULuyJtwP9As4X6q2pxKXxLedEdRZ1nChwTp",
    }
)
PHASE_2A_SAMPLE = REPO_ROOT / "tests" / "fixtures" / "pumpswap_swaps.json"

log = logging.getLogger("cryptolab.solana.study.cohort")


# --------------------------------------------------------------------------- weeks


def week_bounds(week: str) -> tuple[int, int]:
    """(first second, last second) of an ISO week such as ``"2026-W22"``, UTC."""
    year, number = week.split("-W")
    monday = date.fromisocalendar(int(year), int(number), 1)
    start = datetime(monday.year, monday.month, monday.day, tzinfo=UTC)
    end = start + timedelta(days=7)
    return int(start.timestamp()), int(end.timestamp()) - 1


def iso_week(block_time: int) -> str:
    """ISO week label of a UTC timestamp."""
    year, number, _ = datetime.fromtimestamp(block_time, tz=UTC).isocalendar()
    return f"{year}-W{number:02d}"


def shuffled(signatures: Iterable[str], week: str) -> list[str]:
    """Signatures sorted by text, then shuffled with the week's seed."""
    order = sorted(set(signatures))
    random.Random(f"{SEED}:{week}").shuffle(order)
    return order


def excluded_pools(sample: Path = PHASE_2A_SAMPLE) -> frozenset[str]:
    """Pools already seen before the study: the brief's list plus the Phase 2a sample."""
    pools = json.loads(sample.read_text(encoding="utf-8"))["pools"]
    return EXCLUDED_POOLS | frozenset(pools)


# --------------------------------------------------------------------------- population


class SlotIndex:
    """Latest slot observed at or before a block time, from every row of the signatures file.

    The migration account has a transaction every few seconds, so this is a tight lower
    bound of the last slot of a window (used as the end of the downloaded window).
    """

    def __init__(self, times: np.ndarray, slots: np.ndarray) -> None:
        self.times, self.slots = times, slots

    @classmethod
    def load(cls, directory: Path) -> SlotIndex:
        data = np.load(directory / "slot_index.npz")
        return cls(data["times"], data["slots"])

    def last_slot_at_or_before(self, block_time: int) -> int | None:
        index = int(np.searchsorted(self.times, block_time, side="right")) - 1
        return None if index < 0 else int(self.slots[index])


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def ensure_population(signatures_path: Path, directory: Path) -> dict[str, Any]:
    """Build (or reuse) the per-week populations in one streaming pass over the file."""
    stat = signatures_path.stat()
    index_path = directory / "index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        if index["bytes"] == stat.st_size and index["mtime_ns"] == stat.st_mtime_ns:
            return index
    weeks: dict[str, set[str]] = {week: set() for week in WEEKS}
    bounds = {week: week_bounds(week) for week in WEEKS}
    first, last = bounds[WEEKS[0]][0], bounds[WEEKS[-1]][1]
    digest = hashlib.sha256()
    rows = ok_rows = ok_in_weeks = duplicates = 0
    times = array("q")  # 8 bytes per row: the file has millions of rows
    slots = array("q")
    with signatures_path.open("rb") as handle:
        for line in handle:
            digest.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            rows += 1
            times.append(row["t"])
            slots.append(row["slot"])
            if not row["ok"]:
                continue
            ok_rows += 1
            if first <= row["t"] <= last:
                bucket = weeks[iso_week(row["t"])]
                if row["s"] in bucket:
                    duplicates += 1
                bucket.add(row["s"])
                ok_in_weeks += 1
    directory.mkdir(parents=True, exist_ok=True)
    for week, signatures in weeks.items():
        _write_atomic(directory / f"{week}.txt", "".join(s + "\n" for s in sorted(signatures)))
    time_values = np.frombuffer(times, dtype=np.int64)
    slot_values = np.frombuffer(slots, dtype=np.int64)
    order = np.lexsort((slot_values, time_values))
    sorted_times = time_values[order]
    running_max = np.maximum.accumulate(slot_values[order])
    keep = np.append(sorted_times[1:] != sorted_times[:-1], True)  # last row of each time
    np.savez_compressed(
        directory / "slot_index.npz", times=sorted_times[keep], slots=running_max[keep]
    )
    index = {
        "source": str(signatures_path),
        "sha256": digest.hexdigest(),
        "rows": rows,
        "bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "ok_rows": ok_rows,
        "ok_rows_in_weeks": ok_in_weeks,
        "duplicate_ok_rows_in_weeks": duplicates,
        "per_week": {week: len(signatures) for week, signatures in weeks.items()},
    }
    _write_atomic(index_path, json.dumps(index, indent=1, sort_keys=True) + "\n")
    return index


def load_week(directory: Path, week: str) -> list[str]:
    return (directory / f"{week}.txt").read_text(encoding="utf-8").split()


# --------------------------------------------------------------------------- classified rows


def _open_append(path: Path):
    """Open the append-only log; a partial last line from a crash is closed off first."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size:
        with path.open("rb") as handle:
            handle.seek(-1, os.SEEK_END)
            ends_cleanly = handle.read(1) == b"\n"
        if not ends_cleanly:
            with path.open("ab") as handle:
                handle.write(b"\n")
    return path.open("a", encoding="utf-8", newline="\n")


def read_classified(path: Path) -> tuple[list[dict[str, Any]], int]:
    """All valid rows in file order and the number of unreadable lines."""
    rows, corrupt = [], 0
    if not path.exists():
        return rows, corrupt
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            corrupt += 1
    return rows, corrupt


def final_records(rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Signature -> its last row, keeping a success over any later error."""
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        previous = out.get(row["signature"])
        if previous is not None and previous["kind"] != "error" and row["kind"] == "error":
            continue
        out[row["signature"]] = dict(row)
    return out


# --------------------------------------------------------------------------- selection

_POOL_FIELDS = (
    "signature",
    "pool",
    "slot",
    "block_time",
    "base_mint",
    "quote_mint",
    "lp_mint",
    "creator",
    "coin_creator",
    "is_mayhem_mode",
    "is_cashback_coin",
    "creator_fee_bps",
    "is_holder_reward",
    "pool_base_token_account",
    "pool_quote_token_account",
    "base_reserve_after_migration",
    "quote_reserve_after_migration",
    "virtual_quote_at_creation",
    "virtual_quote_reserves",
    "account_read_slot",
    "account_protocol_fees",
    "account_creator_fees",
    "same_tx_swaps",
    "same_tx_actions",
    "tx_version",
)


class _Walk:
    """Counting rules shared by the runner and :func:`select_week`."""

    def __init__(self, excluded: set[str] | frozenset[str]) -> None:
        self.excluded = excluded
        self.classified = 0
        self.pools: list[dict[str, Any]] = []
        self.seen: set[str] = set()
        self.excluded_seen: list[str] = []
        self.duplicate_pools: list[str] = []

    def add(self, signature: str, record: Mapping[str, Any]) -> None:
        self.classified += 1
        if record["kind"] != "migration" or not record.get("standard"):
            return
        pool = record["pool"]
        if pool in self.excluded:
            self.excluded_seen.append(pool)
        elif pool in self.seen:
            self.duplicate_pools.append(pool)
        else:
            self.seen.add(pool)
            self.pools.append({**record, "signature": signature})

    def done(self, target: int, cap: int) -> str | None:
        if len(self.pools) >= target:
            return "target"
        if self.classified >= cap:
            return "cap"
        return None


def select_week(
    order: list[str],
    records: Mapping[str, Mapping[str, Any]],
    *,
    excluded: set[str] | frozenset[str],
    target: int = TARGET_PER_WEEK,
    cap: int = CAP_PER_WEEK,
    part_a: int = PART_A_PER_WEEK,
) -> dict[str, Any]:
    """Walk the shuffled order and return the week's selection (pure function)."""
    walk = _Walk(excluded)
    status, reason = "complete", "exhausted"
    for signature in order:
        reason = walk.done(target, cap)
        if reason:
            break
        record = records.get(signature)
        if record is None or record["kind"] == "error":
            status, reason = "incomplete", None
            break
        walk.add(signature, record)
    else:
        reason = walk.done(target, cap) or "exhausted"
    pools = []
    for rank, record in enumerate(walk.pools, start=1):
        entry = {field: record.get(field) for field in _POOL_FIELDS}
        pools.append({"rank": rank, "part_a": rank <= part_a, **entry})
    return {
        "status": status,
        "stop_reason": reason,
        "classified": walk.classified,
        "standard": len(pools),
        "pools": pools,
        "excluded_seen": walk.excluded_seen,
        "duplicate_pools": walk.duplicate_pools,
    }


# --------------------------------------------------------------------------- run


def run_cohort(
    rpc: Any,
    *,
    signatures_path: Path,
    out_dir: Path,
    weeks: Iterable[str] = WEEKS,
    max_signatures: int | None = None,
    budget: int = BUDGET_CREDITS,
    excluded: set[str] | frozenset[str] | None = None,
    target: int = TARGET_PER_WEEK,
    cap: int = CAP_PER_WEEK,
) -> dict[str, Any]:
    """Classify what is missing for ``weeks`` and rewrite ``cohort.json`` and the manifest.

    ``max_signatures`` limits the new classifications of this run (for tests); the cohort
    rules do not change. The budget counts the credits of every earlier run (from the
    classified rows). Outputs are rewritten even if the run is interrupted.
    """
    weeks = [week for week in WEEKS if week in set(weeks)]
    excluded = excluded_pools() if excluded is None else excluded
    population_dir = out_dir / "population"
    population = ensure_population(signatures_path, population_dir)
    classified_path = out_dir / "classified.jsonl"
    rows, _ = read_classified(classified_path)
    records = final_records(rows)
    spent = sum(int(row.get("credits") or 0) for row in rows)
    summary = {
        "new_classifications": 0,
        "errors_this_run": 0,
        "budget_exhausted": False,
        "stopped_by_max_signatures": False,
        "credits_this_run": 0,
    }
    try:
        with _open_append(classified_path) as handle:
            for week in weeks:
                order = shuffled(load_week(population_dir, week), week)
                walk = _Walk(excluded)
                errored: set[str] = set()
                for position, signature in enumerate(order):
                    if walk.done(target, cap):
                        break
                    record = records.get(signature)
                    if record is None or record["kind"] == "error":
                        if signature in errored:
                            continue
                        if (
                            max_signatures is not None
                            and summary["new_classifications"] >= max_signatures
                        ):
                            summary["stopped_by_max_signatures"] = True
                            raise _Stop
                        if spent + CREDITS_PER_SIGNATURE_MAX > budget:
                            summary["budget_exhausted"] = True
                            log.warning(
                                "cohort credit budget reached",
                                extra={"spent": spent, "budget": budget},
                            )
                            raise _Stop
                        record = classify_signature(rpc, signature)
                        record.update({"week": week, "position": position})
                        handle.write(json.dumps(record, sort_keys=True) + "\n")
                        handle.flush()
                        os.fsync(handle.fileno())
                        spent += record["credits"]
                        summary["credits_this_run"] += record["credits"]
                        summary["new_classifications"] += 1
                        if record["kind"] == "error":
                            summary["errors_this_run"] += 1
                            errored.add(signature)
                            log.warning(
                                "classification failed",
                                extra={"signature": signature, "error": record["error"]},
                            )
                            continue
                        records[signature] = record
                    walk.add(signature, record)
                log.info(
                    "week walked",
                    extra={
                        "week": week,
                        "classified": walk.classified,
                        "standard": len(walk.pools),
                    },
                )
    except _Stop:
        pass
    finally:
        write_outputs(
            out_dir,
            population,
            records,
            rows_path=classified_path,
            excluded=excluded,
            target=target,
            cap=cap,
            budget=budget,
            budget_exhausted=summary["budget_exhausted"],
        )
    return summary


class _Stop(Exception):
    """Internal: end the run early (budget or ``max_signatures``)."""


def write_outputs(
    out_dir: Path,
    population: Mapping[str, Any],
    records: Mapping[str, Mapping[str, Any]],
    *,
    rows_path: Path,
    excluded: set[str] | frozenset[str],
    target: int,
    cap: int,
    budget: int,
    budget_exhausted: bool,
) -> None:
    """Rewrite ``cohort.json`` (deterministic) and ``manifest.json``."""
    population_dir = out_dir / "population"
    slot_index = SlotIndex.load(population_dir)
    weeks_doc: dict[str, Any] = {}
    for week in WEEKS:
        start, end = week_bounds(week)
        selection = select_week(
            shuffled(load_week(population_dir, week), week),
            records,
            excluded=excluded,
            target=target,
            cap=cap,
        )
        for pool in selection["pools"]:
            pool["window_end_slot_lower_bound"] = slot_index.last_slot_at_or_before(
                pool["block_time"] + WINDOW_SECONDS
            )
        weeks_doc[week] = {
            "start_utc": _iso(start),
            "end_utc": _iso(end),
            "population": population["per_week"][week],
            **selection,
        }
    document = {
        "seed": SEED,
        "target_per_week": target,
        "max_signatures_per_week": cap,
        "part_a_per_week": PART_A_PER_WEEK,
        "window_seconds": WINDOW_SECONDS,
        "signatures_sha256": population["sha256"],
        "weeks": weeks_doc,
    }
    _write_atomic(out_dir / "cohort.json", json.dumps(document, indent=1, sort_keys=True) + "\n")

    rows, corrupt = read_classified(rows_path)
    spent = sum(int(row.get("credits") or 0) for row in rows)
    per_week: dict[str, Any] = {}
    finals = final_records(rows)
    for week in WEEKS:
        mine = [r for r in finals.values() if r.get("week") == week]
        classes = Counter(_class_label(r) for r in mine)
        mismatched = sum(
            1 for r in mine if r.get("block_time") is not None and iso_week(r["block_time"]) != week
        )
        per_week[week] = {
            "classified_rows": len(mine),
            "classes": dict(sorted(classes.items())),
            "status": weeks_doc[week]["status"],
            "standard_selected": weeks_doc[week]["standard"],
            "block_time_outside_week": mismatched,
        }
    manifest = {
        "seed": SEED,
        "rule": f"random.Random(f'{SEED}:{{week}}').shuffle(sorted(signatures))",
        "signatures": {
            key: population[key]
            for key in (
                "source",
                "sha256",
                "rows",
                "bytes",
                "ok_rows",
                "ok_rows_in_weeks",
                "duplicate_ok_rows_in_weeks",
            )
        },
        "weeks": per_week,
        "credits_spent": spent,
        "budget": budget,
        "budget_exhausted": budget_exhausted,
        "classification_attempts": len(rows),
        "unreadable_lines": corrupt,
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    _write_atomic(out_dir / "manifest.json", json.dumps(manifest, indent=1) + "\n")


def _class_label(record: Mapping[str, Any]) -> str:
    if record["kind"] != "migration":
        return record["kind"]
    return "migration_standard" if record.get("standard") else "migration_nonstandard"


def _iso(timestamp: int) -> str:
    return datetime.fromtimestamp(timestamp, tz=UTC).isoformat()


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    from cryptolab.logging_setup import configure_logging
    from cryptolab.solana.chain.rpc import HeliusRpc

    parser = argparse.ArgumentParser(
        prog="python -m cryptolab.solana.study.cohort", description=__doc__.splitlines()[0]
    )
    parser.add_argument(
        "--weeks",
        nargs="+",
        default=list(WEEKS),
        choices=WEEKS,
        metavar="WEEK",
        help="ISO weeks, e.g. 2026-W22 (default: all)",
    )
    parser.add_argument(
        "--max-signatures",
        type=int,
        default=None,
        help="new classifications in this run (for tests)",
    )
    parser.add_argument("--budget", type=int, default=BUDGET_CREDITS)
    args = parser.parse_args(argv)

    config = load_config()
    data_root = config.paths.data_root
    rpc = HeliusRpc()
    stamp = datetime.now(UTC).strftime("%Y%m%d")
    configure_logging(
        config.logging.level,
        log_file=data_root / config.logging.directory / f"puerta_a_cohort_{stamp}.jsonl",
        secrets=rpc.secret_values(),
    )
    summary = run_cohort(
        rpc,
        signatures_path=data_root / DEFAULT_SIGNATURES,
        out_dir=data_root / "puerta_a" / "cohort",
        weeks=args.weeks,
        max_signatures=args.max_signatures,
        budget=args.budget,
    )
    log.info(
        "cohort run finished",
        extra={**summary, "calls": dict(rpc.calls), "rate_limited": rpc.rate_limited},
    )
    if summary["budget_exhausted"]:
        print("STOPPED: the cohort credit budget is exhausted", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
