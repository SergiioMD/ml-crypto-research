"""Panel of (pool, decision age) rows: causal variables ``x_`` and outcomes ``y_``.

    python -m cryptolab.solana.research.panel --split exploration --out <dir>

Writes ``<dir>/panel_<split>.parquet`` and ``<dir>/panel_<split>.json`` (counts, code
version and hashes, pool list). The split comes from the cohort index; a pool whose week is
not in the split is never opened, and the validation split needs
``--unlock-validation``. Pools are processed one at a time (memory).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from cryptolab.config import default_data_root
from cryptolab.solana.execution.amm import SwapError
from cryptolab.solana.execution.fees import FeeSchedule
from cryptolab.solana.research import features, outcomes, splits

VERSION = "panel_v1"
DEFAULT_SWAPS = default_data_root() / "puerta_a" / "swaps"
DEFAULT_COHORT = default_data_root() / "puerta_a" / "cohort" / "cohort.json"
DEFAULT_AGES = (1, 2, 3, 5, 10, 15, 20, 30, 45, 60, 90)
KEY_COLUMNS = ("pool", "week", "t_min", "qa_ok", "window_complete")
REPO = Path(__file__).resolve().parents[4]
HASHED = (
    "src/cryptolab/research/__init__.py",
    "src/cryptolab/research/splits.py",
    "src/cryptolab/research/features.py",
    "src/cryptolab/research/outcomes.py",
    "src/cryptolab/research/panel.py",
    "src/cryptolab/study/paths.py",
    "src/cryptolab/study/analysis/sale.py",
    "src/cryptolab/study/analysis/h1.py",
    "src/cryptolab/execution/amm.py",
    "src/cryptolab/execution/fees.py",
    "src/cryptolab/execution/costs.py",
    "src/cryptolab/execution/orders.py",
    "src/cryptolab/execution/sizing.py",
    "config/pumpswap_fee_schedule.json",
)

log = logging.getLogger("cryptolab.solana.research.panel")


def open_pool(swaps_dir: Path, pool: str, week: str, split: str) -> tuple[dict[str, Any], Any]:
    """Read a pool's meta and swaps, refusing any pool outside ``split`` before reading."""
    splits.check_week(week, split)
    meta = json.loads((Path(swaps_dir) / f"{pool}.meta.json").read_text(encoding="utf-8"))
    if meta.get("week") != week or meta.get("pool") != pool:
        raise splits.SplitRefused(
            f"{pool}: meta says {meta.get('pool')} {meta.get('week')}, the index says {week}"
        )
    path = Path(swaps_dir) / f"{pool}.parquet"
    names = set(pq.read_schema(path).names)
    table = pq.read_table(path, columns=[c for c in features.COLUMNS if c in names])
    return meta, table


def pool_rows(
    pool: features.PoolInput, ages: Sequence[int], schedule: FeeSchedule
) -> list[dict[str, Any]]:
    rows = []
    for age in ages:
        t_ms = age * features.MINUTE_MS
        row: dict[str, Any] = {
            "pool": pool.pool,
            "week": pool.week,
            "t_min": int(age),
            "qa_ok": bool(pool.meta.get("qa_ok")),
            "window_complete": bool(pool.meta.get("window_complete")),
        }
        row.update(features.features_at(pool, t_ms, schedule))
        row.update(outcomes.outcomes_at(pool, t_ms, schedule))
        rows.append(row)
    return rows


def code_record() -> dict[str, Any]:
    hashes = {}
    for name in HASHED:
        target = REPO / name
        hashes[name] = hashlib.sha256(target.read_bytes()).hexdigest() if target.is_file() else None
    record: dict[str, Any] = {"version": VERSION, "code_sha256": hashes}
    try:
        record["git_commit"] = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout
        record["git_dirty"] = bool(status.strip())
    except (OSError, subprocess.SubprocessError):
        record["git_commit"], record["git_dirty"] = None, None
    return record


def build(
    split: str,
    out: Path,
    swaps_dir: Path,
    cohort_path: Path,
    ages: Sequence[int],
    *,
    unlock_validation: bool,
) -> dict[str, Any]:
    splits.authorize(split, unlock_validation=unlock_validation)
    started = time.monotonic()
    cohort = json.loads(Path(cohort_path).read_text(encoding="utf-8"))
    schedule = FeeSchedule.load_snapshot()
    rows: list[dict[str, Any]] = []
    processed: list[str] = []
    missing: list[str] = []
    failures: dict[str, str] = {}
    selected = list(splits.select_pools(cohort, split))
    for index, (week, entry) in enumerate(selected):
        name = str(entry["pool"])
        if not (
            (swaps_dir / f"{name}.parquet").is_file()
            and (swaps_dir / f"{name}.meta.json").is_file()
        ):
            missing.append(name)
            continue
        try:
            meta, table = open_pool(swaps_dir, name, week, split)
            pool = features.pool_input(meta, table, week=week, entry=entry)
            del table
            rows += pool_rows(pool, ages, schedule)
            processed.append(name)
        except splits.SplitRefused:
            raise
        except (ValueError, KeyError, OSError, SwapError) as error:
            failures[name] = f"{type(error).__name__}: {error}"
        if (index + 1) % 25 == 0:
            log.info(
                "%d/%d pools, %d rows, %.0f s",
                index + 1,
                len(selected),
                len(rows),
                time.monotonic() - started,
            )
    columns = list(KEY_COLUMNS) + list(features.VARIABLES) + list(outcomes.OUTCOMES)
    frame = pd.DataFrame(rows, columns=columns)
    out.mkdir(parents=True, exist_ok=True)
    stem = splits.output_stem(split)
    frame.to_parquet(out / f"{stem}.parquet", index=False)
    summary = {
        "split": split,
        "weeks": list(splits.SPLITS[split]),
        "ages_min": list(ages),
        "horizons_min": list(outcomes.HORIZONS),
        "size_lamports": outcomes.SIZE_LAMPORTS,
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "elapsed_seconds": round(time.monotonic() - started, 1),
        "counts": {
            "pools_selected": len(selected),
            "pools_missing_files": len(missing),
            "pools_processed": len(processed),
            "pools_failed": len(failures),
            "rows": int(len(frame)),
            "variables": len(features.VARIABLES),
            "outcomes": len(outcomes.OUTCOMES),
            "rows_by_week": {
                str(k): int(v) for k, v in frame["week"].value_counts().sort_index().items()
            },
        },
        "pools": processed,
        "pools_missing_files": missing,
        "failures": failures,
        "fee_schedule_source": schedule.source,
        **code_record(),
    }
    (out / f"{stem}.json").write_text(
        json.dumps(summary, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    return summary


def parse_ages(text: str) -> tuple[int, ...]:
    ages = tuple(sorted({int(part) for part in text.split(",") if part.strip()}))
    if not ages or ages[0] <= 0:
        raise argparse.ArgumentTypeError("ages must be positive minutes")
    return ages


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m cryptolab.solana.research.panel", description=__doc__.splitlines()[0]
    )
    parser.add_argument("--split", required=True, choices=sorted(splits.SPLITS))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--swaps-dir", type=Path, default=DEFAULT_SWAPS)
    parser.add_argument("--cohort", type=Path, default=DEFAULT_COHORT)
    parser.add_argument(
        "--ages",
        type=parse_ages,
        default=DEFAULT_AGES,
        help="decision ages in minutes, comma separated",
    )
    parser.add_argument(
        splits.VALIDATION_FLAG,
        dest="unlock_validation",
        action="store_true",
        help="required for the validation split",
    )
    args = parser.parse_args(argv)
    try:
        splits.authorize(args.split, unlock_validation=args.unlock_validation)
    except splits.SplitRefused as error:
        parser.error(str(error))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stderr)
    summary = build(
        args.split,
        args.out,
        args.swaps_dir,
        args.cohort,
        args.ages,
        unlock_validation=args.unlock_validation,
    )
    counts = summary["counts"]
    print(
        f"{counts['rows']} rows, {counts['pools_processed']} pools, "
        f"{counts['variables']} variables, {summary['elapsed_seconds']} s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
