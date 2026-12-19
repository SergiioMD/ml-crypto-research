"""Stages of the Gate A analysis and their locks.

``validate`` (counts and schemas, writes nothing) -> ``freeze`` -> ``descriptive``,
``h1-discovery`` -> ``h1-confirmation``, ``h2`` -> ``report``.

* ``freeze`` writes ``freeze.json`` (git commit of a clean tree, SHA256 of the code, the
  pre-registration, ``cohort.json`` and every data file, seed, trial registry check) and
  refuses a non-empty ``--out``.
* Every later stage checks that the code and the data files it reads still have their
  frozen hashes, refuses to overwrite any of its outputs and needs its predecessors.
* ``h1-discovery`` picks its pools from the frozen file list filtered by week *before*
  opening anything: no file of a pool of 2026-W36..W44 is opened.
* ``h1-confirmation`` needs ``h1_selection.json`` and computes only the chosen combination.

All study-data access goes through :class:`Reader` (tests replace it with a spy).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import subprocess
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from cryptolab.solana.execution.fees import FeeSchedule
from cryptolab.solana.study.analysis import descriptive, h1, h2, stats
from cryptolab.solana.study.candles import SCHEMA as CANDLE_SCHEMA
from cryptolab.solana.study.cohort import WEEKS
from cryptolab.solana.study.swaps import ROW_SCHEMA
from cryptolab.trials import RegistryCorrupted, TrialRegistry

PREREG = Path("reports") / "03_solana_preregistered" / "preregistration.txt"
REGISTRY = Path("reports") / "trials_registry.jsonl"
FEE_SNAPSHOT = Path("config") / "pumpswap_fee_schedule.json"
REQUIRED_TRIALS = (
    "puerta_a_h1_confirmacion",
    "puerta_a_h2a_suelo_quieto",
    "puerta_a_h2b_reanimacion",
)
COHORT = "cohort/cohort.json"
MANIFEST = "cohort/manifest.json"
CANDLE_COLUMNS = ["kind", "ts", "high", "low", "close"]
STAGES = ("validate", "freeze", "descriptive", "h1-discovery", "h1-confirmation", "h2", "report")
OUTPUTS = {
    "freeze": ("freeze.json",),
    "descriptive": ("descriptive.json", "descriptive_floor_by_week.csv"),
    "h1-discovery": (
        "h1_discovery.json",
        "h1_discovery_table.csv",
        "h1_selection.json",
        "h1_discovery_operations.parquet",
    ),
    "h1-confirmation": (
        "h1_confirmation.json",
        "h1_confirmation_by_week.csv",
        "h1_confirmation_operations.parquet",
    ),
    "h2": ("h2.json", "h2_summary.csv", "h2_tickets.parquet"),
    "report": ("REPORT.md",),
}
NEEDS = {
    "descriptive": ("freeze.json",),
    "h1-discovery": ("freeze.json",),
    "h1-confirmation": ("freeze.json", "h1_selection.json"),
    "h2": ("freeze.json",),
    "report": (
        "freeze.json",
        "descriptive.json",
        "h1_discovery.json",
        "h1_selection.json",
        "h1_confirmation.json",
        "h2.json",
    ),
}

GitState = Callable[[Path], tuple[str, bool]]


class StageError(RuntimeError):
    """A stage refused to run (lock, changed hash, existing output, missing input)."""


@dataclass(frozen=True)
class Layout:
    repo_root: Path
    data_dir: Path  # <data_root>/puerta_a
    out: Path


class Reader:
    """Every read of a study data file (paths relative to ``data_dir``, POSIX style)."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)

    def touch(self, relative: str) -> None:
        """Hook called before any file is opened (a spy records it)."""

    def path(self, relative: str) -> Path:
        return self.data_dir / relative

    def exists(self, relative: str) -> bool:
        return self.path(relative).is_file()

    def read_bytes(self, relative: str) -> bytes:
        self.touch(relative)
        return self.path(relative).read_bytes()

    def read_json(self, relative: str) -> Any:
        return json.loads(self.read_bytes(relative).decode("utf-8"))

    def read_parquet(self, relative: str, columns: Sequence[str] | None = None) -> pa.Table:
        self.touch(relative)
        return pq.read_table(self.path(relative), columns=list(columns) if columns else None)

    def read_schema(self, relative: str) -> pa.Schema:
        self.touch(relative)
        return pq.read_schema(self.path(relative))

    def sha256(self, relative: str) -> tuple[str, int]:
        data = self.read_bytes(relative)
        return hashlib.sha256(data).hexdigest(), len(data)


def git_state(repo_root: Path) -> tuple[str, bool]:
    """(HEAD commit, whether the working tree has any change or untracked file)."""

    def run(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo_root), *args], check=True, capture_output=True, text=True
        ).stdout

    return run("rev-parse", "HEAD").strip(), bool(run("status", "--porcelain").strip())


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_hashes(repo_root: Path) -> dict[str, str]:
    """SHA256 of every ``src/cryptolab/**/*.py`` and of the fee snapshot."""
    files = sorted((repo_root / "src" / "cryptolab").rglob("*.py"))
    if (repo_root / FEE_SNAPSHOT).is_file():
        files.append(repo_root / FEE_SNAPSHOT)
    return {path.relative_to(repo_root).as_posix(): _sha_file(path) for path in files}


# --------------------------------------------------------------------------- outputs


def _ensure_new(layout: Layout, stage: str) -> None:
    existing = [name for name in OUTPUTS[stage] if (layout.out / name).exists()]
    if existing:
        raise StageError(f"{stage}: refusing to overwrite {', '.join(existing)}")


def _write_new(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as handle:
            handle.write(data)
    except FileExistsError:
        raise StageError(f"refusing to overwrite {path.name}") from None


def _json_default(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"not serialisable: {type(value).__name__}")


def _clean(value: Any) -> Any:
    """NaN becomes None so the JSON stays standard."""
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        return _clean(value.item())
    return value


def _write_json(path: Path, value: Any) -> None:
    text = (
        json.dumps(
            _clean(value),
            indent=1,
            ensure_ascii=False,
            sort_keys=False,
            default=_json_default,
            allow_nan=False,
        )
        + "\n"
    )
    _write_new(path, text.encode("utf-8"))


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> None:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer, fieldnames=list(columns), lineterminator="\n", extrasaction="ignore"
    )
    writer.writeheader()
    for row in rows:
        writer.writerow({key: _clean(row.get(key)) for key in columns})
    _write_new(path, buffer.getvalue().encode("utf-8"))


def _write_parquet(path: Path, frame: pd.DataFrame) -> None:
    sink = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), sink)
    _write_new(path, sink.getvalue().to_pybytes())


def _read_out(layout: Layout, name: str) -> Any:
    return json.loads((layout.out / name).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- freeze


DEVIATIONS_HEADING = b"\n## Deviations\n"
NO_DEVIATIONS = b"\n(None.)\n"


def approved_prereg_sha(text: bytes) -> str:
    """SHA256 of the pre-registration as approved: its deviations section still empty.

    The trials record the hash of the approved text. Deviations are appended afterwards to
    the last section and nowhere else, so the approved text is the file up to that heading
    followed by the empty marker. A file without the heading is hashed whole.
    """
    head, heading, _ = text.partition(DEVIATIONS_HEADING)
    if not heading:
        return hashlib.sha256(text).hexdigest()
    return hashlib.sha256(head + heading + NO_DEVIATIONS).hexdigest()


def _registry_check(repo_root: Path, prereg_sha: str) -> dict[str, str]:
    """The registry chain is intact and the three trials name this pre-registration.

    ``prereg_sha`` is the hash of the approved text (see :func:`approved_prereg_sha`).
    """
    registry = TrialRegistry(repo_root / REGISTRY)
    try:
        records = registry.records()
    except RegistryCorrupted as error:
        raise StageError(f"corrupt trial registry: {error}") from None
    by_id = {record["trial_id"]: record for record in records}
    missing = [trial for trial in REQUIRED_TRIALS if trial not in by_id]
    if missing:
        raise StageError(f"missing registered trial {', '.join(missing)}")
    for trial in REQUIRED_TRIALS:
        if by_id[trial]["config"].get("prereg_sha256") != prereg_sha:
            raise StageError(f"trial {trial} records a different pre-registration")
    return {trial: by_id[trial]["record_sha256"] for trial in REQUIRED_TRIALS}


def _data_inventory(reader: Reader) -> list[dict[str, Any]]:
    """Every data file the analysis may read, with pool, week and part."""
    cohort = reader.read_json(COHORT)
    items: list[dict[str, Any]] = [
        {"path": COHORT, "part": "cohort"},
        {"path": MANIFEST, "part": "cohort"},
    ]
    for week in sorted(cohort["weeks"]):
        for entry in cohort["weeks"][week]["pools"]:
            pool = entry["pool"]
            if entry.get("part_a"):
                pair = [f"swaps/{pool}.parquet", f"swaps/{pool}.meta.json"]
                if all(reader.exists(path) for path in pair):
                    items += [
                        {"path": path, "part": "swaps", "pool": pool, "week": week} for path in pair
                    ]
            for path in (f"candles/{pool}.parquet", f"candles/{pool}.meta.json"):
                if reader.exists(path):
                    items.append({"path": path, "part": "candles", "pool": pool, "week": week})
    for item in items:
        item["sha256"], item["bytes"] = reader.sha256(item["path"])
    return sorted(items, key=lambda item: item["path"])


def stage_freeze(layout: Layout, reader: Reader, git: GitState) -> dict[str, Any]:
    if layout.out.exists() and any(layout.out.iterdir()):
        raise StageError(f"--out is not empty: {layout.out}")
    commit, dirty = git(layout.repo_root)
    if dirty:
        raise StageError("the git tree is not clean: commit or discard the changes")
    prereg_sha = _sha_file(layout.repo_root / PREREG)
    approved_sha = approved_prereg_sha((layout.repo_root / PREREG).read_bytes())
    trials = _registry_check(layout.repo_root, approved_sha)
    files = _data_inventory(reader)
    freeze = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": commit,
        "seed": stats.SEED,
        "prereg": PREREG.as_posix(),
        "prereg_sha256": prereg_sha,
        "prereg_approved_sha256": approved_sha,
        "cohort_sha256": next(item["sha256"] for item in files if item["path"] == COHORT),
        "code_hashes": code_hashes(layout.repo_root),
        "trials": trials,
        "parameters": {
            "h1_size_lamports": stats.H1_SIZE,
            "h2_size_lamports": stats.H2_SIZE,
            "discovery_weeks": list(stats.DISCOVERY_WEEKS),
            "confirmation_weeks": list(stats.CONFIRMATION_WEEKS),
            "ages_min": list(stats.AGES),
            "horizons_min": list(stats.HORIZONS),
            "rules": list(stats.RULES),
            "bootstrap_resamples": stats.BOOTSTRAP_RESAMPLES,
        },
        "data_dir": str(layout.data_dir),
        "data_files": files,
        "data_counts": {
            part: sum(1 for item in files if item["part"] == part)
            for part in ("cohort", "swaps", "candles")
        },
    }
    layout.out.mkdir(parents=True, exist_ok=True)
    _write_json(layout.out / "freeze.json", freeze)
    return {"freeze": str(layout.out / "freeze.json"), "files": len(files), "commit": commit}


# --------------------------------------------------------------------------- checks


def _load_freeze(layout: Layout) -> dict[str, Any]:
    path = layout.out / "freeze.json"
    if not path.is_file():
        raise StageError("freeze.json is missing: run the freeze stage first")
    return json.loads(path.read_text(encoding="utf-8"))


def _check_code(layout: Layout, freeze: Mapping[str, Any]) -> None:
    current = code_hashes(layout.repo_root)
    recorded = freeze["code_hashes"]
    changed = sorted(
        name for name in set(recorded) | set(current) if recorded.get(name) != current.get(name)
    )
    if changed:
        raise StageError(f"code changed after freeze: {', '.join(changed[:10])}")
    if _sha_file(layout.repo_root / PREREG) != freeze["prereg_sha256"]:
        raise StageError("the pre-registration changed after freeze")


def _check_files(reader: Reader, items: Iterable[Mapping[str, Any]]) -> None:
    changed = []
    for item in items:
        try:
            digest, size = reader.sha256(item["path"])
        except OSError:
            digest, size = None, None
        if digest != item["sha256"] or size != item["bytes"]:
            changed.append(item["path"])
    if changed:
        raise StageError(f"data changed after freeze: {', '.join(changed[:10])}")


def _prepare(
    stage: str, layout: Layout, reader: Reader, parts: Sequence[str], weeks: Sequence[str]
) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    """Locks of a computing stage; returns the freeze and ``{part: {pool: paths}}``.

    The file list comes from ``freeze.json`` and is filtered by week before any file is
    opened; only the cohort files and the selected files are hashed and read.
    """
    for name in NEEDS[stage]:
        if not (layout.out / name).is_file():
            raise StageError(f"{stage}: missing {name}")
    _ensure_new(layout, stage)
    freeze = _load_freeze(layout)
    _check_code(layout, freeze)
    wanted = set(weeks)
    selected = [
        item
        for item in freeze["data_files"]
        if item["part"] == "cohort" or (item["part"] in parts and item.get("week") in wanted)
    ]
    _check_files(reader, selected)
    files: dict[str, dict[str, dict[str, str]]] = {part: {} for part in parts}
    for item in selected:
        if item["part"] in parts:
            kind = "meta" if item["path"].endswith(".meta.json") else "parquet"
            files[item["part"]].setdefault(item["pool"], {})[kind] = item["path"]
    return freeze, files


def _cohort_entries(reader: Reader, weeks: Sequence[str]) -> list[tuple[str, dict[str, Any]]]:
    cohort = reader.read_json(COHORT)
    return [
        (week, entry)
        for week in weeks
        if week in cohort["weeks"]
        for entry in cohort["weeks"][week]["pools"]
    ]


def population_weights(reader: Reader) -> dict[str, float]:
    """Week weight = correct signatures of the week x measured standard fraction."""
    cohort = reader.read_json(COHORT)
    manifest = reader.read_json(MANIFEST)
    weights: dict[str, float] = {}
    for week in WEEKS:
        population = (cohort["weeks"].get(week) or {}).get("population")
        classes = ((manifest.get("weeks") or {}).get(week) or {}).get("classes") or {}
        classified = sum(int(v) for k, v in classes.items() if k != "error")
        if population is None or not classified:
            continue
        weights[week] = float(population) * int(classes.get("migration_standard", 0)) / classified
    return weights


def _load_part_a(
    reader: Reader, week: str, entry: Mapping[str, Any], paths: Mapping[str, str]
) -> h1.PartAPool:
    meta = reader.read_json(paths["meta"])
    table = reader.read_parquet(paths["parquet"], columns=h1.SWAP_COLUMNS)
    return h1.prepare_pool(meta, table, week=week, cashback=bool(entry.get("is_cashback_coin")))


# --------------------------------------------------------------------------- H1


def _run_h1(
    reader: Reader,
    files: Mapping[str, Mapping[str, str]],
    weeks: Sequence[str],
    schedule: FeeSchedule,
    combos: Sequence[tuple[int, int, str]],
    thresholds: Mapping[int, float | None] | None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    ops: list[dict[str, Any]] = []
    feats: list[dict[str, Any]] = []
    counts = {"pools_in_cohort_part_a": 0, "pools_with_files": 0, "pools_failed": 0, "failures": {}}
    for week, entry in _cohort_entries(reader, weeks):
        if not entry.get("part_a"):
            continue
        counts["pools_in_cohort_part_a"] += 1
        paths = files.get(entry["pool"])
        if not paths or set(paths) != {"meta", "parquet"}:
            continue
        counts["pools_with_files"] += 1
        try:
            pool = _load_part_a(reader, week, entry, paths)
        except (ValueError, KeyError) as error:
            counts["pools_failed"] += 1
            counts["failures"][entry["pool"]] = f"{type(error).__name__}: {error}"
            continue
        pool_ops, pool_feats = h1.pool_operations(
            pool, schedule, combos=combos, thresholds=thresholds
        )
        ops += pool_ops
        feats += pool_feats
    return h1.operations_frame(ops), pd.DataFrame(feats), counts


def _age_counts(feats: pd.DataFrame) -> dict[str, dict[str, int]]:
    out = {}
    for age in stats.AGES:
        sub = feats[feats["age_min"] == age] if len(feats) else feats
        out[str(age)] = {
            "pools": int(len(sub)),
            "known_state": int(sub["known"].sum()) if len(sub) else 0,
            "operable": int(sub["operable"].sum()) if len(sub) else 0,
        }
    return out


TABLE_COLUMNS = (
    "age_min",
    "horizon_min",
    "rule",
    "candidates",
    "executed",
    "execution_rate",
    "not_entered",
    "unknown",
    "unsold",
    "sale_capped",
    "mean",
    "median",
    "p5",
    "p25",
    "p75",
    "p95",
    "prob_below_minus_half",
    "bootstrap_p5",
    "bootstrap_p95",
    "mean_without_top3",
    "weighted_mean",
    "n_stress",
    "mean_stress",
    "n_flow_preserving",
    "mean_flow_preserving",
    "n_without_cashback",
    "mean_without_cashback",
    "n_cashback_only",
    "mean_cashback_only",
)


def _cell(
    frame: pd.DataFrame,
    combo: tuple[int, int, str],
    weeks: Sequence[str],
    prefix: str,
    weights: Mapping[str, float],
) -> dict[str, Any]:
    age, horizon, rule = combo
    sub = (
        frame[
            (frame["age_min"] == age) & (frame["horizon_min"] == horizon) & (frame["rule"] == rule)
        ]
        if len(frame)
        else frame
    )
    metrics = h1.cell_metrics(sub, weeks, f"{prefix}|{age}|{horizon}|{rule}", weights)
    return {"age_min": age, "horizon_min": horizon, "rule": rule, **metrics}


def stage_h1_discovery(layout: Layout, reader: Reader) -> dict[str, Any]:
    freeze, files = _prepare("h1-discovery", layout, reader, ("swaps",), stats.DISCOVERY_WEEKS)
    schedule = FeeSchedule.load_snapshot()
    weights = population_weights(reader)
    ops, feats, counts = _run_h1(
        reader, files["swaps"], stats.DISCOVERY_WEEKS, schedule, stats.COMBINATIONS, None
    )
    thresholds = h1.r3_thresholds(feats)
    ops = h1.gate_r3(ops, thresholds)
    rows = [
        _cell(ops, combo, stats.DISCOVERY_WEEKS, "h1-discovery", weights)
        for combo in stats.COMBINATIONS
    ]
    chosen = stats.select_combination(rows)
    selection = {
        "selected": (
            {
                key: chosen[key]
                for key in ("age_min", "horizon_min", "rule", "executed", "bootstrap_p5")
            }
            if chosen
            else None
        ),
        "reason": None
        if chosen
        else f"no combination reaches {stats.MIN_EXECUTED_DISCOVERY} executed trades",
        "minimum_executed": stats.MIN_EXECUTED_DISCOVERY,
        "criterion": "highest 5th percentile of the week-block bootstrap (2,000 resamples)",
        "r3_thresholds": {str(age): value for age, value in thresholds.items()},
        "freeze_git_commit": freeze["git_commit"],
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    document = {
        "weeks": list(stats.DISCOVERY_WEEKS),
        "counts": counts,
        "by_age": _age_counts(feats),
        "r3_thresholds": selection["r3_thresholds"],
        "population_weights": weights,
        "table": rows,
    }
    _write_json(layout.out / "h1_discovery.json", document)
    _write_csv(layout.out / "h1_discovery_table.csv", rows, TABLE_COLUMNS)
    _write_parquet(layout.out / "h1_discovery_operations.parquet", ops)
    _write_json(layout.out / "h1_selection.json", selection)
    return {"selected": selection["selected"], "operations": int(len(ops))}


def stage_h1_confirmation(layout: Layout, reader: Reader) -> dict[str, Any]:
    for name in NEEDS["h1-confirmation"]:
        if not (layout.out / name).is_file():
            raise StageError(f"h1-confirmation: missing {name}")
    selection = _read_out(layout, "h1_selection.json")
    chosen = selection.get("selected")
    if chosen is None:
        _ensure_new(layout, "h1-confirmation")
        freeze = _load_freeze(layout)
        _check_code(layout, freeze)
        document = {
            "selected": None,
            "decision": "not_evaluable",
            "reason": selection.get("reason"),
            "weeks": list(stats.CONFIRMATION_WEEKS),
        }
        _write_json(layout.out / "h1_confirmation.json", document)
        _write_csv(layout.out / "h1_confirmation_by_week.csv", [], ("week", "n", "mean"))
        _write_parquet(layout.out / "h1_confirmation_operations.parquet", h1.operations_frame([]))
        return {"decision": "not_evaluable"}
    _, files = _prepare("h1-confirmation", layout, reader, ("swaps",), stats.CONFIRMATION_WEEKS)
    combo = (int(chosen["age_min"]), int(chosen["horizon_min"]), str(chosen["rule"]))
    thresholds = {int(age): value for age, value in selection["r3_thresholds"].items()}
    schedule = FeeSchedule.load_snapshot()
    weights = population_weights(reader)
    ops, feats, counts = _run_h1(
        reader, files["swaps"], stats.CONFIRMATION_WEEKS, schedule, [combo], thresholds
    )
    cell = _cell(ops, combo, stats.CONFIRMATION_WEEKS, "h1-confirmation", weights)
    decision = stats.h1_decision(selected=True, executed=cell["executed"], mean=cell["mean"])
    document = {
        "selected": chosen,
        "r3_thresholds": selection["r3_thresholds"],
        "weeks": list(stats.CONFIRMATION_WEEKS),
        "counts": counts,
        "by_age": _age_counts(feats),
        "metrics": cell,
        "decision": decision,
        "decision_rule": {
            "continue": "> 0",
            "reduced_scope": "[-0.025, 0]",
            "abandon": "< -0.025",
            "inconclusive": "< 40 ejecutadas",
        },
    }
    _write_json(layout.out / "h1_confirmation.json", document)
    _write_csv(
        layout.out / "h1_confirmation_by_week.csv",
        [{"week": week, **value} for week, value in cell["mean_by_week"].items()],
        ("week", "n", "mean"),
    )
    _write_parquet(layout.out / "h1_confirmation_operations.parquet", ops)
    return {"decision": decision, "executed": cell["executed"]}


# --------------------------------------------------------------------------- H2


def _candles(
    reader: Reader, paths: Mapping[str, str] | None
) -> tuple[pd.DataFrame | None, dict[str, Any] | None]:
    if not paths:
        return None, None
    meta = reader.read_json(paths["meta"]) if "meta" in paths else None
    frame = (
        reader.read_parquet(paths["parquet"], columns=CANDLE_COLUMNS).to_pandas()
        if "parquet" in paths
        else None
    )
    return frame, meta


def stage_h2(layout: Layout, reader: Reader) -> dict[str, Any]:
    _, files = _prepare("h2", layout, reader, ("candles",), WEEKS)
    schedule = FeeSchedule.load_snapshot()
    tickets: list[dict[str, Any]] = []
    for week, entry in _cohort_entries(reader, WEEKS):
        frame, meta = _candles(reader, files["candles"].get(entry["pool"]))
        tickets += h2.pool_tickets(entry, week, frame, meta, schedule)
    frame = pd.DataFrame(tickets, columns=list(h2.TICKET_COLUMNS))
    variants = {
        variant: h2.variant_metrics(frame[frame["variant"] == variant], WEEKS, variant)
        for variant in h2.VARIANTS
    }
    document = {
        "weeks": list(WEEKS),
        "pools": int(frame["pool"].nunique()) if len(frame) else 0,
        "variants": variants,
        "decision_rule": "pass if mean > 0, bootstrap p2.5 > -0.01 and mean without the top 1% > 0",
    }
    _write_json(layout.out / "h2.json", document)
    summary_columns = (
        "variant",
        "tickets",
        "censored",
        "mean",
        "median",
        "p5",
        "p25",
        "p75",
        "p95",
        "bootstrap_p2_5",
        "bootstrap_p97_5",
        "mean_without_top_1pct",
        "target_fraction",
        "capital_days_per_ticket",
        "sale_impossible",
        "sale_capped",
        "simultaneous_tickets_2_65_sol",
        "tickets_per_day_2_65_sol",
        "n_stress",
        "mean_stress",
        "n_flow_preserving",
        "mean_flow_preserving",
        "decision",
    )
    _write_csv(
        layout.out / "h2_summary.csv",
        [{"variant": v, **m} for v, m in variants.items()],
        summary_columns,
    )
    for column in ("lamports_out", "lamports_in", "entry_time", "exit_time"):
        frame[column] = frame[column].astype("Int64")
    _write_parquet(layout.out / "h2_tickets.parquet", frame)
    return {variant: m["decision"] for variant, m in variants.items()}


# --------------------------------------------------------------------------- descriptive


def stage_descriptive(layout: Layout, reader: Reader) -> dict[str, Any]:
    _, files = _prepare("descriptive", layout, reader, ("candles", "swaps"), WEEKS)
    entries = _cohort_entries(reader, WEEKS)
    candle_records = []
    for week, entry in entries:
        frame, meta = _candles(reader, files["candles"].get(entry["pool"]))
        record = descriptive.candle_pool_summary(entry, frame, meta)
        record["week"] = week
        candle_records.append(record)
    part_a_records = []
    failures: dict[str, str] = {}
    for week, entry in entries:
        paths = files["swaps"].get(entry["pool"])
        if not entry.get("part_a") or not paths or set(paths) != {"meta", "parquet"}:
            continue
        try:
            pool = _load_part_a(reader, week, entry, paths)
            meta = reader.read_json(paths["meta"])
        except (ValueError, KeyError) as error:
            failures[entry["pool"]] = f"{type(error).__name__}: {error}"
            continue
        frame, _ = _candles(reader, files["candles"].get(entry["pool"]))
        t0 = int(meta["migration"].get("block_time") or entry["block_time"])
        record = descriptive.part_a_pool_summary(pool, meta, frame, t0)
        record["week"] = week
        part_a_records.append(record)
    candles_all = descriptive.aggregate_candles(candle_records, WEEKS)
    document = {
        "weeks": list(WEEKS),
        "candles": candles_all,
        "candles_without_cashback": descriptive.aggregate_candles(
            [r for r in candle_records if not r["cashback"]], WEEKS
        )["total"],
        "candles_cashback_only": descriptive.aggregate_candles(
            [r for r in candle_records if r["cashback"]], WEEKS
        )["total"],
        "part_a": descriptive.aggregate_part_a(part_a_records, WEEKS),
        "part_a_failures": failures,
    }
    _write_json(layout.out / "descriptive.json", document)
    rows = []
    for week in [*WEEKS, "total"]:
        block = candles_all["total"] if week == "total" else candles_all["by_week"][week]
        row = {"week": week, "pools": block["pools"], "usable": block["usable"]}
        for label in descriptive.HORIZONS_S:
            row[f"floor_{label}"] = block["at_floor"][label]["fraction"]
            row[f"censored_{label}"] = block["at_floor"][label]["censored"]
        rows.append(row)
    columns = ["week", "pools", "usable"] + [
        f"{p}_{label}" for label in descriptive.HORIZONS_S for p in ("floor", "censored")
    ]
    _write_csv(layout.out / "descriptive_floor_by_week.csv", rows, columns)
    return {"pools": len(candle_records), "part_a_pools": len(part_a_records)}


# --------------------------------------------------------------------------- validate


SWAP_META_KEYS = (
    "pool",
    "migration",
    "window",
    "window_complete",
    "coverage_end_slot",
    "actions",
    "counts",
)
CANDLE_META_KEYS = ("pool", "t0", "observed_until", "status")


def stage_validate(layout: Layout, reader: Reader) -> dict[str, Any]:
    """Counts and schemas only; writes nothing. Files may appear while it runs."""
    cohort = reader.read_json(COHORT)
    weeks = cohort.get("weeks") or {}
    result: dict[str, Any] = {
        "cohort": {
            "weeks": len(weeks),
            "pools": sum(len(w["pools"]) for w in weeks.values()),
            "part_a": sum(bool(e.get("part_a")) for w in weeks.values() for e in w["pools"]),
            "pools_by_week": {week: len(w["pools"]) for week, w in sorted(weeks.items())},
            "manifest": reader.exists(MANIFEST),
        }
    }
    part_a = {e["pool"]: week for week, w in weeks.items() for e in w["pools"] if e.get("part_a")}
    every = {e["pool"]: week for week, w in weeks.items() for e in w["pools"]}
    swap_names = set(ROW_SCHEMA.names)
    for part, pools, columns, meta_keys in (
        ("swaps", part_a, swap_names, SWAP_META_KEYS),
        ("candles", every, set(CANDLE_SCHEMA.names), CANDLE_META_KEYS),
    ):
        stats_: dict[str, Any] = {
            "parquet": 0,
            "meta": 0,
            "pairs": 0,
            "schema_errors": 0,
            "meta_errors": 0,
            "unreadable": 0,
            "by_week": {},
            "errors": [],
        }
        statuses: dict[str, int] = {}
        for pool, week in sorted(pools.items()):
            parquet, meta = f"{part}/{pool}.parquet", f"{part}/{pool}.meta.json"
            has_parquet, has_meta = reader.exists(parquet), reader.exists(meta)
            stats_["parquet"] += has_parquet
            stats_["meta"] += has_meta
            if has_parquet and has_meta:
                stats_["pairs"] += 1
                stats_["by_week"][week] = stats_["by_week"].get(week, 0) + 1
            try:
                if has_parquet:
                    names = set(reader.read_schema(parquet).names)
                    needed = set(h1.SWAP_COLUMNS) if part == "swaps" else set(CANDLE_COLUMNS)
                    if not needed <= names or (part == "candles" and names != columns):
                        stats_["schema_errors"] += 1
                        stats_["errors"].append(parquet)
                if has_meta:
                    document = reader.read_json(meta)
                    if not all(key in document for key in meta_keys):
                        if part == "candles" and document.get("status") == "error":
                            pass
                        else:
                            stats_["meta_errors"] += 1
                            stats_["errors"].append(meta)
                    if part == "swaps":
                        label = "complete" if document.get("window_complete") else "incomplete"
                        if not (document.get("window") or {}).get("window_end_slot_lower_bound"):
                            label += "_no_window_bound"
                    else:
                        label = f"{document.get('status')}/{document.get('minute_state')}"
                    statuses[label] = statuses.get(label, 0) + 1
            except (OSError, ValueError, pa.ArrowException):
                stats_["unreadable"] += 1  # e.g. being replaced by a running download
        stats_["statuses"] = dict(sorted(statuses.items()))
        stats_["errors"] = stats_["errors"][:20]
        result[part] = stats_
    result["note"] = "counts and schemas only; no result has been computed"
    return result


# --------------------------------------------------------------------------- dispatch


def stage_report(layout: Layout, reader: Reader) -> dict[str, Any]:
    from cryptolab.solana.study.analysis import report

    for name in NEEDS["report"]:
        if not (layout.out / name).is_file():
            raise StageError(f"report: missing {name}")
    _ensure_new(layout, "report")
    freeze = _load_freeze(layout)
    _check_code(layout, freeze)
    inputs = {name: _read_out(layout, name) for name in NEEDS["report"]}
    text = report.render(inputs)
    _write_new(layout.out / "REPORT.md", text.encode("utf-8"))
    return {"report": str(layout.out / "REPORT.md")}


def run_stage(
    stage: str, layout: Layout, *, reader: Reader | None = None, git: GitState | None = None
) -> dict[str, Any]:
    """Run one stage; raises :class:`StageError` when a lock refuses it."""
    reader = reader or Reader(layout.data_dir)
    if stage == "validate":
        return stage_validate(layout, reader)
    if stage == "freeze":
        return stage_freeze(layout, reader, git or git_state)
    runners = {
        "descriptive": stage_descriptive,
        "h1-discovery": stage_h1_discovery,
        "h1-confirmation": stage_h1_confirmation,
        "h2": stage_h2,
        "report": stage_report,
    }
    if stage not in runners:
        raise StageError(f"unknown stage {stage!r}")
    return runners[stage](layout, reader)
