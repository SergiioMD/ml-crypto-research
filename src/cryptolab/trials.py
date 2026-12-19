"""Append-only registry of experiment trials.

Every hypothesis is registered, with a hash of its configuration, *before* its
validation results are computed. The registry enforces a budget of trials per
research line and validation period, because choosing the best of many
backtests inflates the result. Records are hash-chained so an edited or removed
earlier record is detected; truncating the tail is only detectable through
version control, so the file is committed after each registration.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

GENESIS = "0" * 64


class DuplicateTrial(ValueError):
    """The trial identifier is already registered."""


class TrialBudgetExceeded(RuntimeError):
    """The line has used all its trials for this validation period."""


class RegistryCorrupted(RuntimeError):
    """The registry file was edited, reordered or is not valid JSON lines."""


def canonical_sha256(value: Any) -> str:
    """SHA256 of the canonical JSON form of ``value`` (sorted keys, no whitespace)."""
    text = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class TrialRegistry:
    """JSON-lines registry at ``path`` with ``max_per_period`` trials per line and period."""

    def __init__(self, path: Path, max_per_period: int = 20) -> None:
        if max_per_period < 1:
            raise ValueError("max_per_period must be at least 1")
        self.path = Path(path)
        self.max_per_period = max_per_period

    def records(self) -> list[dict[str, Any]]:
        """Return all records after checking the hash chain."""
        if not self.path.exists():
            return []
        records: list[dict[str, Any]] = []
        previous = GENESIS
        for number, line in enumerate(self.path.read_text(encoding="utf-8").splitlines()):
            try:
                record = json.loads(line)
                body = {key: value for key, value in record.items() if key != "record_sha256"}
                valid = (
                    record["index"] == number
                    and record["prev_sha256"] == previous
                    and record["record_sha256"] == canonical_sha256(body)
                )
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                raise RegistryCorrupted(f"{self.path}: line {number + 1} is unreadable") from error
            if not valid:
                raise RegistryCorrupted(f"{self.path}: line {number + 1} breaks the hash chain")
            records.append(record)
            previous = record["record_sha256"]
        return records

    def verify(self) -> None:
        """Raise :class:`RegistryCorrupted` unless every record is intact and in order."""
        self.records()

    def count(self, line: str, validation_period: str) -> int:
        """Number of trials already registered for ``line`` in ``validation_period``."""
        return sum(
            record["line"] == line and record["validation_period"] == validation_period
            for record in self.records()
        )

    def register(
        self,
        *,
        line: str,
        trial_id: str,
        hypothesis: str,
        config: Mapping[str, Any],
        validation_period: str,
        data_sha256: str | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Append a trial and return its record. Nothing is written if it is rejected."""
        if not all(text.strip() for text in (line, trial_id, hypothesis, validation_period)):
            raise ValueError("line, trial_id, hypothesis and validation_period are required")
        moment = now or datetime.now(UTC)
        if moment.tzinfo is None:
            raise ValueError("now must be timezone-aware")
        records = self.records()
        if any(record["trial_id"] == trial_id for record in records):
            raise DuplicateTrial(trial_id)
        used = sum(
            record["line"] == line and record["validation_period"] == validation_period
            for record in records
        )
        if used >= self.max_per_period:
            raise TrialBudgetExceeded(
                f"{line} already has {used} trials for {validation_period}; "
                "a new validation period is required"
            )
        record: dict[str, Any] = {
            "index": len(records),
            "trial_id": trial_id,
            "line": line,
            "hypothesis": hypothesis.strip(),
            "validation_period": validation_period,
            "config": dict(config),
            "config_sha256": canonical_sha256(dict(config)),
            "data_sha256": data_sha256,
            "registered_at": moment.astimezone(UTC).isoformat(),
            "prev_sha256": records[-1]["record_sha256"] if records else GENESIS,
        }
        record["record_sha256"] = canonical_sha256(record)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return record
