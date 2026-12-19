"""Date split of the research data, enforced in code.

| Split | Weeks | Use |
| --- | --- | --- |
| ``exploration`` | 2026-W22 to 2026-W35 | anything may be tried |
| ``validation`` | 2026-W36 to 2026-W44 | only the few surviving ideas, unlocked explicitly |

A pool's week comes from the cohort index (``cohort.json``), which is read before any pool
file: a pool whose week is not in the requested split is never opened.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

SPLITS: dict[str, tuple[str, ...]] = {
    "exploration": tuple(f"2026-W{n}" for n in range(22, 36)),
    "validation": tuple(f"2026-W{n}" for n in range(36, 45)),
}
VALIDATION_FLAG = "--unlock-validation"


class SplitRefused(PermissionError):
    """The request would touch data outside the authorised split."""


def split_of_week(week: str | None) -> str | None:
    for name, weeks in SPLITS.items():
        if week in weeks:
            return name
    return None


def authorize(split: str, *, unlock_validation: bool) -> None:
    """Raise unless ``split`` exists and, for validation, it was explicitly unlocked."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if split == "validation" and not unlock_validation:
        raise SplitRefused(f"the validation split requires {VALIDATION_FLAG}")


def check_week(week: str | None, split: str) -> None:
    """Raise :class:`SplitRefused` unless ``week`` belongs to ``split``."""
    if split not in SPLITS or week not in SPLITS[split]:
        raise SplitRefused(f"week {week!r} is not in the {split} split")


def output_stem(split: str) -> str:
    """Base name of the panel files of ``split`` (each split writes its own files)."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    return f"panel_{split}"


def select_pools(cohort: Mapping[str, Any], split: str) -> Iterator[tuple[str, Mapping[str, Any]]]:
    """(week, cohort entry) of the part-A pools of ``split``, from the index only."""
    weeks = cohort.get("weeks") or {}
    for week in SPLITS[split]:
        for entry in (weeks.get(week) or {}).get("pools") or []:
            if entry.get("part_a"):
                yield week, entry
