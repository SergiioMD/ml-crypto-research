"""Check that code hashes recorded by past experiments still match the files on disk."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath


def _relative(recorded: str, repo_root: Path) -> PurePosixPath:
    """Map a recorded path to one relative to ``repo_root``.

    Reports written on another checkout may hold absolute paths; the longest
    trailing part of the path that exists under ``repo_root`` is used. If none
    exists, the last two components are kept so the caller can name the file.
    """
    parts = PurePosixPath(recorded.replace("\\", "/")).parts
    if not recorded.replace("\\", "/").startswith("/") and ":" not in parts[0]:
        return PurePosixPath(*parts)
    for start in range(1, len(parts)):
        candidate = PurePosixPath(*parts[start:])
        if (repo_root / candidate).is_file():
            return candidate
    return PurePosixPath(*parts[-2:])


def file_hashes(paths) -> dict[str, str]:
    """SHA256 of each file, keyed by its path relative to the repository root."""
    from cryptolab.config import REPO_ROOT

    hashes = {}
    for path in paths:
        resolved = Path(path).resolve()
        try:
            key = resolved.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            key = resolved.name
        hashes[key] = hashlib.sha256(resolved.read_bytes()).hexdigest()
    return hashes


def code_hash_mismatches(record_path: Path, repo_root: Path) -> list[str]:
    """Return the files whose SHA256 differs from ``record_path['code_hashes']``.

    Paths are relative to ``repo_root`` in POSIX form; a missing file counts as a
    mismatch. Raises ``KeyError`` if the record holds no ``code_hashes``.
    """
    recorded = json.loads(Path(record_path).read_text(encoding="utf-8"))["code_hashes"]
    mismatches: list[str] = []
    for name, expected in recorded.items():
        relative = _relative(name, repo_root)
        target = repo_root / relative
        actual = hashlib.sha256(target.read_bytes()).hexdigest() if target.is_file() else None
        if actual != expected:
            mismatches.append(relative.as_posix())
    return sorted(mismatches)
