"""Typed, immutable configuration loaded from YAML.

Secrets never live in configuration files: unknown keys are rejected, and API
keys are read from environment variables through :func:`require_secret`.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "default.yaml"
LOCAL_CONFIG = REPO_ROOT / "config" / "local.yaml"
DATA_ROOT_ENV = "CRYPTOLAB_DATA_ROOT"


class MissingSecret(RuntimeError):
    """A required environment variable is absent or blank."""


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Paths(_Section):
    """Where data, reports and the trial registry live."""

    data_root: Path
    reports_root: Path = Path("reports")
    trials_registry: Path = Path("reports/trials_registry.jsonl")

    @field_validator("data_root")
    @classmethod
    def _outside_synced_folders(cls, value: Path) -> Path:
        if not value.is_absolute():
            raise ValueError("data_root must be an absolute path")
        if any(part.lower().startswith("onedrive") for part in value.parts):
            raise ValueError(
                "data_root must be outside OneDrive: a long-running collector "
                "and a synced folder corrupt each other's files"
            )
        return value


class Logging(_Section):
    level: str = "INFO"
    directory: str = "logs"


class Risk(_Section):
    """Absolute limits in EUR. They request exits; they cannot guarantee a maximum loss."""

    position_eur: float = Field(gt=0)
    max_positions: int = Field(ge=1)
    max_exposure_eur: float = Field(gt=0)
    daily_loss_eur: float = Field(gt=0)
    weekly_loss_eur: float = Field(gt=0)
    total_loss_eur: float = Field(gt=0)

    @model_validator(mode="after")
    def _consistent_limits(self) -> Risk:
        if self.position_eur > self.total_loss_eur:
            raise ValueError(
                "position_eur exceeds total_loss_eur: one total loss would spend the whole budget"
            )
        if self.max_exposure_eur < self.position_eur * self.max_positions:
            raise ValueError("max_exposure_eur is below position_eur * max_positions")
        if not self.daily_loss_eur <= self.weekly_loss_eur <= self.total_loss_eur:
            raise ValueError("require daily_loss_eur <= weekly_loss_eur <= total_loss_eur")
        return self


class Trials(_Section):
    max_per_period: int = Field(ge=1)


class AppConfig(_Section):
    paths: Paths
    logging: Logging = Logging()
    risk: Risk
    trials: Trials


def _merge(base: dict[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``base`` with ``update`` applied recursively to nested mappings."""
    merged = dict(base)
    for key, value in update.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _merge(dict(merged[key]), value)
        else:
            merged[key] = value
    return merged


def _read(path: Path) -> dict[str, Any]:
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    if content is None:
        return {}
    if not isinstance(content, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return content


def load_config(path: Path = DEFAULT_CONFIG, overrides: Sequence[Path] | None = None) -> AppConfig:
    """Load ``path`` and apply ``overrides`` in order.

    With ``overrides=None`` the optional, git-ignored ``config/local.yaml`` is
    applied when it exists. Pass ``overrides=[]`` to load the versioned defaults only.
    """
    if overrides is None:
        overrides = [LOCAL_CONFIG] if LOCAL_CONFIG.exists() else []
    values = _read(path)
    for override in overrides:
        values = _merge(values, _read(override))
    paths = dict(values.get("paths") or {})
    paths.setdefault("data_root", default_data_root())
    values["paths"] = paths
    return AppConfig.model_validate(values)


def default_data_root(env: Mapping[str, str] | None = None) -> Path:
    """``$CRYPTOLAB_DATA_ROOT`` if set, otherwise ``~/cryptolab-data``."""
    value = (os.environ if env is None else env).get(DATA_ROOT_ENV, "").strip()
    return Path(value) if value else Path.home() / "cryptolab-data"


def require_secret(name: str, env: Mapping[str, str] | None = None) -> str:
    """Return the secret stored in environment variable ``name``.

    The error message names the variable and never echoes a value.
    """
    value = (os.environ if env is None else env).get(name, "").strip()
    if not value:
        raise MissingSecret(f"Set the environment variable {name}; secrets are not read from files")
    return value
