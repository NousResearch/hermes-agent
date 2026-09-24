"""Profile limits shared by the Kanban dispatcher and its entry points."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from hermes_cli.profiles import normalize_profile_name, validate_profile_name

_log = logging.getLogger(__name__)


def normalize_profile_cap_overrides(raw: Any) -> dict[str, int]:
    """Return valid ``{profile: positive_limit}`` concurrency overrides.

    Gateway, CLI, and direct dispatcher callers share this parser so every
    dispatch surface applies identical precedence and validation. Invalid
    entries are ignored individually; one typo must not disable valid limits
    for other profiles.
    """
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        _log.warning(
            "kanban dispatcher: invalid "
            "kanban.max_in_progress_per_profile_overrides=%r; expected a mapping",
            raw,
        )
        return {}

    normalized: dict[str, int] = {}
    for raw_profile, raw_limit in raw.items():
        try:
            profile = normalize_profile_name(raw_profile)
            validate_profile_name(profile)
        except ValueError:
            _log.warning(
                "kanban dispatcher: invalid profile name %r in "
                "kanban.max_in_progress_per_profile_overrides; ignoring",
                raw_profile,
            )
            continue
        if isinstance(raw_limit, bool):
            _log.warning(
                "kanban dispatcher: concurrency override for profile %r is "
                "a boolean: %r; ignoring",
                profile,
                raw_limit,
            )
            continue
        if isinstance(raw_limit, float) and not raw_limit.is_integer():
            _log.warning(
                "kanban dispatcher: concurrency override for profile %r is "
                "not a whole number: %r; ignoring",
                profile,
                raw_limit,
            )
            continue
        try:
            limit = int(raw_limit)
        except (TypeError, ValueError, OverflowError):
            _log.warning(
                "kanban dispatcher: invalid concurrency override for profile "
                "%r: %r; ignoring",
                profile,
                raw_limit,
            )
            continue
        if limit < 1:
            _log.warning(
                "kanban dispatcher: concurrency override for profile %r is "
                "below 1: %r; ignoring",
                profile,
                raw_limit,
            )
            continue
        normalized[profile] = limit
    return normalized


@dataclass(frozen=True)
class ProfileCaps:
    """One board's limits for a single tick, shared across ready and review."""

    fallback: int | None
    overrides: Mapping[str, int]

    def cap_for(self, assignee: str) -> int | None:
        return self.overrides.get(assignee, self.fallback)

    def running_counts(self, conn: sqlite3.Connection) -> dict[str, int]:
        if self.fallback is None and not self.overrides:
            return {}
        return dict(conn.execute(
            "SELECT assignee, COUNT(*) FROM tasks "
            "WHERE status = 'running' AND assignee IS NOT NULL GROUP BY assignee"
        ))
