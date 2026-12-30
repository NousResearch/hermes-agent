"""Profile limits shared by the Kanban dispatcher and its entry points."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from hermes_cli.profiles import normalize_profile_name, validate_profile_name

_log = logging.getLogger(__name__)


def normalize_profile_cap_overrides(raw: Any, *, warned: set[str] | None = None) -> dict[str, int]:
    """Normalize names like task assignment and ignore invalid entries individually."""
    if raw is None:
        raw = {}
    key = "kanban.max_in_progress_per_profile_overrides"
    if not isinstance(raw, Mapping):
        _log.warning("Invalid %s. Expected a mapping of profile names to positive integers.", key)
        return {}

    invalid: set[str] = set()
    normalized: dict[str, int] = {}
    for raw_profile, raw_limit in raw.items():
        try:
            profile = normalize_profile_name(raw_profile)
            validate_profile_name(profile)
        except ValueError:
            invalid.add(f"Ignoring invalid profile name {raw_profile!r} in {key}. Use a valid profile ID.")
            continue
        # Quoted integers are common in existing cap settings. Avoid int(True)
        # and int(2.5), which silently turn invalid values into working caps.
        if isinstance(raw_limit, str) and raw_limit.strip().isdecimal():
            try:
                raw_limit = int(raw_limit)
            except ValueError:  # Python's integer string conversion length limit
                raw_limit = None
        if type(raw_limit) is not int or raw_limit < 1:
            invalid.add(f"Ignoring invalid {key}[{profile!r}]. Expected an integer of at least 1.")
            continue
        normalized[profile] = raw_limit
    # Live reloads should warn again only after an entry was fixed or removed.
    for message in sorted(invalid.difference(warned or ())):
        _log.warning("%s", message)
    if warned is not None:
        warned.clear()
        warned.update(invalid)
    return normalized


@dataclass(frozen=True)
class DispatchLimits:
    """One board's limits for a single tick, shared across ready and review."""

    board_limit: int | None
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

    def allows_claim(self, conn: sqlite3.Connection, assignee: str | None) -> bool:
        """Recheck the board under BEGIN IMMEDIATE. Other boards were sampled at tick start."""
        if assignee is None:
            return False
        profile_limit = self.cap_for(assignee)
        if self.board_limit is None and profile_limit is None:
            return True
        total, assigned = conn.execute(
            "SELECT COUNT(*), COUNT(CASE WHEN assignee = ? THEN 1 END) "
            "FROM tasks WHERE status = 'running'", (assignee,),
        ).fetchone()
        return (self.board_limit is None or total < self.board_limit) and (
            profile_limit is None or assigned < profile_limit
        )
