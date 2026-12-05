"""Host-level running-task accounting and the ``kanban.max_in_progress_per_profile`` cap.

Split out of ``hermes_cli.kanban_db_dispatch``; origin-resident helpers are
reached late-bound via ``_kb`` / ``_kbc`` (import-cycle breaking) so
monkeypatching ``kanban_db.<name>`` keeps working.

Every concurrency cap here bounds the HOST, not one board: each board's tick
only sees its own DB, so running workers on the other boards are counted too,
else N boards multiply a cap by N.
"""

from __future__ import annotations

import contextlib
import logging
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional

# The origin module's logger, so existing kanban log filters keep matching.
_log = logging.getLogger("hermes_cli.kanban_db")

# Map key that caps every profile the mapping does not name. Not ``default``:
# every Hermes home has a real profile called ``default``.
WILDCARD_PROFILE = "*"

# The cap is re-parsed every dispatcher tick; warn once per distinct problem.
_warned: set[str] = set()


def _warn_once(message: str) -> None:
    if message not in _warned:
        _warned.add(message)
        _log.warning(message)


@dataclass(frozen=True)
class ProfileCaps:
    """Resolved ``kanban.max_in_progress_per_profile``.

    ``default`` caps every profile ``by_profile`` does not name (the scalar
    form and the ``"*"`` map entry); ``None`` leaves unnamed profiles uncapped.
    """

    default: Optional[int] = None
    by_profile: Mapping[str, int] = field(default_factory=dict)

    def cap_for(self, assignee: str) -> Optional[int]:
        return self.by_profile.get(assignee, self.default)

    def __str__(self) -> str:
        if not self.by_profile:
            return str(self.default)
        entries = dict(self.by_profile)
        if self.default is not None:
            entries[WILDCARD_PROFILE] = self.default
        return "{" + ", ".join(f"{k}: {v}" for k, v in entries.items()) + "}"


def _scalar_cap(raw: Any) -> Optional[int]:
    """A positive int cap, else None. Same coercion as the other ``kanban.*`` caps."""
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None
    return value if value >= 1 else None


def _mapping_caps(raw: Mapping) -> ProfileCaps:
    default: Optional[int] = None
    by_profile: dict[str, int] = {}
    for key, value in raw.items():
        name = str(key).strip() if key is not None else ""
        # bool is an int subclass: ``alice: yes`` is a typo, not a cap of 1.
        cap = None if isinstance(value, bool) else _scalar_cap(value)
        if not name or cap is None:
            _warn_once(
                f"kanban.max_in_progress_per_profile: ignoring entry {key!r}: {value!r} "
                "(needs a profile name and an integer >= 1)"
            )
            continue
        if name == WILDCARD_PROFILE:
            default = cap
        else:
            by_profile[name] = cap
    if default is None and not by_profile:
        raise ValueError(
            f"kanban.max_in_progress_per_profile={dict(raw)!r} has no valid entry "
            "(expected {profile: integer >= 1} with an optional \"*\" default)"
        )
    return ProfileCaps(default=default, by_profile=by_profile)


def parse_profile_caps(raw: Any) -> Optional[ProfileCaps]:
    """Parse ``kanban.max_in_progress_per_profile``: unset, an int, or a ``{profile: int}`` map.

    ``None`` means unset. Bad map entries are dropped with a warning and the
    rest still apply; a value with NO usable cap raises ``ValueError`` so the
    caller decides between keeping its current caps (the gateway's live
    re-read) and warning loudly — never a silent "no caps".
    """
    if raw is None or isinstance(raw, ProfileCaps):
        return raw
    if isinstance(raw, Mapping):
        return _mapping_caps(raw)
    cap = _scalar_cap(raw)
    if cap is None:
        raise ValueError(
            f"kanban.max_in_progress_per_profile={raw!r} is not an integer >= 1 "
            "or a {profile: integer} mapping"
        )
    return ProfileCaps(default=cap)


def resolve_profile_caps(raw: Any) -> Optional[ProfileCaps]:
    """:func:`parse_profile_caps` for callers without a previous value to keep:
    an unusable value warns (once) and applies no per-profile cap."""
    try:
        return parse_profile_caps(raw)
    except ValueError as exc:
        _warn_once(f"{exc}; no per-profile cap applies")
        return None


def configured_profile_caps() -> Optional[ProfileCaps]:
    """``kanban.max_in_progress_per_profile`` from config (None when unset/unusable)."""
    try:
        from hermes_cli.config import load_config_readonly
        raw = (load_config_readonly() or {}).get("kanban", {}).get("max_in_progress_per_profile")
    except Exception:  # health: allow BLE001 -- mirrors configured_max_in_progress: a broken read must not kill the daemon tick
        _log.debug("kanban: could not read max_in_progress_per_profile", exc_info=True)
        return None
    return resolve_profile_caps(raw)


def count_running_tasks(conn: sqlite3.Connection) -> int:
    """Number of tasks in ``status='running'``.

    Used by the multi-board sweep to count OTHER boards' workers against the
    host-level budget — the memory-derived cap bounds the machine, not the
    board. Fails open to 0 so a broken board doesn't brick dispatch on healthy ones.
    """
    try:
        return int(
            conn.execute(
                "SELECT COUNT(*) FROM tasks WHERE status = 'running'"
            ).fetchone()[0]
        )
    except Exception:
        return 0


def running_by_assignee(conn: sqlite3.Connection) -> dict[str, int]:
    """``{assignee: running task count}`` on one board. Fails open to ``{}``."""
    try:
        return {
            row[0]: int(row[1])
            for row in conn.execute(
                "SELECT assignee, COUNT(*) FROM tasks "
                "WHERE status = 'running' AND assignee IS NOT NULL "
                "GROUP BY assignee"
            )
        }
    except sqlite3.Error:
        _log.debug("kanban: could not count running tasks per assignee", exc_info=True)
        return {}


def _over_other_boards(board: Optional[str], read: Callable[[sqlite3.Connection], Any]) -> list:
    """``read(conn)`` for every active board EXCEPT ``board``.

    Boards are matched by resolved DB path, so ``HERMES_KANBAN_DB`` (pins every
    board to one file) yields nothing. Fails open per board.
    """
    try:
        current_path = str(_kb.kanban_db_path(board=board).expanduser().resolve())
    except Exception:  # health: allow BLE001 -- fail-open: an unresolvable current board just counts every board
        _log.debug("kanban: could not resolve board %r", board, exc_info=True)
        current_path = None
    try:
        boards = _kb.list_boards(include_archived=False)
    except Exception:  # health: allow BLE001 -- fail-open: a broken board listing must not brick dispatch
        _log.debug("kanban: could not list boards", exc_info=True)
        return []
    results = []
    for meta in boards:
        slug = meta.get("slug") or _kb.DEFAULT_BOARD
        try:
            path = _kb.kanban_db_path(board=slug).expanduser()
            if current_path is not None and str(path.resolve()) == current_path:
                continue
            if not path.exists():
                continue
            other = _kbc.connect(board=slug)
            try:
                results.append(read(other))
            finally:
                with contextlib.suppress(Exception):
                    other.close()
        except Exception:  # health: allow BLE001 -- fail-open per board: one broken board must not brick the rest
            _log.debug("kanban: skipped board %r while counting running tasks", slug, exc_info=True)
            continue
    return results


def count_running_tasks_other_boards(board: Optional[str] = None) -> int:
    """Total ``running`` tasks across every board EXCEPT ``board``.

    Caps bound the HOST, but each board's tick only sees its own DB; without
    this a derived cap of N gets multiplied by the number of active boards.
    """
    return sum(_over_other_boards(board, count_running_tasks))


def running_by_assignee_on_host(conn: sqlite3.Connection, board: Optional[str]) -> dict[str, int]:
    """``{assignee: running count}`` across EVERY board: ``conn``'s board plus all others.

    The per-profile cap limits a profile's total concurrent runs (model quota,
    cost), so a profile busy on board A is capped on board B too.
    """
    totals = running_by_assignee(conn)
    for counts in _over_other_boards(board, running_by_assignee):
        for assignee, n in counts.items():
            totals[assignee] = totals.get(assignee, 0) + n
    return totals


# Late-bound origin namespace (see module docstring).
from hermes_cli import kanban_db as _kb
from hermes_cli import kanban_db_connect as _kbc
