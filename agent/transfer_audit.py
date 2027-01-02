"""Content-free audit log of data the user released off this machine, kept per profile.

Two separate events, so an approved release that never completed stays distinguishable from a
delivered one:

* ``grant``: the user's decision to release, recorded before anything leaves (destination class,
  release policy version, decision, counts by category).
* ``transmitted``: the destination confirmed receipt, recorded only after it acknowledged the
  write and referencing the grant it completes.

A grant without a ``transmitted`` event is an approved release that was cancelled or failed
before delivery. Records never carry message text, titles, paths, tokens or destination
account names: string fields come from the caller's fixed vocabulary and counts must be
integers. The log lives in ``<profile home>/audit/transfers.jsonl``, is never uploaded, and is
kept until the user deletes it.
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

logger = logging.getLogger(__name__)

AUDIT_RELATIVE_PATH = Path("audit") / "transfers.jsonl"
_STRING_FIELDS = ("destination_class", "policy", "decision")


def audit_path(home: Path | None = None) -> Path:
    if home is None:
        from hermes_constants import get_hermes_home
        home = get_hermes_home()
    return Path(home) / AUDIT_RELATIVE_PATH


def _profile_label() -> str:
    from hermes_cli.profiles import current_profile_name  # never raises: falls back to the default
    return current_profile_name("default") or "default"


def _append(record: dict[str, Any], home: Path | None) -> None:
    path = audit_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def record_grant(*, destination_class: str, policy: str, decision: str, counts: Mapping[str, int],
                 session_id: str = "", home: Path | None = None) -> str:
    """Record an approved release before it is sent; returns the grant id ("" if the log is unwritable)."""
    grant_id = uuid.uuid4().hex
    record: dict[str, Any] = {
        "event": "grant", "grant_id": grant_id, "ts": _now(), "profile": _profile_label(),
        "session_id": session_id,
        "counts": {str(k): int(v) for k, v in counts.items() if isinstance(v, int) and not isinstance(v, bool)},
    }
    record.update({name: value for name, value in zip(_STRING_FIELDS, (destination_class, policy, decision))})
    try:
        _append(record, home)
    except OSError:
        logger.warning("Could not write the transfer audit log", exc_info=True)
        return ""
    return grant_id


def record_transmitted(grant_id: str, *, destination_class: str, home: Path | None = None) -> None:
    """Record that the destination confirmed receipt of what ``grant_id`` released."""
    if not grant_id:
        return
    try:
        _append({"event": "transmitted", "grant_id": grant_id, "ts": _now(), "profile": _profile_label(),
                 "destination_class": destination_class}, home)
    except OSError:
        logger.warning("Could not write the transfer audit log", exc_info=True)


def read_events(home: Path | None = None, *, profile: str | None = None) -> list[dict[str, Any]]:
    """This profile's audit events, oldest first; malformed lines and other profiles' rows are skipped."""
    path = audit_path(home)
    if not path.exists():
        return []
    wanted = profile or _profile_label()
    events = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("profile") == wanted:
            events.append(event)
    return events


def summarize(events: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One row per grant with ``transmitted`` true only when a confirmation event exists for it."""
    rows: dict[str, dict[str, Any]] = {}
    for event in events:
        grant_id = event.get("grant_id")
        if event.get("event") == "grant" and grant_id:
            rows[grant_id] = {**event, "transmitted": False, "transmitted_at": None}
        elif event.get("event") == "transmitted" and grant_id in rows:
            rows[grant_id].update(transmitted=True, transmitted_at=event.get("ts"))
    return list(rows.values())
