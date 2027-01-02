"""How often the user runs each built-in slash command: the order of the `/` menu.

Counts stay on this machine, in ``<home>/cache/slash_usage.json``, whatever the shared-metrics
setting. Only registry names are stored, never the arguments or an unrecognized word.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)


def _path() -> Path:
    return get_hermes_home() / "cache" / "slash_usage.json"


def counts() -> dict[str, int]:
    """``{canonical name: times run}`` for the active home; empty when unread or damaged."""
    try:
        raw = json.loads(_path().read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in raw.items() if isinstance(v, int)} if isinstance(raw, dict) else {}


def note(command: str) -> None:
    """Count one user-typed command (name or alias). Never raises: a full disk must not stop a command."""
    from hermes_cli.commands import resolve_command
    found = resolve_command(command)
    if found is None:
        return
    try:
        from utils.files import atomic_json_write
        used = counts()
        used[found.name] = used.get(found.name, 0) + 1
        _path().parent.mkdir(parents=True, exist_ok=True)
        atomic_json_write(_path(), used)
    except OSError:
        logger.debug("slash usage not saved", exc_info=True)
