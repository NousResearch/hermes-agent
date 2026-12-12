"""``kanban.default_completion_contract``: the contract a new card is created with.

A board whose cards all target one repository otherwise has to repeat
``--completion-contract OWNER/REPO`` on every ``hermes kanban create``; forget it
once and that card silently defaults to ``local-only``, so the PR gate never runs
and nothing says so until the PR is missing (#167149).

An explicit contract always wins, and ``local-only`` is an explicit choice: only a
caller who omits the argument entirely inherits the default. This module resolves
that default and validates the result — no card state, no writes.
"""

from __future__ import annotations

import logging
from typing import Optional

from hermes_cli.kanban_pr_acceptance import validate_contract

_log = logging.getLogger("hermes_cli.kanban_db")

CONFIG_KEY = "default_completion_contract"
#: How the key reads in a log line, matching the other ``kanban.*`` defaults.
SOURCE = f"kanban.{CONFIG_KEY}"


def resolve_completion_contract(completion_contract: Optional[str]) -> str:
    """The contract a new card is created with.

    ``None`` means the caller did not ask for one, so the configured default
    applies; a value (including the explicit ``"local-only"``) is used as given.
    Validation is delegated to :func:`validate_contract`, so a caller-supplied
    bad value still raises where it was passed, and a bad *configured* value is
    reported and ignored rather than making every card un-creatable.
    """
    if completion_contract is None:
        completion_contract = configured_default()
    return validate_contract(completion_contract)


def configured_default() -> Optional[str]:
    """``kanban.default_completion_contract``, or None when unset/unusable."""
    raw = _read_config_value()
    if raw is None:
        return None
    try:
        return validate_contract(raw)
    except ValueError as exc:
        _log.warning("kanban: ignoring invalid %s=%r: %s", SOURCE, raw, exc)
        return None


def _read_config_value():
    """The raw configured value, or None when absent.

    A config that cannot be read at all is not this module's failure to report:
    callers already surface config errors, and a card must stay creatable. The
    traceback is logged, since a silent fallback here would hide a broken config.
    """
    try:
        from hermes_cli.config import load_config_readonly

        cfg = load_config_readonly()
    except Exception:  # health: allow BLE001 -- a card must stay creatable when config is unreadable; the traceback is logged
        _log.exception("kanban: could not read %s; creating with no default", SOURCE)
        return None
    kanban = cfg.get("kanban") if isinstance(cfg, dict) else None
    if not isinstance(kanban, dict):
        return None
    raw = kanban.get(CONFIG_KEY)
    if isinstance(raw, str) and not raw.strip():
        return None
    return raw
