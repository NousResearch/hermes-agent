"""The Connections page's access check: one read the user asked for, reported as a status only.

A signed-in account and a non-empty tool list still do not prove the account can read anything.
This runs one hosted read through ``reads.connector_read`` (the same allow-list + Portal ``facet``
gate scripts use, so an app with no read-only tool is refused before anything is sent), against the
account the user picked, and keeps only what the read proved: when it last succeeded, for which
account. The response itself is never returned, stored or logged.

Records live per profile in ``<home>/connectors/access_checks.json`` and expire after
``CHECK_TTL_SECONDS``: an old success is shown as expired, never as current proof.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Optional

from hermes_constants import get_hermes_home
from tools.connectors.read_allowlist import READ_ALLOWLIST
from tools.connectors.read_request import ConnectorReadError, Failure, ReadRequest
from tools.connectors.reads import connector_read
from utils import atomic_json_write, read_json_or_empty

__all__ = ["CHECK_TTL_SECONDS", "CheckOutcome", "CheckStatus", "check_records", "read_tool_slugs", "run_check"]

CHECK_TTL_SECONDS = 24 * 60 * 60

# Single-account apps carry no alias; their record is keyed under this name.
_NO_ALIAS = ""


class CheckStatus(str, Enum):
    ok = "ok"
    not_signed_in = "not_signed_in"
    refused = "refused"
    failed = "failed"
    # The read worked but the gateway said a different account answered it.
    wrong_account = "wrong_account"


_FAILURE_STATUS = {Failure.not_signed_in: CheckStatus.not_signed_in, Failure.refused: CheckStatus.refused,
                   Failure.failed: CheckStatus.failed}


@dataclass(frozen=True)
class CheckOutcome:
    status: CheckStatus
    checked_at: float
    message: str = ""
    # The account the gateway says answered, when it said; never inferred.
    answered_by: Optional[str] = None


def read_tool_slugs(app: str) -> frozenset[str]:
    """The tools Hermes will run a check with for ``app``; empty means the app cannot be checked."""
    return READ_ALLOWLIST.get(app.lower(), frozenset())


def _store_path() -> Path:
    return get_hermes_home() / "connectors" / "access_checks.json"


def _record(app: str, account: Optional[str], outcome: CheckOutcome) -> None:
    path = _store_path()
    data = read_json_or_empty(path)
    data = data if isinstance(data, dict) else {}
    found = data.get(app)
    rows: dict[str, Any] = found if isinstance(found, dict) else {}
    key = account or _NO_ALIAS
    previous = rows.get(key)
    row = {**(previous if isinstance(previous, dict) else {}), "last_checked_at": outcome.checked_at, "last_status": outcome.status.value}
    if outcome.status is CheckStatus.ok:
        row["last_success_at"] = outcome.checked_at
    rows[key] = row
    data[app] = rows
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_write(path, data)


def check_records(app: str) -> dict[str, dict[str, Any]]:
    """This profile's last check per account of ``app`` (alias, or ``""`` for an unnamed account)."""
    data = read_json_or_empty(_store_path())
    rows = data.get(app) if isinstance(data, dict) else None
    if not isinstance(rows, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for account, row in rows.items():
        if not isinstance(row, dict) or not isinstance(row.get("last_checked_at"), (int, float)):
            continue
        success = row.get("last_success_at")
        out[account] = {
            "last_checked_at": float(row["last_checked_at"]),
            "last_status": str(row.get("last_status") or CheckStatus.failed.value),
            "last_success_at": float(success) if isinstance(success, (int, float)) else None,
            "expires_at": float(success) + CHECK_TTL_SECONDS if isinstance(success, (int, float)) else None,
        }
    return out


def _answered_by(result: Mapping[str, Any]) -> Optional[str]:
    account = result.get("account")
    return account.strip() if isinstance(account, str) and account.strip() else None


def run_check(app: str, tool: str, *, account: Optional[str], arguments: Mapping[str, Any]) -> CheckOutcome:
    """Run one consented read and record its outcome; the response is dropped here, unread."""
    app = app.lower()
    now = time.time()
    if not read_tool_slugs(app):
        outcome = CheckOutcome(CheckStatus.refused, now, f"Hermes has no read-only check for {app}.")
        _record(app, account, outcome)
        return outcome
    try:
        result = connector_read(ReadRequest.parse({"app": app, "tool": tool, "account": account,
                                                   "arguments": dict(arguments)}))
    except ConnectorReadError as exc:
        outcome = CheckOutcome(_FAILURE_STATUS[exc.failure], now, str(exc))
    else:
        answered = _answered_by(result)
        if account and answered and answered.lower() != account.lower():
            outcome = CheckOutcome(CheckStatus.wrong_account, now,
                                   f"The read was answered by {answered!r}, not {account!r}.", answered)
        else:
            outcome = CheckOutcome(CheckStatus.ok, now, answered_by=answered)
    _record(app, account, outcome)
    return outcome
