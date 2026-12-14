"""The Connections page's access check: one item the user named, read once, reported as a status only.

A signed-in account and a non-empty tool list still do not prove the account can read anything.
This runs one hosted read through ``reads.connector_read`` (the same allow-list + Portal ``facet``
gate scripts use) with a tool that fetches exactly one item by its id (``ITEM_TOOLS``), as the one
account the user picked. It is a success only when an item came back AND, for a named account, the
gateway said that account answered. The response itself is never returned, stored or logged.

Records live per profile in ``<home>/connectors/access_checks.json``, keyed by the account's
``connection_id`` (never its alias: a replacement account may reuse a name), and expire after
``CHECK_TTL_SECONDS``: an old success is shown as expired, never as current proof.

``draft_reply`` is the starter built on the same read: it reads the item again as the same account
and asks the auxiliary model for a reply the user copies. Nothing is sent and the draft is not kept.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Optional

from hermes_constants import get_hermes_home
from tools.connectors.portal import client as portal_client
from tools.connectors.read_request import ConnectorReadError, Failure, ReadRequest
from tools.connectors.reads import connector_read
from tools.skill_usage import skill_file_lock
from utils import atomic_json_write, read_json_or_empty

__all__ = ["CHECK_TTL_SECONDS", "ITEM_TOOLS", "CheckOutcome", "CheckStatus", "DraftOutcome", "check_records",
           "draft_reply", "item_tools", "run_check"]

logger = logging.getLogger(__name__)

CHECK_TTL_SECONDS = 24 * 60 * 60

# Tools that read exactly ONE item, by the id argument the vendor documents for it. A list or search
# tool can answer "nothing" and still look like a working read, so it never counts as a check. Every
# tool here is also on ``read_allowlist.READ_ALLOWLIST``, which ``connector_read`` enforces.
ITEM_TOOLS: Mapping[str, Mapping[str, str]] = MappingProxyType({
    "gmail": MappingProxyType({"GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID": "message_id"}),
    "linear": MappingProxyType({"LINEAR_GET_LINEAR_ISSUE": "issue_id"}),
    "notion": MappingProxyType({"NOTION_RETRIEVE_PAGE": "page_id"}),
})

_DRAFT_TASK = "connector_draft"
# What of the item the drafting model sees; the rest is cut, never summarised elsewhere.
_DRAFT_ITEM_CHARS = 12_000
_DRAFT_SYSTEM = (
    "You draft a reply to one item the user read from a connected app. Write only the reply text, in the "
    "item's language, ready for the user to review. Never say it was sent, and never invent facts the item "
    "does not contain."
)


class CheckStatus(str, Enum):
    ok = "ok"
    not_signed_in = "not_signed_in"
    refused = "refused"
    failed = "failed"
    # The read worked but the gateway said a different account answered it.
    wrong_account = "wrong_account"
    # A named account was read, but the gateway did not say which account answered.
    unconfirmed = "unconfirmed"
    # The read ran and returned no item: nothing proves the account can read it.
    empty = "empty"


_FAILURE_STATUS = {Failure.not_signed_in: CheckStatus.not_signed_in, Failure.refused: CheckStatus.refused,
                   Failure.failed: CheckStatus.failed}


@dataclass(frozen=True)
class CheckOutcome:
    status: CheckStatus
    checked_at: float
    # The account the check addressed: its alias, or None for an app's only, unnamed account.
    account: Optional[str]
    record: dict[str, Any]
    message: str = ""
    # The account the gateway says answered, when it said; never inferred.
    answered_by: Optional[str] = None


@dataclass(frozen=True)
class DraftOutcome:
    check: CheckOutcome
    draft: Optional[str] = None
    # The read was ok but the model wrote no draft.
    draft_failed: bool = False


def item_tools(app: str) -> Mapping[str, str]:
    """Tool slug -> the id argument it reads one item by; empty means ``app`` cannot be checked."""
    return ITEM_TOOLS.get(app.lower(), MappingProxyType({}))


def _store_path() -> Path:
    return get_hermes_home() / "connectors" / "access_checks.json"


def _public(connection_id: str, row: Mapping[str, Any]) -> dict[str, Any]:
    success = row.get("last_success_at")
    succeeded = isinstance(success, (int, float))
    alias = row.get("account")
    return {
        "connection_id": connection_id,
        "account": alias if isinstance(alias, str) else None,
        "last_checked_at": float(row["last_checked_at"]),
        "last_status": str(row.get("last_status") or CheckStatus.failed.value),
        "last_success_at": float(success) if succeeded else None,
        "expires_at": float(success) + CHECK_TTL_SECONDS if succeeded else None,
    }


def _record(app: str, connection_id: str, account: Optional[str], status: CheckStatus, at: float) -> dict[str, Any]:
    """Store one outcome and return the account's saved row; the whole read-modify-write is locked, so
    checks from two windows never drop each other's rows."""
    path = _store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with skill_file_lock(path.with_suffix(".json.lock")):
        data = read_json_or_empty(path)
        data = data if isinstance(data, dict) else {}
        found = data.get(app)
        rows: dict[str, Any] = found if isinstance(found, dict) else {}
        previous = rows.get(connection_id)
        row = {**(previous if isinstance(previous, dict) else {}), "account": account, "last_checked_at": at,
               "last_status": status.value}
        if status is CheckStatus.ok:
            row["last_success_at"] = at
        rows[connection_id] = row
        data[app] = rows
        atomic_json_write(path, data)
    return _public(connection_id, row)


def check_records(app: str) -> dict[str, dict[str, Any]]:
    """This profile's last check per account of ``app``, keyed by the account's ``connection_id``."""
    data = read_json_or_empty(_store_path())
    rows = data.get(app) if isinstance(data, dict) else None
    if not isinstance(rows, dict):
        return {}
    return {connection_id: _public(connection_id, row) for connection_id, row in rows.items()
            if isinstance(row, dict) and isinstance(row.get("last_checked_at"), (int, float))}


def _signed_in_account(app: str, connection_id: str) -> tuple[Optional[Mapping[str, Any]], str]:
    """The account behind ``connection_id`` when it is this app's, active and not retired, else why not."""
    accounts = portal_client.PortalConnectorClient().list_accounts()
    account = next((row for row in accounts if row.get("connectionId") == connection_id), None)
    if account is None or account.get("connector") != app:
        return None, f"No {app} account has that id any more; nothing was read."
    if account.get("status") != "active" or account.get("disabled"):
        return None, f"That {app} account is not signed in; nothing was read."
    return account, ""


def _has_item(response: Any) -> bool:
    """Whether a read returned something: an empty or all-empty answer proves nothing."""
    if isinstance(response, Mapping):
        return any(_has_item(value) for value in response.values())
    if isinstance(response, (list, tuple)):
        return any(_has_item(value) for value in response)
    if isinstance(response, str):
        return bool(response.strip())
    return response is not None and response is not False


def _answered_by(result: Mapping[str, Any]) -> Optional[str]:
    account = result.get("account")
    return account.strip() if isinstance(account, str) and account.strip() else None


def _read(app: str, tool: str, connection_id: str, item: str) -> tuple[CheckStatus, Optional[str], str, Optional[str], Any]:
    """(status, alias, message, answered_by, response) of one read of one item; the caller drops the response."""
    argument = item_tools(app).get(tool)
    if argument is None:
        return CheckStatus.refused, None, f"Hermes has no single-item read-only test for {app} {tool}.", None, None
    if not item.strip():
        return CheckStatus.refused, None, "Name the one item to read.", None, None
    account, why = _signed_in_account(app, connection_id)
    if account is None:
        return CheckStatus.not_signed_in, None, why, None, None
    alias = account.get("alias") or None
    try:
        result = connector_read(ReadRequest.parse({"app": app, "tool": tool, "account": alias,
                                                   "arguments": {argument: item.strip()}}))
    except ConnectorReadError as exc:
        return _FAILURE_STATUS[exc.failure], alias, str(exc), None, None
    answered = _answered_by(result)
    response = result.get("response")
    if alias and answered and answered.lower() != alias.lower():
        return CheckStatus.wrong_account, alias, f"The read was answered by {answered!r}, not {alias!r}.", answered, None
    if alias and not answered:
        return CheckStatus.unconfirmed, alias, f"The gateway did not say which account answered, so {alias!r} is not confirmed.", None, None
    if not _has_item(response):
        return CheckStatus.empty, alias, "The read returned no item.", answered, None
    return CheckStatus.ok, alias, "", answered, response


def run_check(app: str, tool: str, *, connection_id: str, item: str) -> CheckOutcome:
    """Run one consented read of one item as one account and record its outcome; the response is dropped here, unread."""
    app = app.lower()
    now = time.time()
    status, alias, message, answered, _response = _read(app, tool, connection_id, item)
    return CheckOutcome(status, now, alias, _record(app, connection_id, alias, status, now), message, answered)


def draft_reply(app: str, tool: str, *, connection_id: str, item: str) -> DraftOutcome:
    """Read the same item as the same account (recorded like a check), then draft a reply to it.

    The draft goes back to the caller only: no write tool is called, and neither the item nor the
    draft is stored or logged. A read that is not ``ok`` drafts nothing; there is no other account
    to fall back to."""
    app = app.lower()
    now = time.time()
    status, alias, message, answered, response = _read(app, tool, connection_id, item)
    check = CheckOutcome(status, now, alias, _record(app, connection_id, alias, status, now), message, answered)
    if status is not CheckStatus.ok:
        return DraftOutcome(check)
    # health: allow PLC0415 -- the auxiliary client pulls the provider stack; only a draft needs it
    from agent.auxiliary_client import call_llm, extract_content_or_reasoning

    item_text = json.dumps(response, ensure_ascii=False, default=str)[:_DRAFT_ITEM_CHARS]
    try:
        reply = call_llm(task=_DRAFT_TASK, temperature=0.3, max_tokens=800, messages=[
            {"role": "system", "content": _DRAFT_SYSTEM},
            {"role": "user", "content": f"The item, from {app}:\n{item_text}\n\nDraft my reply."},
        ])
        draft = (extract_content_or_reasoning(reply) or "").strip()
    except Exception as exc:  # health: allow BLE001 -- any model failure is one "could not draft" status
        # Only the failure's class: its text may quote the item.
        logger.info("connector draft for %s failed: %s", app, type(exc).__name__)
        draft = ""
    return DraftOutcome(check, draft or None, draft_failed=not draft)
