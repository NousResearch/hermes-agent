"""The Connections page's access check: one item the user named, read once, reported as a status only.

A signed-in account and a non-empty tool list still do not prove the account can read anything.
This runs one hosted read through ``reads.connector_read`` (the same allow-list + Portal ``facet``
gate scripts use) with a tool that fetches exactly one item by its id (``ITEM_TOOLS``), as the one
account the user picked. It is a success only when both are proven:

- the account: a named account must be the one the gateway says answered. The gateway reports only
  aliases, so an unnamed account is checked only while it is the app's one signed-in account (the
  one the gateway runs unnamed calls as), and an answer naming any account then is not it.
- the item: the answer must hold the requested object, found by the id field the tool returns it
  under (``ItemTool.id_fields``) with content besides that id. An empty envelope, a not-found
  answer or another item's id proves nothing.

The response itself is never returned, stored or logged.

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
from tools.connectors.data_use import collect_data_use
from tools.connectors.portal import client as portal_client
from tools.connectors.read_request import ConnectorReadError, Failure, ReadRequest
from tools.connectors.reads import connector_read
from tools.skill_usage import skill_file_lock
from utils import atomic_json_write, read_json_or_empty

__all__ = ["CHECK_TTL_SECONDS", "DRAFT_MODEL_TIMEOUT_SECONDS", "ITEM_TOOLS", "CheckOutcome", "CheckStatus", "DraftOutcome", "ItemTool",
           "check_records", "draft_reply", "item_tools", "run_check"]

logger = logging.getLogger(__name__)

CHECK_TTL_SECONDS = 24 * 60 * 60

def _plain_id(value: str) -> str:
    return value.strip().lower()


def _uuid_id(value: str) -> str:
    """Notion accepts a page id with or without its hyphens; both name the same page."""
    return value.strip().lower().replace("-", "")


@dataclass(frozen=True)
class ItemTool:
    # The id argument the vendor documents for the one item the tool reads.
    argument: str
    wrapper: str
    # The fields the returned object carries that id under; any one equal to the request is a match.
    id_fields: tuple[str, ...]
    # How two spellings of one id compare.
    normalize: Any = _plain_id


# Tools that read exactly ONE item, by the id argument the vendor documents for it. A list or search
# tool can answer "nothing" and still look like a working read, so it never counts as a check. Every
# tool here is also on ``read_allowlist.READ_ALLOWLIST``, which ``connector_read`` enforces. Linear
# accepts the issue's UUID or its ENG-123 identifier, and returns both.
ITEM_TOOLS: Mapping[str, Mapping[str, ItemTool]] = MappingProxyType({
    "gmail": MappingProxyType({"GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID": ItemTool("message_id", "message", ("messageId", "id"))}),
    "linear": MappingProxyType({"LINEAR_GET_LINEAR_ISSUE": ItemTool("issue_id", "issue", ("id", "identifier"))}),
    "notion": MappingProxyType({"NOTION_RETRIEVE_PAGE": ItemTool("page_id", "page", ("id",), _uuid_id)}),
})

_DRAFT_TASK = "connector_draft"
# The drafting model's own bound. With the read's gateway bound (60 s) it sets how long the Desktop
# waits for connectors.draft (rpc.ts DRAFT_TIMEOUT_MS), so a slow but valid draft is not dropped.
DRAFT_MODEL_TIMEOUT_SECONDS = 60.0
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
    # The read returned an item, but not the one asked for.
    wrong_item = "wrong_item"
    # The account has no name and another account of the app is signed in: the gateway could not say
    # which one answered, so nothing was read.
    ambiguous_account = "ambiguous_account"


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
    return {tool: spec.argument for tool, spec in ITEM_TOOLS.get(app.lower(), {}).items()}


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


def _accounts() -> list[Mapping[str, Any]]:
    return list(portal_client.PortalConnectorClient().list_accounts())


def _signed_in_account(app: str, connection_id: str) -> tuple[Optional[Mapping[str, Any]], CheckStatus, str]:
    """The account behind ``connection_id`` when it can be read as AND told apart from the app's
    other accounts, else the status and why. Decided before anything is sent."""
    accounts = _accounts()
    account = next((row for row in accounts if row.get("connectionId") == connection_id), None)
    if account is None or account.get("connector") != app:
        return None, CheckStatus.not_signed_in, f"No {app} account has that id any more; nothing was read."
    if account.get("status") != "active" or account.get("disabled"):
        return None, CheckStatus.not_signed_in, f"That {app} account is not signed in; nothing was read."
    if not account.get("alias") and not _sole_unnamed(app, connection_id, accounts):
        return None, CheckStatus.ambiguous_account, (
            f"This {app} account has no name and another {app} account is signed in, so the answer could "
            "not be traced to it. Name the account, then test again; nothing was read.")
    return account, CheckStatus.ok, ""


def _sole_unnamed(app: str, connection_id: str, accounts: list[Mapping[str, Any]]) -> bool:
    """An unnamed account is provable only as the app's one signed-in account: the gateway runs an
    unnamed call as the app's active account and reports no alias for it."""
    signed_in = [row for row in accounts
                 if row.get("connector") == app and row.get("status") == "active" and not row.get("disabled")]
    return (len(signed_in) == 1 and signed_in[0].get("connectionId") == connection_id
            and bool(signed_in[0].get("active")))


def _unwrap(value: Any) -> Any:
    """The payload of a vendor envelope ({"successful", "data", "error"}), parsed when it is JSON text."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    if isinstance(value, Mapping) and "successful" in value and "data" in value:
        return _unwrap(value["data"]) if value.get("successful") is True and not value.get("error") else None
    return value


def _find_item(spec: ItemTool, response: Any, item: str) -> tuple[Optional[Mapping[str, Any]], bool]:
    """(the requested object, whether another item came back instead). The object must carry the
    requested id under one of ``spec.id_fields`` and some content besides it."""
    obj = _unwrap(response)
    if not isinstance(obj, Mapping) or obj.get("error") or obj.get("errors"):
        return None, False
    # Only unwrap a known container, never a related object such as a Gmail thread.
    # A primary identity on the outer object always takes precedence.
    if not any(field in obj for field in spec.id_fields):
        obj = _unwrap(obj.get(spec.wrapper))
        if not isinstance(obj, Mapping) or obj.get("error") or obj.get("errors"):
            return None, False
    ids = {spec.normalize(obj[field]) for field in spec.id_fields
           if isinstance(obj.get(field), str) and obj[field].strip()}
    if not ids:
        return None, False
    # Linear's UUID and issue key intentionally differ; Gmail's two names denote the same id.
    if spec.normalize(item) not in ids or (spec.argument == "message_id" and len(ids) != 1):
        return None, True
    rest = {key: value for key, value in obj.items() if key not in spec.id_fields}
    return (obj, False) if _has_content(rest) else (None, False)


def _has_content(value: Any) -> bool:
    if isinstance(value, Mapping):
        return any(_has_content(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_content(item) for item in value)
    if isinstance(value, str):
        return bool(value.strip())
    return value is not None and value is not False


def _answered_by(result: Mapping[str, Any]) -> Optional[str]:
    account = result.get("account")
    return account.strip() if isinstance(account, str) and account.strip() else None


_Read = tuple[CheckStatus, Optional[str], str, Optional[str], Optional[Mapping[str, Any]]]


def _read(app: str, tool: str, connection_id: str, item: str) -> _Read:
    """(status, alias, message, answered_by, item) of one read of one item; ``item`` is the requested
    object only when the status is ok, and the caller drops it."""
    spec = ITEM_TOOLS.get(app, {}).get(tool)
    if spec is None:
        return CheckStatus.refused, None, f"Hermes has no single-item read-only test for {app} {tool}.", None, None
    if not item.strip():
        return CheckStatus.refused, None, "Name the one item to read.", None, None
    account, status, why = _signed_in_account(app, connection_id)
    if account is None:
        return status, None, why, None, None
    alias = account.get("alias") or None
    try:
        result = connector_read(ReadRequest.parse({"app": app, "tool": tool, "account": alias,
                                                   "arguments": {spec.argument: item.strip()}}))
    except ConnectorReadError as exc:
        return _FAILURE_STATUS[exc.failure], alias, str(exc), None, None
    answered = _answered_by(result)
    refusal = _account_refusal(app, connection_id, alias, answered)
    if refusal is not None:
        return refusal[0], alias, refusal[1], answered, None
    found, other = _find_item(spec, result.get("response"), item)
    if found is None:
        if other:
            return CheckStatus.wrong_item, alias, f"The read returned a different {app} item, not {item.strip()!r}.", answered, None
        return CheckStatus.empty, alias, "The read returned no item.", answered, None
    return CheckStatus.ok, alias, "", answered, found


def _account_refusal(app: str, connection_id: str, alias: Optional[str],
                     answered: Optional[str]) -> Optional[tuple[CheckStatus, str]]:
    """Why the answer cannot be traced to the chosen account, or None when it can."""
    if alias:
        if not answered:
            return CheckStatus.unconfirmed, f"The gateway did not say which account answered, so {alias!r} is not confirmed."
        if answered.lower() != alias.lower():
            return CheckStatus.wrong_account, f"The read was answered by {answered!r}, not {alias!r}."
        return None
    if answered:
        # An unnamed account never answers under a name: a named one answered instead.
        return CheckStatus.wrong_account, f"The read was answered by {answered!r}, not the unnamed {app} account."
    if not _sole_unnamed(app, connection_id, _accounts()):
        # Another account signed in while the read ran: the unnamed answer could be either one's.
        return CheckStatus.ambiguous_account, f"Another {app} account signed in during the read, so the answer could not be traced."
    return None


def run_check(app: str, tool: str, *, connection_id: str, item: str) -> CheckOutcome:
    """Run one consented read of one item as one account and record its outcome; the response is dropped here, unread."""
    app = app.lower()
    now = time.time()
    status, alias, message, answered, _item = _read(app, tool, connection_id, item)
    return CheckOutcome(status, now, alias, _record(app, connection_id, alias, status, now), message, answered)


def draft_reply(app: str, tool: str, *, connection_id: str, item: str) -> DraftOutcome:
    """Read the same item as the same account (recorded like a check), then draft a reply to it.

    The draft goes back to the caller only: no write tool is called, and neither the item nor the
    draft is stored or logged. A read that is not ``ok`` drafts nothing; there is no other account
    to fall back to."""
    app = app.lower()
    now = time.time()
    # What the connector requires of any model that sees this item (no training, zero retention):
    # recorded by connector dispatch, carried to the drafting call so its provider is held to it.
    with collect_data_use() as data_use:
        status, alias, message, answered, found = _read(app, tool, connection_id, item)
    check = CheckOutcome(status, now, alias, _record(app, connection_id, alias, status, now), message, answered)
    # Only a read proven to be this account's answer about this item reaches the model.
    if status is not CheckStatus.ok or found is None:
        return DraftOutcome(check)
    # health: allow PLC0415 -- the auxiliary client pulls the provider stack; only a draft needs it
    from agent.auxiliary_client import call_llm, extract_content_or_reasoning

    item_text = json.dumps(found, ensure_ascii=False, default=str)[:_DRAFT_ITEM_CHARS]
    try:
        reply = call_llm(task=_DRAFT_TASK, temperature=0.3, max_tokens=800, timeout=DRAFT_MODEL_TIMEOUT_SECONDS,
                         data_use=frozenset(data_use), messages=[
            {"role": "system", "content": _DRAFT_SYSTEM},
            {"role": "user", "content": f"The item, from {app}:\n{item_text}\n\nDraft my reply."},
        ])
        draft = (extract_content_or_reasoning(reply) or "").strip()
    except Exception as exc:  # health: allow BLE001 -- any model failure is one "could not draft" status
        # Only the failure's class: its text may quote the item.
        logger.info("connector draft for %s failed: %s", app, type(exc).__name__)
        draft = ""
    return DraftOutcome(check, draft or None, draft_failed=not draft)
