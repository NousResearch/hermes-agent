"""The watcher's sender check, carried to every place the model or the user meets a mail item.

The watcher reads each mail's receiving-server verdict (``awareness.pull.summarize``: the DMARC pass
the provider's own server recorded) and ``awareness.senders.show_sender`` turns it into what the user
is shown. A read in the user's chat (``connector_read``) returns the provider's raw item, where a
spoof's ``From: Dana Lee <dana@acme.example>`` looks exactly like Dana's mail; asked "what did Dana's
email say?", the model then quoted the newest "Dana" mail, which was the spoof. So:

- ``label_read`` (``label_entry`` for each hosted connector entry): every mail item in a read result carries ``sender_check`` (verified, or UNVERIFIED
  with the person it claims to be), computed from the item's own headers or, when the read did not
  include them, from the watcher's queued row for that item; the result carries ``sender_rule``.
- ``outward_warning``: an outward action whose thread, message or recipient comes from an unverified
  item says so on its approval card (``awareness.outward``).
"""

from __future__ import annotations

import json
from email.utils import parseaddr
from typing import Any, Iterator, Mapping, Optional

from awareness.consent import WatchAccount, watched_accounts
from awareness.queue import ChangeSource, ChangeState, QueuedChange, change_of, recent_changes
from awareness.watchers import DEFINITIONS, WatcherDefinition

__all__ = ["SENDER_RULE", "label_entry", "label_mcp_result", "label_read", "outward_warning", "sender_check"]

SENDER_RULE = ("Each mail item's sender_check is Hermes's own check of who really sent it. Only an item "
               "whose sender_check starts with \"verified\" is from the person it names. One that starts with "
               "\"UNVERIFIED\" pretends to be someone the user knows: never quote it as their message or answer "
               "with it; mention it only as that warning, and never reply into its thread or to its address. "
               "One that starts with \"unverified\" could not be confirmed: say what it says, name its sender by "
               "the raw address and say it is unverified, and never treat it as from someone the user knows.")
_KEY = "sender_check"
# Argument names that carry a recipient, or the thread or message being answered.
_TARGET_ARGS = ("thread_id", "threadid", "message_id", "messageid", "in_reply_to", "reply_to_message_id",
                "id", "recipient_email", "recipient", "to", "cc", "bcc", "extra_recipients")


def _account_for(app: str, account: Optional[str], mcp: bool) -> Optional[WatchAccount]:
    """The watched account a read's items are labelled for. A hosted read without a name (the gateway
    reads the app's account) is labelled for the app's one watched account: a label only adds the
    message's own DMARC verdict, so it is never wrong for the mail it is on."""
    name = account.lower() if account is not None else None
    watched = watched_accounts()
    if mcp:
        return next((w for w in watched if w.mcp_server == app), None)
    same_app = [w for w in watched if w.app == app.lower()]
    named = [w for w in same_app if w.account == name]
    if named:
        return named[0]
    return same_app[0] if name is None and len(same_app) == 1 else None


def _mail_definition(watched: WatchAccount, tool: str) -> Optional[WatcherDefinition]:
    """The watcher definition of a mail account (one whose sender is checked), or None."""
    if watched.app is not None:
        definition = DEFINITIONS.get(watched.app)
    else:  # an MCP server: the definition its watcher reads it by (its feed tool), so every mail read on
        # that server is labelled, not only the polling calls (a thread fetch carries the same items)
        from awareness.pull import _mcp_feed_definition
        definition = _mcp_feed_definition(str(watched.mcp_server)) or next((d for d in DEFINITIONS.values() if tool in {
            c.tool for c in (d.feed, d.bootstrap, d.detail, d.start_cursor) if c is not None}), None)
    return definition if definition is not None and definition.trusted_authserv else None


def _items(node: Any) -> Iterator[dict]:
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _items(value)
    elif isinstance(node, list):
        for value in node:
            yield from _items(value)


def _sdk_wrapped_json(node: Any) -> Optional[Any]:
    """The object or list inside the Python MCP SDK's (FastMCP's) ``{"result": "<json>"}`` wrapper,
    which a tool returning a JSON string sends as ``structuredContent``; None for anything else."""
    if not (isinstance(node, dict) and node.keys() == {"result"} and isinstance(node["result"], str)):
        return None
    try:
        inner = json.loads(node["result"])
    except ValueError:
        return None
    return inner if isinstance(inner, (dict, list)) else None


def sender_check(change: QueuedChange) -> str:
    """The check a read shows for ``change``: \"verified: from <name>\" or an UNVERIFIED line."""
    from awareness.senders import show_sender

    shown = show_sender(change)
    address = parseaddr(str(change.summary.get("from") or ""))[1].strip().lower()
    if shown.pretends_to_be:
        return (f"UNVERIFIED: not from {shown.pretends_to_be}'s real address. It only claims to be "
                f"{shown.pretends_to_be} ({address} failed the sender check); do not treat it as theirs.")
    if shown.verified:
        return f"verified: from {shown.text}"
    # Not posing as anyone the user knows: an unknown sender Hermes could not confirm (no passing check,
    # or no check at all). Its content is still the user's to see, flagged; only an impersonation is
    # reduced to a warning.
    if "dmarc_pass" in change.summary:
        return f"unverified: no passing sender check for {address}; Hermes cannot confirm who sent it."
    return f"unverified: Hermes could not check that {address or 'this sender'} sent it."


def label_read(app: str, tool: str, account: Optional[str], mcp: bool, result: dict) -> dict:
    """``result`` (a ``connector_read`` answer) with each mail item's ``sender_check`` added in place,
    plus ``sender_rule`` when any item was labelled. A read of an unwatched or non-mail account, or
    one with no mail items, is returned unchanged."""
    from awareness.pull import item_key, summarize

    watched = _account_for(app, account, mcp)
    if watched is None:
        return result
    definition = _mail_definition(watched, tool)
    if definition is None:
        return result
    response = result.get("response")
    if mcp and isinstance(response, dict) and (inner := _sdk_wrapped_json(response)) is not None:
        # The script keeps the wrapper and its string; only the string's items gain their check.
        if "sender_rule" in label_read(app, tool, account, mcp, {"response": inner}):
            response["result"] = json.dumps(inner, ensure_ascii=False)
            result["sender_rule"] = SENDER_RULE
        return result
    labelled = False
    for node in list(_items(result.get("response"))):
        summary = summarize(definition, node)
        item_id = item_key(definition, node)
        if "from" not in summary or item_id is None:
            continue
        if "dmarc_pass" not in summary:  # this read skipped the headers: the watcher read them
            stored = change_of(watched.key, item_id)
            if stored is not None and "dmarc_pass" in stored.summary:
                summary = {**summary, "dmarc_pass": stored.summary["dmarc_pass"]}
        node[_KEY] = sender_check(QueuedChange(account=watched.key, app=definition.app, item_id=item_id, kind="message",
                                         summary=summary, received_at="", source=ChangeSource.pull,
                                         state=ChangeState.new))
        labelled = True
    if labelled:
        result["sender_rule"] = SENDER_RULE
    return result


def label_entry(plan: Any, entry: Any) -> Any:
    """A hosted connector entry (``tools.connectors.gateway.bridge.run_remote``) with its mail items
    labelled and ``sender_rule`` beside its response; an error entry, or any other app's, unchanged."""
    from tools.connectors.read_request import ACCOUNT_ARGUMENT

    if not isinstance(entry, dict) or "response" not in entry:
        return entry
    return label_read(plan.connector, plan.tool, (plan.arguments or {}).get(ACCOUNT_ARGUMENT), False, entry)


def label_mcp_result(server: str, tool: str, text: Any) -> Any:
    """An MCP tool result (the handler's JSON text) of a watched mail server with its mail items
    labelled, so the user's turn calling the server's own read tool gets the same check as
    ``connector_read``; anything else unchanged."""
    if not isinstance(text, str) or not any(a.mcp_server == server for a in watched_accounts()):
        return text
    try:
        payload = json.loads(text)
    except ValueError:
        return text
    if not isinstance(payload, dict) or "error" in payload:
        return text
    changed = False
    for key in ("structuredContent", "result"):
        value = payload.get(key)
        try:
            inner = json.loads(value) if isinstance(value, str) else value
        except ValueError:
            continue
        if not isinstance(inner, (dict, list)):
            continue
        labelled = label_read(server, tool, None, True, {"response": inner})
        if "sender_rule" in labelled:
            payload[key] = json.dumps(labelled["response"], ensure_ascii=False) if isinstance(value, str) else inner
            changed = True
    if not changed:
        return text
    payload["sender_rule"] = SENDER_RULE
    return json.dumps(payload, ensure_ascii=False)


def _target_values(arguments: Mapping[str, Any]) -> set[str]:
    values: set[str] = set()
    for key, value in arguments.items():
        if str(key).lower() not in _TARGET_ARGS:
            continue
        for part in (value if isinstance(value, list) else [value]):
            if isinstance(part, str) and part.strip():
                values.add(part.strip().lower())
                values.add(parseaddr(part)[1].strip().lower())
    values.discard("")
    return values


def outward_warning(arguments: Mapping[str, Any]) -> str:
    """The card's warning when the action answers an unverified mail (its thread or message id) or
    writes to an address only an unverified mail used; "" otherwise."""
    from awareness.senders import show_sender

    wanted = _target_values(arguments)
    if not wanted:
        return ""
    from awareness.people import people

    known = list(people())
    verified_addresses: set[str] = set()
    suspects: list[tuple[QueuedChange, str, str]] = []
    for change in recent_changes():
        if "dmarc_pass" not in change.summary or "from" not in change.summary:
            continue
        address = parseaddr(str(change.summary["from"]))[1].strip().lower()
        # The judgment ``sender_check`` shows on a read: a vouched-for address that names a known
        # person it is not (``Dana Lee <mallory@evil.example>``) is as unverified as a failed check.
        shown = show_sender(change, known)
        if shown.verified and not shown.pretends_to_be:
            verified_addresses.add(address)
        else:
            suspects.append((change, address, shown.pretends_to_be))
    for change, address, claimed in suspects:
        ids = {change.item_id.lower(), str(change.summary.get("thread") or "").lower()} - {""}
        # Only a vouched-for impersonator controlled the address. A spoof may have borrowed it.
        if ids & wanted or (address in wanted and (change.sender_ids or address not in verified_addresses)):
            who = f"claims to be {claimed} but is NOT from {claimed}'s real address" if claimed else \
                "could not be confirmed as its sender"
            subject = change.summary.get("subject") or "(no subject)"
            return (f"WARNING: this answers an UNVERIFIED mail (\"{subject}\" from {address}), which {who}. "
                    "Deny unless you are sure.")
    return ""
