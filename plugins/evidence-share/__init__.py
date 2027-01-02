"""evidence-share plugin: share selected, redacted results with one of your own subagents, revocably.

Opt-in (``hermes plugins enable evidence-share``): nothing is registered until it is enabled, so the stock tool
schemas and prompt are unchanged. When enabled it adds two tools in the ``evidence_share`` toolset:

* ``evidence_share`` (the parent): ``grant`` named records to one running subagent of this conversation,
  ``revoke`` a grant, ``list`` this conversation's grants.
* ``evidence_read`` (the subagent): read the records shared with it.

Identity comes from the runtime (the conversation's ``session_id`` and the subagent's ``task_id``), never from the
model's arguments. See ``grants.py`` for the checks every read runs.
"""

from __future__ import annotations

import json
from typing import Any

from . import grants

TOOLSET = "evidence_share"

SHARE_SCHEMA = {
    "name": "evidence_share",
    "description": (
        "Share selected results (e.g. two test outputs) with ONE of your running subagents, such as a reviewer, "
        "without giving it your transcript, logs or control. Text is redacted before it is stored. "
        "action='grant' needs subagent_id and records; action='revoke' needs grant_id; action='list' shows yours. "
        "Revoking stops every later read."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["grant", "revoke", "list"]},
            "subagent_id": {"type": "string", "description": "Recipient: a running subagent of this conversation."},
            "records": {
                "type": "array",
                "description": "The results to share, each {label, text}.",
                "items": {
                    "type": "object",
                    "properties": {"label": {"type": "string"}, "text": {"type": "string"}},
                    "required": ["label", "text"],
                },
            },
            "grant_id": {"type": "string"},
        },
        "required": ["action"],
    },
}

READ_SCHEMA = {
    "name": "evidence_read",
    "description": "Read results your parent shared with you via evidence_share. Optional label reads one record.",
    "parameters": {
        "type": "object",
        "properties": {"label": {"type": "string"}},
        "required": [],
    },
}


def _out(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False)


def handle_share(args: dict, session_id: str = "", task_id: str = "", **_: Any) -> str:
    action = str(args.get("action") or "").strip()
    sid = str(session_id or "")
    if action == "grant":
        return _out(grants.grant(session_id=sid, task_id=str(task_id or ""),
                                 recipient=str(args.get("subagent_id") or ""), records=args.get("records")))
    if action == "revoke":
        return _out(grants.revoke(session_id=sid, grant_id=str(args.get("grant_id") or "")))
    if action == "list":
        return _out(grants.list_own(session_id=sid))
    return _out({"error": "action must be grant, revoke or list."})


def handle_read(args: dict, task_id: str = "", **_: Any) -> str:
    label = args.get("label")
    return _out(grants.read(task_id=str(task_id or ""), label=str(label) if label else None))


def register(ctx) -> None:
    ctx.register_tool(name="evidence_share", toolset=TOOLSET, schema=SHARE_SCHEMA, handler=handle_share,
                      description=SHARE_SCHEMA["description"], emoji="🔏")
    ctx.register_tool(name="evidence_read", toolset=TOOLSET, schema=READ_SCHEMA, handler=handle_read,
                      description=READ_SCHEMA["description"], emoji="🔏")
