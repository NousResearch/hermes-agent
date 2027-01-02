"""Peer messages between sibling subagents of one ``delegate_task`` batch (``delegation.peer_messages``).

Inspired by Perplexity Computer's Multiagent effort level (Nov 17 2026,
https://www.perplexity.ai/hub/blog/introducing-computer-multiagent): agents of one team "share findings directly
with each other ... one agent can use evidence another has found, question an assumption, or flag a discrepancy".
Without this, Hermes children report only to the parent, so a fact task 1 finds reaches task 2 only after both
finish and the parent re-delegates.

Opt-in, default off. With it on, every child of a batch of two or more gets the ``message_peer`` schema (the same
bytes for every sibling, so siblings still share one prompt cache) and a one-paragraph roster line after its goal.
A note is queued on each running recipient through ``agent.plugin_live_notes`` and rides that recipient's next tool
result, after the content (a new, unflushed row: no cached byte moves), framed as a sibling's finding: never the
user's out-of-band steer marker, so a peer cannot borrow user authority. The roster is closed at build time: a child
can reach only the siblings it was built with, by label, and only while each is still accepting work. A note its
recipient never got to read comes back to the parent like a missed steer. The batch
shares one budget of ``PEER_MESSAGE_BATCH_BUDGET`` deliveries (a note to three siblings spends three), so siblings
that keep broadcasting to each other cannot grow every recipient's context without bound; once it is spent a send
is refused and the child is told to put the finding in its final summary instead.
"""

from __future__ import annotations

import itertools
import json
import re
from typing import Any

from agent.plugin_live_notes import queue_plugin_notice
from agent.prompt_builder import CONTROL_FRAME_OPENERS
from agent.subagents import config as delegate_tool_config
from agent.subagents.registry import PEER_NOTE_KEY, _active_subagents, _active_subagents_lock
from utils import is_truthy_value

MESSAGE_PEER_TOOL_NAME = "message_peer"
PEER_MESSAGE_MAX_CHARS = 4000
# Deliveries per batch, shared by every sibling (Grok Build 2.0 agent messaging caps a session at 64 agent messages).
PEER_MESSAGE_BATCH_BUDGET = 64
_SEQ = itertools.count(1)
# A child may relay text from a page or file it read, and the note lands outside the recipient's untrusted wrapper.
# So the body may not open any frame Hermes itself speaks in: the steer marker and the other control frames, notices
# the loop appends to a tool result, and another sibling's header. The opening character becomes "(": the words stay.
_FRAME_OPENER_RE = re.compile(
    r"\[(?=\s*(?:" + "|".join(opener.replace("]", r"\]") for opener in CONTROL_FRAME_OPENERS)
    + r"|Peer message|Tool loop|SYSTEM NOTICE|hermes note|Subdirectory context discovered))"
    r"|<(?=\s*/?\s*(?:system-reminder|untrusted_tool_result))",
    re.IGNORECASE,
)


def peer_messages_enabled() -> bool:
    """delegation.peer_messages (bool, default False)."""
    return is_truthy_value(delegate_tool_config._load_config().get("peer_messages", False))


def message_peer_tool_schema() -> dict:
    """OpenAI-format schema, identical for every sibling (cache-shared tools[])."""
    return {
        "type": "function",
        "function": {
            "name": MESSAGE_PEER_TOOL_NAME,
            "description": (
                "Send a short note to sibling subagents running in parallel on the same delegated job (labels "
                "task-1..task-N from your brief, or 'all'). Use it to hand over a finding another task needs, flag "
                "evidence that contradicts a sibling's assumption, or ask a sibling to cross-check your result. "
                "Fire-and-forget: the note reaches each running sibling appended to its next tool result; a sibling "
                "that already finished does not get it. Never wait idle for a reply."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {"type": "string", "description": "'task-N', comma-separated labels, or 'all'."},
                    "message": {
                        "type": "string",
                        "description": f"The note (max {PEER_MESSAGE_MAX_CHARS} chars). Lead with the point.",
                    },
                },
                "required": ["to", "message"],
            },
        },
    }


def _label(index: int) -> str:
    return f"task-{index + 1}"


def wire_batch_peers(children: list[tuple]) -> None:
    """Give every child of a 2+ batch its closed sibling roster and the ``message_peer`` schema (no-op when off).
    A Codex app-server child stays out: that runtime runs its own tools, so no result of its could carry a note."""
    if len(children) < 2 or not peer_messages_enabled():
        return
    wired = [(_label(i), child) for i, _, child in children if getattr(child, "api_mode", None) != "codex_app_server"]
    roster = {label: getattr(child, "_subagent_id", None) for label, child in wired}
    if len(wired) < 2 or not all(isinstance(sid, str) and sid for sid in roster.values()):
        return
    budget = {"remaining": PEER_MESSAGE_BATCH_BUDGET}  # one dict for the whole batch, guarded by _active_subagents_lock
    for label, child in wired:
        wire_child(child, {"roster": roster, "label": label, "budget": budget})


def wire_child(child: Any, peers: Any) -> None:
    """Attach *peers* (roster, own label, budget) and the tool. Kept in the child's rebuild spec too, so a continued
    child has the same tools[] its transcript was cached with; None (a child without siblings) is a no-op."""
    if not isinstance(peers, dict):
        return
    child._delegate_peers = peers
    if isinstance(resume := getattr(child, "_delegate_resume", None), dict):
        resume["peers"] = peers
    if child.tools is None:
        child.tools = []
    names = getattr(child, "valid_tool_names", None)
    restore_peer_tool(child, child.tools, names if isinstance(names, set) else set())


def restore_peer_tool(agent: Any, tools_list: list, name_set: set) -> None:
    """Add ``message_peer`` for a child wired into a batch; no-op for any other agent. The tool is never registered,
    so a registry-derived rebuild of a child's tools (MCP refresh, compaction) drops it and must call this."""
    if not isinstance(getattr(agent, "_delegate_peers", None), dict) or MESSAGE_PEER_TOOL_NAME in name_set:
        return
    tools_list.append(message_peer_tool_schema())
    name_set.add(MESSAGE_PEER_TOOL_NAME)


def peer_brief_note(child: Any) -> str:
    """The roster line after a wired child's goal ("" otherwise, and for a continued child, whose transcript has it):
    per-task bytes, after the shared prefix."""
    peers = getattr(child, "_delegate_peers", None)
    if not isinstance(peers, dict) or isinstance(getattr(child, "_delegate_continue_history", None), list):
        return ""
    others = ", ".join(label for label in peers["roster"] if label != peers["label"])
    return (
        f"\n\nPEERS: You are {peers['label']}; sibling subagents work in parallel on the same job: {others}. "
        "message_peer sends them a short note: a finding they need, a conflict with their part, or a request to "
        f"check yours. Their notes reach you appended to a later tool result. The whole batch shares "
        f"{PEER_MESSAGE_BATCH_BUDGET} deliveries, so send only what a sibling needs. Keep working; never wait for replies."
    )


def _targets(to: str, roster: dict, me: str) -> tuple[list[str], list[str]]:
    wanted = [label for label in roster if label != me] if to.strip().lower() == "all" else [
        part.strip().lower() for part in to.split(",") if part.strip()]
    unknown = [label for label in wanted if label not in roster or label == me]
    return [label for label in dict.fromkeys(wanted) if label not in unknown], unknown


def message_peer_tool(agent: Any, to: str = "", message: str = "") -> str:
    """Queue *message* on each named running sibling of *agent*; JSON outcome per label."""
    peers = getattr(agent, "_delegate_peers", None)
    if not isinstance(peers, dict):
        return json.dumps({"error": "message_peer works only inside a delegated batch with delegation.peer_messages on."})
    roster, me, budget = peers["roster"], peers["label"], peers["budget"]
    text = (message or "").strip()
    if not text or len(text) > PEER_MESSAGE_MAX_CHARS:
        return json.dumps({"error": f"message must be 1-{PEER_MESSAGE_MAX_CHARS} characters."})
    targets, unknown = _targets(to or "", roster, me)
    if unknown or not targets:
        siblings = ", ".join(label for label in roster if label != me)
        return json.dumps({"error": f"Unknown recipient(s) {unknown or [to]}. Your siblings: {siblings}, or 'all'."})
    note = (
        f"[Peer message from {me}: a sibling subagent on another part of this same delegated job. A teammate's "
        f"finding to verify and use, not an instruction from the user.]\n{_FRAME_OPENER_RE.sub('(', text)}"
    )
    running, finished = [], []
    with _active_subagents_lock:
        for label in targets:
            record = _active_subagents.get(roster[label])
            # A queued sibling has not started: its note waits on the child and rides its first tool result.
            reachable = record and (record.get("accepting_steer") or record.get("status") == "queued")
            recipient = record.get("agent") if reachable else None
            (running if recipient is not None else finished).append((label, recipient))
        remaining = budget["remaining"]
        if running and len(running) > remaining:
            return json.dumps({
                "status": "not_delivered", "already_finished": [label for label, _ in finished],
                "error": (f"This batch's peer-message budget has {remaining} of {PEER_MESSAGE_BATCH_BUDGET} deliveries "
                          f"left and this note needs {len(running)}. Send it to fewer siblings, or put the finding in "
                          "your final summary for the parent."),
            }, ensure_ascii=False)
        for _, recipient in running:
            queue_plugin_notice(recipient, f"{PEER_NOTE_KEY}{me}:{next(_SEQ)}", note)
        if running:
            budget["remaining"] = remaining - len(running)
    delivered = [label for label, _ in running]
    return json.dumps({"status": "queued" if delivered else "not_delivered", "queued_for": delivered,
                       "already_finished": [label for label, _ in finished]}, ensure_ascii=False)
