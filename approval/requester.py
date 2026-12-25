"""Which subagent an approval prompt comes from: display text only.

The label is the ``delegate_task`` goal of the child that asked (the text the subagent rows show), so it
is model-written: redacted, one line, capped. It never reaches pattern keys, coalescing, saved rules or
the decision. The main agent has no label and its prompts carry no extra field.
"""

from agent.delegation_context import current_subagent_id
from agent.i18n import t
from agent.redact import redact_approval_display, redact_sensitive_text

LABEL_MAX = 80


def subagent_label(subagent_id: str) -> str:
    """The child's goal as one display line, or ``""`` when it is not a known subagent."""
    from agent.subagents.registry import get_subagent_attribution  # cycle: agent.subagents loads the tools

    goal = str((get_subagent_attribution(subagent_id) or {}).get("goal") or "")
    # Redacted whole before the cut, which could otherwise leave part of a secret the redactor no longer
    # knows; on the raw goal first, because joining its lines hides a multi-line key.
    text = redact_approval_display(" ".join(redact_sensitive_text(goal, force=True).split()), force=True)
    text = text.replace("`", "'")  # markdown surfaces: never opens a code span or fence beside the command
    return text if len(text) <= LABEL_MAX else text[:LABEL_MAX - 1].rstrip() + "…"


def stamp(entry) -> None:
    """Name the asking child on a new approval entry; nothing for the main agent."""
    entry.subagent_id = current_subagent_id()
    if entry.subagent_id and (label := subagent_label(entry.subagent_id)):
        entry.data["requested_by"] = label


def note_joined(leader, follower) -> None:
    """*follower* waits on *leader*'s prompt: count each other asker, so a prompt drawn from now on (a
    reconnect, a queue snapshot) does not name one child for a request several share. A card already on
    screen is not redrawn: that would move the user's selection while they answer."""
    if "requested_by" in leader.data and follower.subagent_id != leader.subagent_id:
        leader.joined.add(follower.subagent_id)
        leader.data["requested_by_more"] = len(leader.joined)


def requester_fields(data: dict) -> dict:
    """The wire fields of *data*, redacted like the command; empty for a main-agent prompt."""
    if not data.get("requested_by"):
        return {}
    more = {"requested_by_more": int(data["requested_by_more"])} if data.get("requested_by_more") else {}
    return {"requested_by": redact_approval_display(data["requested_by"], force=True), **more}


def requester_line(data: dict) -> str:
    """``Asked by subagent: <goal>`` for text surfaces, or ``""`` for the main agent."""
    fields = requester_fields(data)
    if not fields:
        return ""
    name = fields["requested_by"]
    if more := fields.get("requested_by_more"):
        name = t("gateway.exec_approval.requested_by_more", name=name, more=more)
    return t("gateway.exec_approval.requested_by", name=name)
