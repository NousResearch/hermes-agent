"""The ``message_agent`` model tool: Bot Mode agent-to-agent DMs.

Lets a Bot Mode agent message a teammate (a profile on this install, an agent on
a registered peer gateway, or one on another Desktop-connected machine): the
target is validated against the live roster, the attribution prefix is applied
server-side, and the reply arrives later via the background-process completion
notification (fire-and-forget). Containment: the schema is injected ONLY on a
Bot-Mode-managed install, into a bot's canonical "Bot Chat" session or a Desktop
chat with it (never in the registry or any toolset), and dispatch re-checks that
gate so a forged call returns a structured error. Delivery
(target resolution, transports, DM files, the background runner) is
``bots/dm_delivery.py``.
"""

from __future__ import annotations

import contextlib
import logging
from pathlib import Path
from typing import Any, Optional

from agent.system_prompt import is_bot_chat
from bots.dm_delivery import MESSAGE_MAX_CHARS, Sender, _default_home, _err
from bots.roster_probe import BOT_CHAT_TITLE, is_bot_mode_managed

logger = logging.getLogger(__name__)

MESSAGE_AGENT_TOOL_NAME = "message_agent"

# Fan-out bound: one combined runner holds one sub-runner per target.
FAN_OUT_MAX = 8
# ``new_session`` title bound; the owner enforces the same (``gateway.session_bot.NEW_SESSION_TITLE_MAX``).
NEW_SESSION_TITLE_MAX = 100


def message_agent_tool_schema() -> dict:
    """OpenAI-format schema for ``message_agent`` (injected, not registered)."""
    return {
        "type": "function",
        "function": {
            "name": MESSAGE_AGENT_TOOL_NAME,
            "description": (
                "Send a message to ANOTHER agent (teammate) on this install, a registered peer gateway, or "
                "another connected machine. FIRE-AND-FORGET: it validates the target against the live roster, "
                "delivers into that agent's Bot Chat with your attribution prefixed, and returns a dispatch "
                "ack at once (status queued + delivery_id: a hand-off, not a receipt). It never returns the "
                "reply: finish your turn; the completion notification wakes you with the outcome (its "
                "`outcome` line says who answered or why not) — unless the ack says reply_delivery=\"poll\": "
                "then follow its process(action=\"wait\") instruction first. COMPOSE the message yourself "
                "(lead with the point and the concrete ask); never paste the user's words verbatim or share "
                "private 1:1 content. Targets: a roster name ('researcher'), '<peer>/<agent>' or '<peer>' for "
                "a peer gateway, '<handle>@<connection>' when a handle exists on several machines. "
                "DESTINATION: by default the message lands in the teammate's Bot Chat; set new_session to a "
                "short title to have a teammate on this install handle it in a NEW session of its own (its "
                "reply still comes back here). When the user hands work to a teammate and has not said which, "
                "ASK them first (clarify, if you have it): the teammate's Bot Chat, or a new session (offer a "
                "title). A quick question needs no asking: use the Bot Chat."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "description": (f"Who to message ('hermes' is the default agent). Up to {FAN_OUT_MAX} "
                                        "comma-separated names fan out: one combined reply."),
                    },
                    "message": {
                        "type": "string",
                        "description": (
                            "The message YOU composed for that agent (max "
                            f"{MESSAGE_MAX_CHARS} chars). Do not include the "
                            "'Message from …' prefix — it is added automatically."
                        ),
                    },
                    "constraints": {
                        "type": "string",
                        "description": "Limits their answer must respect (scope, length, format).",
                    },
                    "expecting": {
                        "type": "string",
                        "description": "What you need back from them; shown to them as the reply they owe you.",
                    },
                    "expects_reply": {
                        "type": "boolean",
                        "description": "false: notify only — no reply comes back and nothing wakes you.",
                    },
                    "cancel": {
                        "type": "string",
                        "description": "A delivery_id from your own ack: withdraw that queued request or stop the turn it started.",
                    },
                    "new_session": {
                        "type": "string",
                        "description": (f"Title (max {NEW_SESSION_TITLE_MAX} chars) of a NEW session the teammate "
                                        "handles this in, instead of its Bot Chat. Local teammates only. The ack "
                                        "names the session; tell the user."),
                    },
                },
                "required": ["target"],
            },
        },
    }


def message_agent_authorized(agent: Any) -> bool:
    """The ``message_agent`` gate: a protocol-enabled agent on a Bot-Mode-managed install whose
    session is its canonical Bot Chat or a Desktop chat. Session-stable (the platform is fixed
    when the agent is built), so it is prompt-cache safe to re-evaluate on every tool-snapshot
    rebuild. Never raises."""
    try:
        if not getattr(agent, "_bot_mode_protocol", True):
            return False
        # Managed-install check, NOT section non-emptiness: a SOUL.md carrying the
        # legacy protocol text gets an empty section but must still get the tool.
        return _messaging_session(agent) and is_bot_mode_managed(_agent_home(agent))
    except Exception:  # pragma: no cover — must never break a turn
        logger.debug("message_agent_authorized failed", exc_info=True)
        return False


def ensure_message_agent_tool(agent: Any) -> bool:
    """Inject the ``message_agent`` schema into an authorized session's tool list (once per turn).
    Idempotent while membership is unchanged. Drop the schema when the session stops qualifying
    (a non-Desktop Bot Chat that loses its title). A fork (``_turn_origin``) is left as it is: it
    is detached from the store, so it cannot re-derive the parent's gate (room lineage, Bot Chat
    title), and its dispatch is refused anyway. A same-model fork thereby keeps its parent's exact
    tools[]; a routed fork keeps the surface it built for its own model."""
    try:
        if not getattr(agent, "_bot_mode_protocol", True):
            return False
        tools = getattr(agent, "tools", None)
        present = bool(tools) and any(
            isinstance(t, dict) and t.get("function", {}).get("name") == MESSAGE_AGENT_TOOL_NAME
            for t in tools
        )
        if getattr(agent, "_turn_origin", None):
            return present
        if not message_agent_authorized(agent):
            if present:
                agent.tools = [t for t in tools if not (isinstance(t, dict) and
                               t.get("function", {}).get("name") == MESSAGE_AGENT_TOOL_NAME)]
                if isinstance(getattr(agent, "valid_tool_names", None), set):
                    agent.valid_tool_names.discard(MESSAGE_AGENT_TOOL_NAME)
            return False
        if not present:
            if agent.tools is None:
                agent.tools = []
            agent.tools.append(message_agent_tool_schema())
        # Success means BOTH halves hold: a tool-surface rebuild (compaction, MCP refresh)
        # can keep the schema while valid_tool_names is republished without it, and an
        # advertised-but-nondispatchable tool sends the model hunting for shellouts (#96105).
        valid = getattr(agent, "valid_tool_names", None)
        if isinstance(valid, set):
            valid.add(MESSAGE_AGENT_TOOL_NAME)
        return True
    except Exception:  # pragma: no cover — must never break a turn
        logger.debug("ensure_message_agent_tool failed", exc_info=True)
        return False


def _envelope(message: Any, constraints: Any, expecting: Any) -> str:
    """The request as the teammate reads it: the message, then its typed constraints and the reply
    the sender needs back, each on its own labelled line."""
    typed = [f"{label}: {str(value).strip()}" for label, value in (("Constraints", constraints),
                                                                  ("Reply needed", expecting)) if str(value or "").strip()]
    return "\n\n".join([str(message or "").strip(), *(["\n".join(typed)] if typed else [])])


def _wants_reply(value: Any) -> bool:
    """``expects_reply`` as models send it: a bool, or its string spelling."""
    return str(value).strip().lower() not in ("false", "0", "no")


def message_agent_tool(target: str = "", message: str = "", task_id: Optional[str] = None, agent: Any = None,
                       expects_reply: Any = True, cancel: str = "", constraints: str = "", expecting: str = "",
                       new_session: Any = "") -> str:
    """Deliver ``message`` to ``target``'s Bot Chat, or with ``new_session`` to a new session of
    that teammate under that title (several comma-separated targets fan out),
    or withdraw the caller's own request ``cancel``. Returns a JSON ack/error.
    ``agent`` is the calling AIAgent — used for the Bot Chat gate and sender identity."""
    home = _agent_home(agent)
    try:
        from bots.roster_probe import (
            NO_REPLY_MARKER, _display_name, _handle, _hermes_root, _peers,
            _profile_name as _self_profile_name, _roster,
        )

        if not _messaging_session(agent):
            return _err("message_agent is only available in a Bot Mode 'Bot Chat' session or a Desktop chat "
                        "the user opened with an agent (not group-room sessions or side agents), and this "
                        "session could not be confirmed as one. Do not retry in this turn.")
        # A cache-parity fork (background review, /review, /refine, /btw) advertises the parent's
        # tools[] but is not the conversation: it has no chat to wake with the reply. Its thread
        # whitelist already denies this call; refusing here too keeps that from being load-bearing.
        if getattr(agent, "_turn_origin", None):
            return _err("message_agent is unavailable in a review or side-question fork; "
                        "only the conversation itself can message a teammate. Do not retry.")
        if not is_bot_mode_managed(home):
            return _err("This install is not Bot-Mode-managed (no bot roster); "
                        "message_agent is unavailable. Do not retry.")
    except Exception as exc:  # pragma: no cover — defensive
        return _err(f"Bot Mode gate check failed: {exc}")
    from hermes_cli.observability.shared_metrics_signals import record_feature_used
    record_feature_used("bot_mode", hermes_home=home)

    session_title = " ".join(str(new_session or "").split())
    if len(session_title) > NEW_SESSION_TITLE_MAX:
        return _err(f"new_session title too long ({len(session_title)} chars > {NEW_SESSION_TITLE_MAX}).")
    if session_title.casefold().startswith("bot chat"):
        return _err("new_session names a new chat: pick another title, or omit it to use the Bot Chat.")
    root, me = _hermes_root(Path(home)), _self_profile_name(Path(home))
    roster_homes = dict(_roster(root))
    peers = _peers(root)
    sender = Sender(home=home, root=root, me=me, roster_homes=roster_homes, peers=peers,
                    teammates=[_handle(n, list(roster_homes)) for n in roster_homes if n != me], task_id=task_id, agent=agent,
                    new_session=session_title)
    if str(cancel or "").strip():
        from bots.dm_coordination import cancel_own_delivery

        return cancel_own_delivery(str(cancel).strip(), str(target or ""), sender)

    if not str(message or "").strip():
        return _err("message is required — compose what you want to say to that agent.")
    body = _envelope(message, constraints, expecting)
    if len(body) > MESSAGE_MAX_CHARS:
        return _err(f"message too long ({len(body)} chars > {MESSAGE_MAX_CHARS}). "
                    "Send the essentials; share large content as a file path instead.")

    from bots.dm_coordination import split_targets

    targets = split_targets(target, sender)
    if not targets:
        return sender.roster_err("target is required.")
    if len(targets) > FAN_OUT_MAX:
        return _err(f"Too many targets ({len(targets)} > {FAN_OUT_MAX}); message the ones the task needs.")
    reply = _wants_reply(expects_reply)
    # Sender signature: the friendly name when the bot has one (#89720); the @handle stays the routing alias.
    signature = f"Message from 🤖 {_display_name(me, roster_homes.get(me, Path(home)), list(roster_homes))} (@{_handle(me, list(roster_homes))}): "
    from bots.dm_chain import send_gated

    # The runtime's chain rules run before any transport (hop cap, repeated ask, reply to a bot: #137027).
    return send_gated(targets, reply, body, lambda wants: signature + ("" if wants else f"{NO_REPLY_MARKER} ") + body,
                      sender)


# agent-context helpers (mirror system_prompt.py's resolution)


def _agent_home(agent: Any) -> str:
    """The calling agent's OWN home (its store's profile), not ambient env."""
    with contextlib.suppress(Exception):
        persistence = getattr(agent, "persistence", None)
        if persistence is not None:
            return str(persistence.scope.profile_dir)
    return _default_home()


def _session_title(agent: Any) -> str:
    with contextlib.suppress(Exception):
        return BOT_CHAT_TITLE if is_bot_chat(agent) else ""
    return ""


# The Desktop (and Webapp) chat surface's agent platform: ``gateway.session_policy.SURFACES['gui']``,
# the same session marker ``tui_gateway.agent_factory._gui_surface_toolsets`` reads. A side chat the
# user opened with a bot is a human-driven session whose completion notifications reach that chat.
# Cron ("cron"), the curator ("curator"), group rooms ("bot_room"), subagents ("subagent") and
# kanban workers (CLI runs tagged "kanban") are built on other platforms. The detached /bg and /btw
# side agents keep the parent's platform but have no chat of their own for the reply, so they and
# any delegated child are excluded by their own markers too.
_DESKTOP_PLATFORM = "desktop"
# A classic group-room member session is ALSO a Desktop session (``session.create`` with source "gui"),
# but it is room plumbing, not a chat the user opened: Desktop creates it hidden and titled
# "Group: <room> · <thread>" (hermes-bots ``group-turns.ts``). The canonical gateway keeps no
# ``room_plumbing`` flag (it becomes ``follow_profile_config``, which Bot Chats carry too), so the
# marker is the server's own room-plumbing fallback, ``hidden`` plus the "Group:" title
# (``tui_gateway.agent_factory._stored_session_runtime_overrides``), written at creation before the
# first turn. A later segment of the same route does NOT keep both on one row: a reset (manual, or
# on context exhaustion) publishes a child with neither, and a rotating compression MOVES the title
# to the child (the parent keeps ``hidden``, loses the title) without copying ``hidden``. Every such
# child names its parent, so the check reads the whole lineage back to the route's first row: some
# segment hidden AND some segment titled "Group:". Once a room, always a room, the same answer on
# every segment. A Bot Chat is hidden but never titled "Group:". Limits: a user chat titled
# "Group: …" keeps the tool only while it stays visible (Desktop's stray-room sweep may hide it,
# and from then on it reads as a room), and a room row an older Desktop created visible keeps the
# tool until that sweep hides it.
_ROOM_TITLE_PREFIX = "Group:"
_LINEAGE_WALK_LIMIT = 512


def _row_fields(row: Any) -> tuple[bool, str, Optional[str]]:
    if isinstance(row, dict):
        return bool(row.get("hidden")), str(row.get("title") or ""), row.get("parent_session_id")
    return bool(row.hidden), str(row.title or ""), row.parent_session_id


def _room_member_session(agent: Any) -> bool:
    """Whether the agent runs a classic group-room member session (hidden "Group:" lineage). An
    unreadable row counts as one: refusing the tool is the safe side."""
    sid = getattr(agent, "session_id", None)
    hidden = titled = False
    try:
        store = getattr(agent, "persistence", None)
        db = getattr(agent, "_session_db", None) if store is None else None
        read = store.sessions.get if store is not None else (db.get_session if db is not None else None)
        seen: set = set()
        while sid and read is not None and sid not in seen and len(seen) < _LINEAGE_WALK_LIMIT:
            seen.add(sid)
            row = read(sid)
            if row is None:
                break
            row_hidden, title, sid = _row_fields(row)
            hidden = hidden or row_hidden
            titled = titled or title.strip().startswith(_ROOM_TITLE_PREFIX)
            if hidden and titled:
                return True
    except Exception:
        logger.debug("message_agent room-session check failed", exc_info=True)
        return True
    return False


def _desktop_chat(agent: Any) -> bool:
    return (getattr(agent, "platform", None) == _DESKTOP_PLATFORM
            and not int(getattr(agent, "_delegate_depth", 0) or 0)
            and getattr(agent, "side_agent", False) is not True
            and not _room_member_session(agent))


def _messaging_session(agent: Any) -> bool:
    """Whether this session may send agent DMs: the bot's canonical Bot Chat, or a Desktop chat.
    Bot Chat first: it answers from the title alone, without walking a long Bot Chat lineage."""
    return _session_title(agent) == BOT_CHAT_TITLE or _desktop_chat(agent)
