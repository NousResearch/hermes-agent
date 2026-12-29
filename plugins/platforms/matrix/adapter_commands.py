"""Advertise Hermes slash commands to Matrix clients that implement MSC4391
(simplified in-room bot commands).

A bot publishes one ``org.matrix.msc4391.command_description`` state event per command
(state_key = padded base64 sha256(command + mxid)); clients merge them into their ``/``
autocomplete and send invocations back as ``m.room.message`` content carrying an
``org.matrix.msc4391.command`` block next to the textual ``body``.

Hermes' gateway commands take free-form text arguments, so each command with an
``args_hint`` gets ONE optional string parameter marked as the maunium tail parameter
(``fi.mau.tail_parameter``) — clients then render a single text field holding the rest
of the line instead of trying to parse positional words.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
from typing import Any, Iterable

logger = logging.getLogger(__name__)

COMMAND_DESCRIPTION_EVENT = "org.matrix.msc4391.command_description"
COMMAND_FIELD = "org.matrix.msc4391.command"
STABLE_COMMAND_DESCRIPTION_EVENT = "m.bot.command_description"
STABLE_COMMAND_FIELD = "m.bot.command"

TAIL_PARAMETER = "args"
_DESCRIPTION_LIMIT = 160
# Pace state-event writes so a first publish of ~200 commands doesn't trip homeserver limits.
_SEND_PACE_SECONDS = 0.05
# Internal ack and Telegram-only commands: advertising them in a picker is noise.
_SKIP_COMMANDS = frozenset({"start", "topic"})


def command_state_key(command: str, mxid: str) -> str:
    """Padded base64 SHA-256 of ``command + mxid`` (MSC4391 invariant)."""
    digest = hashlib.sha256(f"{command}{mxid}".encode()).digest()
    return base64.b64encode(digest).decode("ascii")


def _m_text(body: str) -> dict[str, Any]:
    return {"m.text": [{"body": body}]}


def _clip(text: str) -> str:
    """First line, trimmed to the description budget."""
    line = (text or "").strip().splitlines()[0].strip() if (text or "").strip() else ""
    if len(line) <= _DESCRIPTION_LIMIT:
        return line
    return line[: _DESCRIPTION_LIMIT - 1].rstrip() + "…"


def _command_content(name: str, description: str, args_hint: str, aliases: list[str]) -> dict[str, Any]:
    content: dict[str, Any] = {"command": name, "description": _m_text(_clip(description))}
    if aliases:
        content["aliases"] = list(aliases)
    hint = (args_hint or "").strip()
    if hint:
        content["parameters"] = [{
            "key": TAIL_PARAMETER,
            "schema": {"schema_type": "primitive", "type": "string"},
            "description": _m_text(_clip(hint)),
            "optional": True,
        }]
        content["fi.mau.tail_parameter"] = TAIL_PARAMETER
    return content


def _plugin_command_entries() -> list[tuple[str, str, str]]:
    try:
        from hermes_cli.commands import _iter_plugin_command_entries
        return [(str(n), str(d or ""), str(h or "")) for n, d, h in _iter_plugin_command_entries()]
    except Exception:
        logger.debug("Matrix: plugin command entries unavailable", exc_info=True)
        return []


def _skill_command_entries() -> list[tuple[str, str]]:
    try:
        from agent.skill_commands import get_skill_commands
        commands = get_skill_commands() or {}
    except Exception:
        logger.debug("Matrix: skill command entries unavailable", exc_info=True)
        return []
    entries: list[tuple[str, str]] = []
    for key, info in commands.items():
        name = str(key).lstrip("/")
        if not name:
            continue
        description = info.get("description", "") if isinstance(info, dict) else ""
        entries.append((name, str(description or "")))
    return entries


def build_command_contents() -> dict[str, dict[str, Any]]:
    """``{command: content}`` for every Hermes slash command available in the gateway."""
    try:
        from hermes_cli.commands import COMMAND_REGISTRY
    except Exception:
        logger.debug("Matrix: command registry unavailable", exc_info=True)
        return {}
    contents: dict[str, dict[str, Any]] = {}
    for cmd in COMMAND_REGISTRY:
        if cmd.cli_only and not cmd.gateway_config_gate:
            continue
        if cmd.name in _SKIP_COMMANDS:
            continue
        try:
            description = cmd.describe()
        except Exception:
            description = cmd.description
        contents[cmd.name] = _command_content(cmd.name, description, cmd.args_hint or "", list(cmd.aliases))
    for name, description, hint in _plugin_command_entries():
        if name in contents or name in _SKIP_COMMANDS:
            continue
        contents[name] = _command_content(name, description, hint, [])
    for name, description in _skill_command_entries():
        if name in contents:
            continue
        contents[name] = _command_content(name, description, "", [])
    return contents


def desired_state(contents: dict[str, dict[str, Any]], mxid: str) -> dict[str, dict[str, Any]]:
    """``{state_key: content}`` keyed the way MSC4391 requires for *mxid*."""
    return {command_state_key(name, mxid): content for name, content in contents.items()}


def _event_type(event: Any) -> str:
    value = event.get("type") if isinstance(event, dict) else getattr(event, "type", None)
    return str(value or "")


def _event_sender(event: Any) -> str:
    value = event.get("sender") if isinstance(event, dict) else getattr(event, "sender", None)
    return str(value or "")


def _event_state_key(event: Any) -> str | None:
    if isinstance(event, dict):
        return event.get("state_key")
    state_key = getattr(event, "state_key", None)
    return None if state_key is None else str(state_key)


def _event_content(event: Any) -> Any:
    content = event.get("content") if isinstance(event, dict) else getattr(event, "content", None)
    if content is not None and not isinstance(content, (dict, list)) and hasattr(content, "serialize"):
        content = content.serialize()
    return content


async def sync_room_commands(client: Any, room_id: str, mxid: str, desired: dict[str, dict[str, Any]]) -> tuple[int, int]:
    """Bring one room's command descriptions in line with *desired*. Returns (sent, cleared)."""
    from plugins.platforms.matrix.adapter import RoomID

    state = await client.get_state(RoomID(room_id))
    existing: dict[str, Any] = {}
    for event in state or []:
        if _event_type(event) not in (COMMAND_DESCRIPTION_EVENT, STABLE_COMMAND_DESCRIPTION_EVENT):
            continue
        if _event_sender(event) != mxid:
            continue
        key = _event_state_key(event)
        if key is not None:
            existing[key] = _event_content(event)
    sent = cleared = 0
    for key, content in desired.items():
        if existing.get(key) == content:
            continue
        await client.send_state_event(RoomID(room_id), COMMAND_DESCRIPTION_EVENT, content, state_key=key)
        sent += 1
        await asyncio.sleep(_SEND_PACE_SECONDS)
    for key, content in existing.items():
        if key in desired or not content:
            continue
        # Empty content hides the command in clients (and keeps the state key's history clean).
        await client.send_state_event(RoomID(room_id), COMMAND_DESCRIPTION_EVENT, {}, state_key=key)
        cleared += 1
        await asyncio.sleep(_SEND_PACE_SECONDS)
    return sent, cleared


async def publish_bot_commands(adapter: Any, room_ids: Iterable[str] | None = None) -> None:
    """Publish/refresh Hermes command descriptions in the given (default: joined) rooms."""
    client = getattr(adapter, "_client", None)
    mxid = getattr(adapter, "_user_id", "") or ""
    if client is None or not mxid:
        return
    contents = build_command_contents()
    if not contents:
        return
    desired = desired_state(contents, mxid)
    rooms = [str(r) for r in (room_ids if room_ids is not None else getattr(adapter, "_joined_rooms", ()) or ()) if r]
    total_sent = total_cleared = failed = 0
    for room_id in rooms:
        try:
            sent, cleared = await sync_room_commands(client, room_id, mxid, desired)
        except Exception as exc:
            failed += 1
            logger.debug("Matrix: bot command publish failed for %s: %s", room_id, exc)
            continue
        total_sent += sent
        total_cleared += cleared
    if total_sent or total_cleared:
        logger.info(
            "Matrix: bot commands published — %d state event(s) sent, %d cleared across %d room(s)",
            total_sent, total_cleared, len(rooms))
    else:
        logger.debug(
            "Matrix: bot commands already up to date in %d room(s) (%d room(s) failed)", len(rooms), failed)


def _resolve_command_name(name: str) -> str | None:
    from plugins.platforms.matrix.adapter import _resolve_matrix_bang_command
    return _resolve_matrix_bang_command(name)


def _value_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return " ".join(part for part in (_value_text(item) for item in value) if part)
    if isinstance(value, dict):
        # Room/event references: {"id": "!room:server", "via": [...], "type": "room_id"}
        if isinstance(value.get("id"), str):
            return value["id"]
        return " ".join(part for part in (_value_text(item) for item in value.values()) if part)
    return str(value)


def _arguments_text(arguments: Any) -> str:
    if not isinstance(arguments, dict):
        return ""
    tail = arguments.get(TAIL_PARAMETER)
    if isinstance(tail, str):
        return tail.strip()
    parts = [text for text in (_value_text(value) for value in arguments.values()) if text]
    return " ".join(parts)


def normalize_bot_command(content: Any, body: str) -> str:
    """Rewrite an MSC4391 invocation block into Hermes' ``/command args`` text.

    Clients send ``body`` alongside the structured block; keep the client's own body when it
    already names the same command (it preserves quoting the user typed), otherwise rebuild
    the line from the block. Unknown commands pass through untouched.
    """
    if not isinstance(content, dict) or not isinstance(body, str):
        return body
    block = content.get(COMMAND_FIELD) or content.get(STABLE_COMMAND_FIELD)
    if not isinstance(block, dict):
        return body
    command = block.get("command")
    if not isinstance(command, str) or not command.strip():
        return body
    resolved = _resolve_command_name(command.strip())
    if resolved is None:
        return body
    if body.startswith("/"):
        head = body[1:].split(None, 1)[0] if body[1:].strip() else ""
        if head and _resolve_command_name(head) == resolved:
            return body
    arguments = _arguments_text(block.get("arguments"))
    return f"/{resolved} {arguments}".rstrip() if arguments else f"/{resolved}"
