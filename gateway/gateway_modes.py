"""Persistent /maintenance and /norespon mode gates for the gateway."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

from utils import atomic_json_write

logger = logging.getLogger("gateway.run")

_DEFAULT_MAINTENANCE_MSG = "🔧 Maaf, Jarvis sedang dalam mode maintenance. Coba lagi nanti ya."


def _modes_file() -> Path:
    from gateway.run import _hermes_home
    return Path(_hermes_home) / "gateway_modes.json"


def load_modes() -> dict[str, Any]:
    path = _modes_file()
    base: dict[str, Any] = {
        "maintenance": False,
        "maintenance_message": _DEFAULT_MAINTENANCE_MSG,
        "norespon_global": False,
        "norespon_chats": [],
    }
    try:
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(raw, dict):
                base.update(raw)
    except (OSError, ValueError) as exc:
        logger.warning("Failed to read %s: %s", path, exc)
    if not isinstance(base.get("norespon_chats"), list):
        base["norespon_chats"] = []
    return base


def save_modes(data: dict[str, Any]) -> None:
    atomic_json_write(_modes_file(), data)


def is_owner_event(runner: Any, event: Any, source: Any) -> bool:
    """Return True if *event* was sent by the bot owner."""
    platform = getattr(getattr(source, "platform", None), "value", "")
    if platform == "whatsapp":
        meta = getattr(event, "metadata", None) or {}
        if meta.get("whatsapp_from_owner"):
            return True
        raw = getattr(event, "raw_message", None)
        if isinstance(raw, dict) and raw.get("fromOwner"):
            return True
        return False
    # Non-WhatsApp platforms: fall back to Hermes slash access policy.
    try:
        return runner._check_slash_access(source, "maintenance") is None
    except (AttributeError, TypeError, KeyError):
        logger.debug("owner check unavailable for %s", platform, exc_info=True)
        return False


def check_mode_gate(runner: Any, event: Any, source: Any, is_internal: bool) -> Optional[str]:
    """Return a short-circuit reply ('' for silent drop, str for notice) or None to proceed."""
    if is_internal:
        return None

    cmd_name = None
    try:
        raw_cmd = event.get_command()
        if raw_cmd:
            from hermes_cli.commands import resolve_command
            cmd_def = resolve_command(raw_cmd)
            cmd_name = cmd_def.name if cmd_def else raw_cmd.lstrip("/").lower()
    except (AttributeError, ImportError, TypeError):
        logger.debug("mode gate could not resolve the command", exc_info=True)

    # Always let /maintenance and /norespon reach their handlers (handlers enforce owner check).
    if cmd_name in ("maintenance", "norespon"):
        return None

    modes = load_modes()
    chat_id = str(getattr(source, "chat_id", "") or "")

    if modes.get("norespon_global") or (chat_id and chat_id in modes.get("norespon_chats", [])):
        logger.info("Gateway turn silenced by /norespon (chat=%s)", chat_id or "unknown")
        return ""

    if modes.get("maintenance"):
        if is_owner_event(runner, event, source):
            return None
        logger.info("Gateway turn blocked by /maintenance (chat=%s)", chat_id or "unknown")
        return str(modes.get("maintenance_message") or _DEFAULT_MAINTENANCE_MSG)

    return None
