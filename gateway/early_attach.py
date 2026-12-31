"""Desktop, CLI and TUI attach while the chat platforms are still logging in.

The start keeps its order: logins, then replays, queues and notices, then ``ready``. This only opens the local
session API earlier, for clients that ask for it (``ensure_gateway_runtime(early=True)``): the published state
stays ``starting``, so every other reader waits as before. A chat the previous gateway owes something keeps a
new message queued until the start has replayed what is owed (:func:`replayed`).
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import sys
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

STILL_CONNECTING = ("{what} is still connecting: Hermes started a moment ago and is logging in to its chat platforms. "
                    "Nothing was sent. Try again in a minute.")
NOTICE_KEY = "gateway.still_starting"
# Set while a request of a local client is handled; only such input is held.
client_request: contextvars.ContextVar[bool] = contextvars.ContextVar("early_client_request", default=False)


class _Window:
    def __init__(self) -> None:
        self.owed: dict[str, Optional[frozenset[str]]] = {}  # per agent; None: could not tell, so every chat
        self.held: dict[tuple[str, str], tuple[Any, Any]] = {}
        self.replayed = False


def open_window(runner) -> None:
    """Called once by the start, right before the first login. Never delays it."""
    if getattr(runner, "session_api", None) is None or getattr(runner, "session_authorities", None) is None:
        return
    runner.early_attach = window = _Window()
    runner._retain_background_task(asyncio.create_task(_publish(runner, window), name="early-attach"))


async def _publish(runner, window: _Window) -> None:
    from gateway.run_runtime import SESSION_CAPABILITIES
    try:
        window.owed = await asyncio.to_thread(owed_chats, runner)
    except Exception:  # health: allow BLE001 -- without the list nobody attaches early: clients wait for ready
        logger.warning("Local clients attach only once the gateway is ready", exc_info=True)
        return
    if not window.replayed:
        runner.session_runtime_descriptor["early_attach"] = list(SESSION_CAPABILITIES)
        logger.info("Local clients can attach; chat platforms are still logging in")


def is_open(runner) -> bool:
    """Whether local clients are served although the gateway is not ready yet."""
    descriptor = getattr(runner, "session_runtime_descriptor", None) or {}
    return (descriptor.get("state") == "starting" and "early_attach" in descriptor
            and not getattr(runner, "_draining", False))


def logging_in(runner) -> bool:
    """:func:`is_open` while the bots are not there yet."""
    return is_open(runner) and not getattr(runner, "_running", False)


def admits(runner, scope) -> bool:
    """:func:`is_open` for a request that carries a local client's ticket. Every other one (a browser, a health
    probe) gets the answer of a gateway that is not ready."""
    from hermes_cli.dashboard_auth.native_http import HEADER
    from hermes_cli.gateway_client import GATEWAY_WS_TICKET_PREFIX
    if not is_open(runner):
        return False
    headers = dict(scope.get("headers") or ())
    if b"origin" in headers:
        return False
    if scope["type"] == "http":  # an empty pool slot has no local client; its claim waits for ready
        return HEADER.encode() in headers and scope.get("path") != "/api/pool/claim"
    return (scope.get("path") == "/api/ws"
            and GATEWAY_WS_TICKET_PREFIX.encode() in headers.get(b"sec-websocket-protocol", b""))


def owed_chats(runner) -> dict[str, Optional[frozenset[str]]]:
    """Blocking, read-only. Per agent the chats (by queue owner) for which the start still has work: queue rows,
    saved unsent messages, handoffs, resumable turns, background results, and every chat of a chat platform, whose
    owed answers need its bot. None for an agent where a read failed or the owner of a result is unknown."""
    from gateway.config import Platform
    from gateway.session_authorities import owner_scope, serving_authorities
    from gateway.session_persistence import authority_persistence
    from terminal_backends.process_registry import process_registry
    store, by_home = runner.session_store, {}
    results = [*process_registry.pending_watchers, *list(process_registry.completion_queue.queue)]
    keys = {str(result.get("session_key") or "") for result in results if isinstance(result, dict)}
    ids = {str(result.get(key) or "") for result in results if isinstance(result, dict)
           for key in ("parent_session_id", "origin_session_id", "origin_ui_session_id")}
    for entry in store.list_sessions():
        if (entry.platform != Platform.LOCAL or entry.resume_pending or entry.active_turn_token
                or entry.session_key in keys):
            handle = store._persistence_for_key(entry.session_key)
            by_home.setdefault(getattr(getattr(handle, "scope", None), "hermes_home_key", None), set()).add(entry.session_id)
    owed: dict[str, Optional[frozenset[str]]] = {}
    for authority in serving_authorities(runner):
        owed[authority.profile_id] = None
        try:
            with owner_scope(authority):
                saved = authority_persistence(authority)
                # A second agent's results are only read after the logins: whose they are is unknown until then.
                if authority is not runner.session_authorities.launch and saved.coordination.has_replayable_completions():
                    continue
                chats = by_home.get(saved.scope.hermes_home_key, set()) | by_home.get(None, set()) | ids
                chats |= {row.session_id for row in saved.coordination.list_pending_handoffs()}
                for path in (Path(authority.profile_id) / "pending_messages").glob("*.json"):
                    data = json.loads(path.read_text(encoding="utf-8-sig")).get("data")
                    chats.add(str((data if isinstance(data, dict) else {}).get("session_id") or ""))
                owed[authority.profile_id] = (
                    saved.admissions.pending_targets(statuses=frozenset({"queued", "started", "unknown"}))
                    | {authority.logical_owner(chat) for chat in chats if chat})
        except Exception:  # health: allow BLE001 -- unknown means owed: that agent's chats wait for the replay
            logger.warning("Could not tell what %s owes; its chats wait for the start", authority.profile_id, exc_info=True)
    return owed


def holds(authority, ref) -> bool:
    """Whether *ref*'s queue has to wait for the replay. Tells its viewers once."""
    window = getattr(authority.runner, "early_attach", None)
    if window is None or window.replayed:
        return False
    key = (authority.profile_id, ref.session_id)
    if not (client_request.get() or key in window.held):
        return False
    owed = window.owed.get(authority.profile_id)
    if owed is not None and ref.session_id not in owed:
        return False
    if key not in window.held:
        from agent.i18n import t
        window.held[key] = (authority, ref)
        authority.sessions[ref.session_id].event_stream.publish(
            ref.session_id, {"text": t("gateway.busy.still_starting"), "level": "info", "kind": "sticky", "key": NOTICE_KEY},
            event_type="notification.show")
    return True


def replayed(runner) -> None:
    """Called once by the start, right after it replayed the saved messages: held chats run now."""
    from gateway.session_authorities import owner_scope
    window = getattr(runner, "early_attach", None)
    if window is None:
        return
    window.replayed = True
    for authority, ref in window.held.values():
        with owner_scope(authority):
            if (live := authority.sessions.get(ref.session_id)) is not None:
                live.event_stream.publish(ref.session_id, {"key": NOTICE_KEY}, event_type="notification.clear")
                authority._schedule(ref)


def still_connecting(platform: Any = None) -> Optional[str]:
    """What a tool answers while the bot it needs (*platform*; any when None) has not logged in yet, else None."""
    module = sys.modules.get("gateway.run")  # absent outside the gateway
    runner = module._gateway_runner_ref() if module is not None else None
    if not logging_in(runner):
        return None
    return STILL_CONNECTING.format(what=str(getattr(platform, "value", platform) or "The chat platform").capitalize())
