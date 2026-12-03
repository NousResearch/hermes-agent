"""Standalone ``hermes serve`` / ``hermes dashboard``: each client ``/api/ws`` socket piped to the gateway.

A standalone backend (no composed session authority, not a Desktop-owned backend) runs every chat turn
in its own process, beside the gateway that owns the same home. With the switch on, the socket the
upgrade gate accepted is relayed instead to that gateway's ticketed ``/api/ws``: the gateway admits and
runs every turn, and nothing is dispatched here. There is no fallback to a local turn: a gateway that
cannot be reached refuses the socket with a named reason, in the log and on ``/api/status``.

Switch: env ``HERMES_SERVE_SESSIONS`` (``gateway`` | ``legacy``) wins when non-empty, else config
``dashboard.sessions`` (a runtime-read key, ``config_runtime_keys``; unset = ``legacy``). ``legacy`` keeps the
in-process dispatcher. An old Desktop shell's local pool backend always keeps it.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from pathlib import Path
from typing import Any

_log = logging.getLogger("hermes_cli.web_server")

SWITCH_ENV = "HERMES_SERVE_SESSIONS"
LEGACY, GATEWAY = "legacy", "gateway"
#: The gateway could not be reached (refused, not started, no ticket, dial failed): nothing ran here.
CLOSE_GATEWAY_UNAVAILABLE = 4513
#: The gateway socket ended without a close frame (1006) or with a code a server may not send.
CLOSE_GATEWAY_LOST = 4514
_UNSENDABLE = frozenset({1005, 1006, 1015})


def sessions_mode() -> str:
    """``gateway`` or ``legacy``: the env switch when set, else ``dashboard.sessions``; junk is legacy."""
    raw = os.environ.get(SWITCH_ENV, "").strip().lower()
    if not raw:
        from hermes_cli.config import load_config
        try:
            section = load_config().get("dashboard")
        except Exception:  # health: allow BLE001 -- an unreadable config must never stop the backend's startup
            _log.warning("dashboard.sessions unreadable; using legacy", exc_info=True)
            return LEGACY
        raw = str((section.get("sessions") if isinstance(section, dict) else None) or LEGACY).strip().lower()
    if raw not in {LEGACY, GATEWAY}:
        _log.warning("%s / dashboard.sessions=%r is not gateway or legacy; using legacy", SWITCH_ENV, raw)
        return LEGACY
    return raw


def desktop_pool_backend() -> bool:
    """The local backend an old Desktop shell spawned on its own machine (``HERMES_DESKTOP=1`` plus the
    per-spawn ``HERMES_DASHBOARD_SESSION_TOKEN``): its renderer may speak only the legacy wire, so it
    keeps today's path. Desktop's SSH backend (``serve --isolated --ssh-session-token-file``, no token
    env var) is relayed like any other standalone process (``process_identity.is_desktop_owned_backend``
    covers both)."""
    return os.environ.get("HERMES_DESKTOP") == "1" and os.environ.get("HERMES_DASHBOARD_SESSION_TOKEN", "") != ""


def start_session_relay(app: Any) -> SessionRelay | None:
    """Called by the standalone lifespan: build the relay when the switch says ``gateway`` and this
    process has no session authority of its own and is not a Desktop pool backend."""
    if getattr(app.state, "session_authority", None) is not None or getattr(app.state, "gateway_runner", None):
        return None
    if desktop_pool_backend() or sessions_mode() != GATEWAY:
        return None
    from hermes_constants import get_hermes_home
    relay = app.state.session_relay = SessionRelay(Path(get_hermes_home()))
    return relay


class GatewayUnavailable(RuntimeError):
    """No gateway socket for this home. ``reason`` is a bounded code; ``detail`` a repair hint."""

    def __init__(self, reason: str, detail: str | None = None):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason, self.detail = reason, detail


def ticket_subject(identity: dict | None) -> str | None:
    """The principal the ticket names, by ``_mutate_via_gateway_owner``'s rule: a sign-in that is the
    machine owner lets the same-user socket mint natively (None); anyone else is named."""
    if not identity or not identity.get("user_id"):
        return None
    from gateway.owner_identity import host_owner_subject, principal_subject
    # A native grant carries the subject the owner minted (``_session_mutation_context``'s native leg);
    # a sign-in maps through ``principal_subject``.
    subject = (str(identity["user_id"]) if identity.get("provider") == "local"
               else principal_subject({key: identity.get(key) for key in ("user_id", "provider", "issuer")}))
    return None if subject == host_owner_subject() else subject


def _reason_text(text: str) -> str:
    return text.encode("utf-8")[:120].decode("utf-8", "ignore")


def _resolve_gateway(home: Path):
    """Ensure the gateway serving ``home`` (start it if absent, as a client's own start: it ends itself
    once idle); the verdict as ``GatewayDiscovery``."""
    from hermes_cli.gateway_runtime import ensure_gateway_runtime, gateway_profile_home, run_elsewhere_verdict
    if (refused := run_elsewhere_verdict(home)) is not None:  # as given: resolving may lead out of the root
        return refused
    return ensure_gateway_runtime(gateway_profile_home(home), idle_exit=True)


async def dial_gateway(home: Path, subject: str | None):
    """Ensure, mint a host-scoped ticket for ``subject`` and open the gateway's ``/api/ws``."""
    from websockets.asyncio.client import connect

    from hermes_cli.gateway_client import GATEWAY_WS_PROTOCOL, _session_ticket, gateway_ws_target
    from hermes_cli.gateway_runtime import attachable, gateway_profile_home
    from hermes_cli.web_server_boundary import _DESKTOP_ATTACHMENT_WS_MAX_BYTES

    found = await asyncio.to_thread(_resolve_gateway, home)
    if not attachable(found):
        raise GatewayUnavailable(f"gateway_{found.state}:{found.reason_code or 'not_ready'}", found.detail)
    try:
        ticket = await asyncio.to_thread(_session_ticket, gateway_profile_home(home), found.endpoint,
                                         scope="host", subject=subject)
    except (OSError, ValueError) as exc:  # DiscoveryError/GatewayClientError are ValueErrors
        raise GatewayUnavailable("ticket_unavailable", type(exc).__name__) from exc
    url, protocols = gateway_ws_target(found.endpoint, ticket)
    try:
        # Frames the client may send here (``ws_max_size``) must fit the other way too: a whole-history
        # ``session.resume`` answer can be as large as an attachment upload.
        gateway = await connect(url, subprotocols=protocols, open_timeout=10, proxy=None,
                                max_size=_DESKTOP_ATTACHMENT_WS_MAX_BYTES)
    except (OSError, TimeoutError, ValueError) as exc:  # InvalidHandshake is neither: caught below
        raise GatewayUnavailable("dial_failed", type(exc).__name__) from exc
    except Exception as exc:  # health: allow BLE001 -- websockets handshake refusals (403, 1013) have no common base
        raise GatewayUnavailable("dial_refused", type(exc).__name__) from exc
    if gateway.subprotocol != GATEWAY_WS_PROTOCOL:
        await gateway.close()
        raise GatewayUnavailable("protocol_mismatch")
    return gateway


class SessionRelay:
    """One per standalone process: the per-socket pipes to the gateway."""

    def __init__(self, home: Path):
        self.home = home

    def _home_for(self, ws: Any) -> Path:
        profile = (ws.query_params.get("profile") or "").strip()
        if not profile or profile.lower() == "current":
            return self.home
        from fastapi import HTTPException

        from hermes_cli.web_server_profiles import _resolve_profile_dir
        try:
            return Path(_resolve_profile_dir(profile))
        except HTTPException as exc:  # an unknown or invalid name
            raise GatewayUnavailable("profile_unknown", str(exc.detail)) from exc

    async def relay(self, ws: Any, identity: dict | None, subprotocol: str | None) -> None:
        """Accept the client, dial the gateway for its profile and pipe frames both ways until either
        end closes; the closing end's code is passed to the other."""
        await (ws.accept(subprotocol=subprotocol) if subprotocol else ws.accept())
        try:
            gateway = await dial_gateway(self._home_for(ws), ticket_subject(identity))
        except GatewayUnavailable as exc:
            _log.warning("session relay: gateway unavailable for profile=%s: %s",
                         ws.query_params.get("profile") or "current", exc)
            await ws.close(code=CLOSE_GATEWAY_UNAVAILABLE, reason=_reason_text(f"gateway_unavailable: {exc.reason}"))
            return
        try:
            await self._pipe(ws, gateway)
        finally:
            with contextlib.suppress(Exception):  # cancelled mid-pipe (shutdown): never leak the gateway socket
                await asyncio.shield(gateway.close())

    async def _pipe(self, ws: Any, gateway: Any) -> None:
        from websockets.exceptions import ConnectionClosed

        async def client_to_gateway() -> tuple[str, int, str]:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    return "client", int(msg.get("code") or 1000), str(msg.get("reason") or "")
                data = msg.get("text") if msg.get("text") is not None else msg.get("bytes")
                try:
                    await gateway.send(data)  # waits while the gateway's socket is backed up
                except ConnectionClosed:
                    return "gateway", gateway.close_code or 1006, gateway.close_reason or ""

        async def gateway_to_client() -> tuple[str, int, str]:
            with contextlib.suppress(ConnectionClosed):
                async for data in gateway:  # not read again until the client took the last frame
                    await (ws.send_text(data) if isinstance(data, str) else ws.send_bytes(data))
            return "gateway", gateway.close_code or 1006, gateway.close_reason or ""

        tasks = (asyncio.create_task(client_to_gateway()), asyncio.create_task(gateway_to_client()))
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            # Both may finish together (the client echoed the gateway's close): the gateway's end wins.
            side, code, reason = (tasks[1] if tasks[1] in done else tasks[0]).result()
        except Exception as exc:  # health: allow BLE001 -- a broken pipe (client send failed) closes both ends
            side, code, reason = "relay", 1011, type(exc).__name__
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        sendable = code if code not in _UNSENDABLE else (1000 if side == "client" else CLOSE_GATEWAY_LOST)
        _log.debug("session relay: %s closed code=%s", side, code)
        with contextlib.suppress(Exception):
            await gateway.close(code=sendable if side == "client" else 1000, reason=_reason_text(reason))
        if side != "client":
            with contextlib.suppress(Exception):
                await ws.close(code=sendable, reason=_reason_text(reason))
