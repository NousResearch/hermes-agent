"""toolset_rbac stage-1 gate for the api_server HTTP listener (Req 6/11, design §11).

The api_server surface authenticates one profile bearer token (or a room-member grant JWT)
and carries no per-user identity, so an active ``toolset_rbac`` block closes it fail-closed:
no agent toolsets are built, no role and no owner fallback apply (``api_server`` is a closed
surface in stage 1). The wrapped routes answer 403 before any run/job/session state is touched.

``POST /api/cron/fire`` is deliberately NOT closed: its NAS-minted fire token authenticates
the scheduler itself (Req 10a) and the handler verifies it, so it stays the only execution
door under gating — a missing or invalid token is denied by that route's own 401.
"""

from __future__ import annotations

import logging
from typing import Any

try:
    from aiohttp import web
except ImportError:  # pragma: no cover - the listener only starts with aiohttp installed
    web = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# Exact (method, path) rows closed under gating. The chat-turn family ("/v1/chat" in the
# stage-1 list) covers every raw-input agent door on this listener: chat completions, the
# Responses API and the session-chat turns.
_CLOSED_EXACT = frozenset({
    ("POST", "/v1/chat/completions"),
    ("POST", "/v1/responses"),
    ("POST", "/api/sessions/{session_id}/chat"),
    ("POST", "/api/sessions/{session_id}/chat/stream"),
    ("GET", "/v1/toolsets"),
})
# Path-prefix families: the /v1/runs lifecycle (create, status, events, approval, clarify,
# steer, resolve-unknown, stop, cancel), the /api/jobs CRUD and the hosted-room member
# control plane (Req 6 closes Hosted Rooms as well).
_CLOSED_PREFIXES = ("/v1/runs", "/api/jobs", "/v1/room-members")

_CLOSED_ERROR = "This API surface is disabled while the toolset_rbac policy is active."


def closed_route(method: str, path: str) -> bool:
    """True when ``(method, path)`` is a stage-1 closed api_server route."""
    return ((method, path) in _CLOSED_EXACT
            or any(path == prefix or path.startswith(prefix + "/") for prefix in _CLOSED_PREFIXES))


def _config_gate(config: Any) -> tuple:
    """``(closes, warned)``: whether *config* closes the api_server surface, and whether the
    policy load already warned for it (a rejected block or a loader failure is the one WARN)."""
    from gateway.toolset_access import load_policy_from_config
    try:
        policy = load_policy_from_config(config)
    except Exception:
        logger.warning("toolset_rbac policy unavailable; denying api_server request", exc_info=True)
        return True, True
    if policy is None:
        return False, False
    return True, bool(policy.invalid)


def config_closes_surface(config: Any) -> bool:
    """True when an active ``toolset_rbac`` block closes the api_server surface (Req 6/11).

    Fail-closed (Req 3): a present-but-empty or invalid block counts as active, and so does a
    config the policy loader cannot parse. *config* is the mapping the caller already resolved
    in the target profile's scope.
    """
    return _config_gate(config)[0]


def gateway_config_readable() -> bool:
    """True when the active gateway config.yaml can be read and parsed.

    ``gateway.run._load_gateway_config`` fails open (``{}`` or last-known-good) for every
    runtime caller, so the backstop cannot read that answer as "gating off": the same user
    layer is read here through the strict effective loader (``fail_closed=True``), and a
    parse failure the config layer recorded for the active path counts as unreadable too.
    """
    from gateway.run import _gateway_config_home
    from hermes_cli.config_read_errors import get_active_config_parse_failure
    if get_active_config_parse_failure() is not None:
        return False
    try:
        from hermes_cli.config_effective import load_user_config_effective
        load_user_config_effective(_gateway_config_home() / 'config.yaml', fail_closed=True, backup=False)
    except (Exception, SystemExit):  # health: allow BLE001 -- an unreadable config is ACTIVE gating (fail-closed)
        return False
    return True


def agent_build_denied(config: Any) -> bool:
    """``_create_agent`` backstop decision (Req 6/11).

    An unreadable or unparseable profile config counts as ACTIVE gating (fail-closed, like the
    route gate and the room policy), and so does any active ``toolset_rbac`` block.
    """
    return config_closes_surface(config) or not gateway_config_readable()


def _request_denied_state() -> tuple:
    """``(denied, warned)`` for one HTTP request: reads the request's profile config.

    The profile-prefix middleware has already entered the request's profile scope, so
    ``load_config()`` resolves that profile's ``toolset_rbac`` block, never the launch
    profile's.
    """
    try:
        from hermes_cli.config import load_config
        config = load_config() or {}
    except Exception:
        logger.warning("toolset_rbac policy unavailable; denying api_server request", exc_info=True)
        return True, True
    return _config_gate(config)


def request_denied() -> bool:
    """``config_closes_surface`` for an HTTP handler (bool API; ``_request_denied_state`` carries
    whether the deny WARN was already logged by the policy load)."""
    return _request_denied_state()[0]


def closed_response(*, warned: bool = False) -> web.Response:
    """The uniform 403 of a closed api_server route.

    The deny WARN is logged here for a valid active block; when the gate already warned for this
    request (rejected block, loader failure) that WARN is the one WARN (I1).
    """
    if not warned:
        logger.warning("toolset_rbac deny: api_server surface closed in stage 1 (surface=api_server subject=-)")
    return web.json_response({"error": _CLOSED_ERROR, "code": "toolset_rbac_stage1_closed"}, status=403)


def gated_route(method: str, path: str, handler) -> tuple:
    """Wrap one ``_http_route_table`` row with the stage-1 closed-surface check.

    The check runs before the handler's own auth: with gating active the whole surface is
    closed for every caller, so the answer does not depend on credentials. Without a
    ``toolset_rbac`` block the row is returned untouched (Req 2: behaviour exactly as today).
    """
    if not closed_route(method, path):
        return (method, path, handler)

    async def _gated(request):
        denied, warned = _request_denied_state()
        if denied:
            return closed_response(warned=warned)
        return await handler(request)

    return (method, path, _gated)
