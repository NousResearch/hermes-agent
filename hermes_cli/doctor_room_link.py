"""``hermes doctor``'s RoomLink readiness rows: can this gateway host a cross-machine Group Chat member?

The home gateway's **New group chat** dialog refuses a member gateway with a reason code when a
requirement is missing (``gateway/session_group_peers.py::room_link``): no usable API server key,
non-durable run storage, an unavailable grant secret, approvals turned off, or no reachable
endpoint. A headless setup otherwise sees those only through the ``groups.capabilities`` RPC.

This read-only check mirrors that order for a home that has started configuring RoomLink
(``API_SERVER_KEY`` or ``gateway.room_link_url`` set) and prints the first missing piece with the
command that fixes it. A machine that never uses cross-machine Group Chats sees no extra rows.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hermes_cli.doctor_report import Finding, check_ok, check_warn, doctor_check


@dataclass(frozen=True)
class ReadinessRow:
    """The readiness verdict; a warning's ``issue`` joins the summary's remaining fixes."""

    kind: str  # "ok" | "warn"
    text: str
    detail: str = ""
    issue: str = ""


def _endpoint_problem(room_link_url: str | None) -> tuple[str | None, str | None]:
    """``(normalized_url, None)`` when the endpoint is valid, else ``(None, problem)``."""
    if not str(room_link_url or "").strip():
        return None, "missing"
    from gateway.hosted_room_peer import HostedRoomPeerError, validate_room_link_url
    try:
        normalized, _ = validate_room_link_url(room_link_url)
    except HostedRoomPeerError as exc:
        return None, str(exc)
    return normalized, None


def evaluate_readiness(
    *,
    api_key: str | None,
    home_writable: bool,
    grant_secret_available: bool,
    approvals_mode: Any,
    room_link_url: str | None,
    api_server_enabled: bool = True,
    yolo_mode: bool = False,
) -> ReadinessRow | None:
    """The first missing RoomLink requirement, in ``room_link()``'s order, or the ready row.

    Returns None when neither ``API_SERVER_KEY`` nor ``gateway.room_link_url`` is configured, so an
    install that never set up cross-machine Group Chats gets no rows.
    """
    if not (api_key or str(room_link_url or "").strip()):
        return None
    from gateway.config import _has_usable_api_server_key
    if not _has_usable_api_server_key(api_key):
        return ReadinessRow(
            "warn",
            "RoomLink member is not ready: API_SERVER_KEY is missing or shorter than 16 characters "
            "(room_link.reason: api_server_required)",
            issue=(
                "Cross-machine Group Chat cannot use this machine (api_server_required). Add a 16+ character "
                "API_SERVER_KEY to this home's .env, then restart the gateway with `hermes gateway restart`."
            ),
        )
    if not api_server_enabled:
        return ReadinessRow(
            "warn",
            "RoomLink member is not ready: the api_server platform is disabled "
            "(room_link.reason: api_server_required)",
            issue=(
                "The api_server platform is disabled, so RoomLink has no listener (api_server_required). "
                "Remove the `platforms.api_server.enabled: false` override (or set it true with "
                "`hermes config set platforms.api_server.enabled true`) and restart the gateway."
            ),
        )
    if not home_writable:
        return ReadinessRow(
            "warn",
            "RoomLink member is not ready: run storage cannot be durable because the Hermes home is not writable "
            "(room_link.reason: durable_run_storage_required)",
            issue=(
                "RoomLink needs durable run storage (durable_run_storage_required), but the Hermes home is not "
                "writable, so runs_idempotency.db cannot be created."
            ),
        )
    if not grant_secret_available:
        return ReadinessRow(
            "warn",
            "RoomLink member is not ready: this home cannot store its RoomLink grant secret "
            "(room_link.reason: gateway_roomlink_secret_unavailable)",
            issue=(
                "The RoomLink grant secret is unavailable (gateway_roomlink_secret_unavailable): make the "
                "Hermes home writable so the gateway can keep its grant secret there."
            ),
        )
    from approval.context import _normalize_approval_mode
    if yolo_mode or _normalize_approval_mode(approvals_mode) == "off":
        if yolo_mode:
            text = ("RoomLink member is not ready: HERMES_YOLO_MODE disables approvals "
                    "(room_link.reason: execution_policy_unsupported)")
            issue = (
                "Cross-machine Group Chat refuses member turns with approvals off (execution_policy_unsupported). "
                "Unset HERMES_YOLO_MODE and restart the gateway."
            )
        else:
            text = ("RoomLink member is not ready: approvals.mode is off "
                    "(room_link.reason: execution_policy_unsupported)")
            issue = (
                "Cross-machine Group Chat refuses member turns with approvals off (execution_policy_unsupported). "
                "Run `hermes config set approvals.mode smart` (or `manual`) and restart the gateway."
            )
        return ReadinessRow("warn", text, issue=issue)
    endpoint, problem = _endpoint_problem(room_link_url)
    if endpoint is None and problem == "missing":
        return ReadinessRow(
            "warn",
            "RoomLink member is not ready: gateway.room_link_url is not set "
            "(room_link.reason: endpoint_required)",
            issue=(
                "Cross-machine Group Chat has no address for this machine (endpoint_required). Set the HTTPS "
                "URL the home computer can reach — `hermes config set gateway.room_link_url "
                "https://<node>.<tailnet>.ts.net[:port]` — then restart the gateway."
            ),
        )
    if endpoint is None:
        return ReadinessRow(
            "warn",
            f"RoomLink member is not ready: gateway.room_link_url is invalid — {problem} "
            "(room_link.reason: endpoint_required)",
            issue=(
                f"gateway.room_link_url is invalid ({problem}); it must be an HTTPS URL the home computer can "
                "reach (endpoint_required)."
            ),
        )
    return ReadinessRow("ok", f"RoomLink member ready: {endpoint}")


def _config() -> dict:
    from hermes_cli.config import load_config_readonly
    return load_config_readonly() or {}


def _home() -> Path:
    from hermes_constants import get_hermes_home
    return Path(get_hermes_home())


def _profile_name(home: Path) -> str:
    from hermes_constants import profile_name_for_home
    return profile_name_for_home(home) or "default"


def _root_room_link_url(root: str) -> str | None:
    from gateway.hosted_room_peer import _room_link_url_from_config
    return _room_link_url_from_config(root)


def _room_link_url(config: dict) -> Any:
    override = os.environ.get("HERMES_ROOM_LINK_URL")
    if override is not None:
        return override
    gateway_cfg = config.get("gateway") if isinstance(config, dict) else None
    own = gateway_cfg.get("room_link_url") if isinstance(gateway_cfg, dict) else None
    if isinstance(own, str) and own.strip():
        return own
    home = _home()
    profile = _profile_name(home)
    if not profile or profile == "default":
        return own
    from hermes_constants import get_default_hermes_root
    root = get_default_hermes_root()
    if Path(root).resolve() == home.resolve():
        return own
    root_url = _root_room_link_url(str(root))
    if not isinstance(root_url, str) or not root_url.strip():
        return own
    return f"{root_url.rstrip('/')}/p/{profile}"


def _approvals_mode(config: dict) -> Any:
    approvals = config.get("approvals") if isinstance(config, dict) else None
    return approvals.get("mode") if isinstance(approvals, dict) else None


def _api_server_enabled() -> bool:
    """Whether the gateway config keeps the api_server platform enabled (it gates RoomLink's adapter)."""
    from gateway.config import Platform, load_gateway_config
    platform = load_gateway_config().platforms.get(Platform.API_SERVER)
    return bool(platform and platform.enabled)


def _yolo_mode() -> bool:
    from utils import is_truthy_value
    return is_truthy_value(os.environ.get("HERMES_YOLO_MODE", ""))


@doctor_check(on_error="RoomLink", detail="(could not check: {e})")
def _check_room_link(should_fix: bool, f: Finding) -> None:
    """Read-only: report the first missing RoomLink requirement when RoomLink is partly configured."""
    del should_fix
    config = _config()
    api_key = os.environ.get("API_SERVER_KEY")
    room_link_url = _room_link_url(config)
    if not (api_key or str(room_link_url or "").strip()):
        return
    from gateway.hosted_room_peer import gateway_room_grant_secret_available
    home = _home()
    row = evaluate_readiness(
        api_key=api_key,
        api_server_enabled=_api_server_enabled(),
        home_writable=os.access(home, os.W_OK | os.X_OK),
        grant_secret_available=gateway_room_grant_secret_available(home),
        approvals_mode=_approvals_mode(config),
        yolo_mode=_yolo_mode(),
        room_link_url=room_link_url if isinstance(room_link_url, str) else None,
    )
    if row is None:
        return
    if row.kind == "ok":
        check_ok(row.text, row.detail)
    else:
        check_warn(row.text, row.detail)
        if row.issue:
            f.manual_issues.append(row.issue)
