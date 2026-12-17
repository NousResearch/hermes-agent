"""Applying a client's declared capabilities — the ONE seam both handshake paths share.

``client.capabilities`` (the sidecar's own probe, sent once per connection by every client that
predates the fold) and the authority's ``client.hello`` (the folded handshake) must apply the same
declaration to the same transport: the transport records which client this is, who answers
server→client requests, whether this peer is the local Desktop, and the answer reports what this
backend may send. Two copies of that rule is how a peer ends up advertised on one path and stalled
on the other, so the body lives here and both callers import it.
"""

from __future__ import annotations


class ClientCapabilitiesRefused(ValueError):
    """The declaration names a malformed ``client``: nothing in it took effect (wire code ``4001``)."""

    def __init__(self, problem: str) -> None:
        self.problem = problem
        super().__init__(f"client {problem}")


def apply_client_capabilities(transport, params: dict) -> dict:
    """Record *params* on *transport* and return the ``ClientCapabilitiesResult`` body.

    Each key updates only what it names: the Desktop sends ``desktop_local`` on its own, so a backend
    older than that field refuses just that call and keeps the ``server_requests`` it accepted. A
    refused ``client`` or ``device`` raises ``ClientCapabilitiesRefused`` before anything else in the
    call takes effect. A transport without ``auth_identity`` (stdio, harnesses) never takes a desktop
    identity or a user device.
    """
    from hermes_cli.process_identity import local_desktop_client
    from tui_gateway import server_requests
    from tui_gateway.contracts import registry as contracts

    device = _device_descriptor(params["device"]) if "device" in params else None
    if "client" in params and hasattr(transport, "client_identity"):
        from gateway.session_client import client_problem, normalized_client
        if problem := client_problem(params["client"]):
            raise ClientCapabilitiesRefused(problem)
        transport.client_identity = normalized_client(params["client"])
    if "server_requests" in params:
        server_requests.advertise(transport, bool(params.get("server_requests")))
    if "device" in params and hasattr(transport, "auth_identity"):
        # The user's computer this Desktop connection can act on (null: the setting went Off).
        from gateway.user_device_bridge import declare
        declare(transport, device)
    if "desktop_local" in params and hasattr(transport, "auth_identity"):
        transport.desktop_local = local_desktop_client(transport.auth_identity, params.get("desktop_local"))
        if transport.desktop_local:
            from tui_gateway import server
            server.begin_local_desktop_boot()
    return {"server_requests": sorted(contracts.SERVER_REQUESTS), "declines_not_shown": True,
            "canonical_clarify_batch": True, "canonical_prompt_history_filter": True,
            "client_activity": getattr(transport, "client_presence", None) is not None,
            "client_activity_connection": hasattr(getattr(transport, "client_presence", None), "read_client"),
            "project_sessions_paging": True, "device_bridge": True,
            # Per-agent Off (``off_profiles``), its saved connection (``connection_id``) and the owner on each
            # request need the session authority; the legacy sidecar's routes have no profile, so the app
            # applies its strictest setting there.
            "device_bridge_profiles": bool(getattr(transport, "has_session_authority", False)),
            "device_bridge_connections": bool(getattr(transport, "has_session_authority", False))}


def _device_descriptor(raw) -> dict | None:
    """The declared ``UserDeviceDescriptor`` as a plain dict (``None`` withdraws); a malformed one is
    refused like a malformed ``client``."""
    if raw is None:
        return None
    from pydantic import TypeAdapter, ValidationError
    from tui_gateway.contracts.liveness import UserDeviceDescriptor, UserDeviceOff
    try:
        return TypeAdapter(UserDeviceDescriptor | UserDeviceOff).validate_python(raw).model_dump()
    except ValidationError as exc:
        raise ClientCapabilitiesRefused(f"device is malformed ({exc.error_count()} problem(s))") from exc
