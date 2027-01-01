"""Applying a client's declared capabilities — the ONE seam both handshake paths share.

``client.capabilities`` (the sidecar's own probe, sent once per connection by every client that
predates the fold) and the authority's ``client.hello`` (the folded handshake) must apply the same
declaration to the same transport: the transport records which client this is, who answers
server→client requests, whether this peer is the local Desktop, and the answer reports what this
backend may send. Two copies of that rule is how a peer ends up advertised on one path and stalled
on the other, so the body lives here and both callers import it.
"""

from __future__ import annotations


def owner_draining(draining: bool):
    """Mark the requests dispatched inside as served by a draining owner. The marker lives with the
    device bridge, which enforces the drain rule for every path that could declare a device."""
    from gateway.user_device_bridge import owner_draining as mark

    return mark(draining)


def _owner_is_draining() -> bool:
    from gateway.user_device_bridge import _owner_draining

    return _owner_draining.get()


def _draining_declaration(params: dict) -> dict:
    """What a declaration may change on a draining owner: who answers the parked prompt, the client label,
    and a device WITHDRAWAL (the bridge applies only that while draining: ``declare`` ->
    ``withdraw_only``). The local Desktop boot waits for the next owner, which gets the full declaration."""
    return {key: params[key] for key in ("server_requests", "client", "device") if key in params}


class ClientCapabilitiesRefused(ValueError):
    """The declaration names a malformed ``client``: nothing in it took effect (wire code ``4001``)."""

    def __init__(self, problem: str) -> None:
        self.problem = problem
        super().__init__(f"client {problem}")


def _caps_order_map(transport) -> dict[str, tuple[float, int]] | None:
    """Per-key last-applied receipt order stored safely on *transport* (skipped on bare object())."""
    orders = getattr(transport, "_capabilities_order", None)
    if isinstance(orders, dict):
        return orders
    orders = {}
    try:
        transport._capabilities_order = orders
    except (AttributeError, TypeError):
        return None
    return orders


def _is_fresh_cap(orders: dict[str, tuple[float, int]] | None, order: tuple[float, int] | None, key: str) -> bool:
    if orders is None or order is None:
        return True
    prev = orders.get(key)
    if prev is not None and order < prev:
        return False
    orders[key] = order
    return True


def apply_client_capabilities(transport, params: dict, *, on_desktop_boot=None) -> dict:
    """Record *params* on *transport* and return the ``ClientCapabilitiesResult`` body.

    Each key updates only what it names: the Desktop sends ``desktop_local`` on its own, so a backend
    older than that field refuses just that call and keeps the ``server_requests`` it accepted. A
    refused ``client`` or ``device`` raises ``ClientCapabilitiesRefused`` before anything else in the
    call takes effect. When a receipt order is bound (via ``gateway.session_presence.receipt_time``),
    an older call (e.g. a queued ``client.hello`` overtaken by control-lane ``client.capabilities``)
    never overwrites a key applied by a newer one. A transport without ``auth_identity`` (stdio,
    harnesses) never takes a desktop identity or a user device. When *on_desktop_boot* is given,
    a fresh truthy ``desktop_local`` invokes it instead of calling ``server.begin_local_desktop_boot``
    inline (so async authority handlers can offload boot I/O after updating transport state).
    """
    from gateway.session_presence import current_receipt_order
    from hermes_cli.process_identity import local_desktop_client
    from tui_gateway import server_requests
    from tui_gateway.contracts import registry as contracts

    device = _device_descriptor(params["device"]) if "device" in params else None
    client = None
    if "client" in params and hasattr(transport, "client_identity"):
        from gateway.session_client import client_problem, normalized_client
        if problem := client_problem(params["client"]):
            raise ClientCapabilitiesRefused(problem)  # validated in full first: a refused declaration changes nothing
        client = normalized_client(params["client"])
    if _owner_is_draining():
        params = _draining_declaration(params)
    order = current_receipt_order()
    orders = _caps_order_map(transport) if order is not None else None
    if client is not None and _is_fresh_cap(orders, order, "client"):
        transport.client_identity = client
    if "server_requests" in params and _is_fresh_cap(orders, order, "server_requests"):
        server_requests.advertise(transport, bool(params.get("server_requests")))
    if ("control_refusal_generation" in params and hasattr(transport, "client_identity")
            and _is_fresh_cap(orders, order, "control_refusal_generation")):
        transport.control_refusal_generation = bool(params.get("control_refusal_generation"))
    if "device" in params and hasattr(transport, "auth_identity") and _is_fresh_cap(orders, order, "device"):
        # The user's computer this Desktop connection can act on (null: the setting went Off).
        from gateway.user_device_bridge import declare
        declare(transport, device)
    if "desktop_local" in params and hasattr(transport, "auth_identity") and _is_fresh_cap(orders, order, "desktop_local"):
        transport.desktop_local = local_desktop_client(transport.auth_identity, params.get("desktop_local"))
        if transport.desktop_local:
            if on_desktop_boot is not None:
                on_desktop_boot()
            else:
                from tui_gateway import server
                server.begin_local_desktop_boot()
    names_owner = bool(getattr(transport, "has_session_authority", False))
    return {"server_requests": sorted(contracts.SERVER_REQUESTS), "declines_not_shown": True,
            "canonical_clarify_batch": True,
            "client_activity": getattr(transport, "client_presence", None) is not None,
            "client_activity_connection": hasattr(getattr(transport, "client_presence", None), "read_client"),
            "project_sessions_paging": True, "device_bridge": True, "device_bridge_hardware": True,
            # Per-agent Off (``off_profiles``), its saved connection (``connection_id``) and the owner on each
            # request need the session authority; the legacy sidecar's routes have no profile, so the app
            # applies its strictest setting there.
            "device_bridge_profiles": names_owner, "device_bridge_connections": names_owner,
            "device_bridge_allowlist": names_owner,
            # This backend withholds a refused turn control's generation from an older Desktop/Webapp
            # peer; a client that keeps the fence declares itself on a second call.
            "control_refusal_generation": True}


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
