"""external-approval plugin — generic external approval transport.

Registers the approval transport ``external-http`` (see :mod:`.client` for the
protocol): an operator-run HTTP approval service answers Hermes approval
prompts, so the authority that consents can live outside Hermes' own surfaces.
Registration alone does nothing — the plugin must be enabled AND the transport
explicitly selected (``security.approval.transport: external-http``), the same
two-step consent as every approval transport. The plugin holds no policy:
detection, allowed scopes, persistence, timeout policy and final authorization
stay host-owned.
"""

from __future__ import annotations

import logging

from . import client

logger = logging.getLogger(__name__)

TRANSPORT_NAME = "external-http"


def register(ctx) -> None:
    ctx.register_approval_transport(TRANSPORT_NAME, client.make_present(ctx))
