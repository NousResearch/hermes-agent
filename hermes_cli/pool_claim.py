"""Warm-pool slots: a hosted instance that boots with no owner and is handed one later, with no restart.

``HERMES_POOL_CLAIM_SECRET`` in the launch environment makes the instance a slot. ``POST /api/pool/claim``
creates ``.pool_claimed`` in its home; from then on it is an ordinary agent and the route is gone.
"""
from __future__ import annotations

import hmac
import os
from pathlib import Path
from typing import Optional

from hermes_constants import get_process_hermes_home

POOL_CLAIM_SECRET_ENV = "HERMES_POOL_CLAIM_SECRET"


def claim_secret() -> Optional[str]:
    """The slot's launch secret; None on an ordinary instance, or when it is too short to trust."""
    secret = os.environ.get(POOL_CLAIM_SECRET_ENV, "").strip()
    return secret if len(secret) >= 32 else None


def claim_marker() -> Path:
    return get_process_hermes_home() / ".pool_claimed"


def is_pool_unclaimed() -> bool:
    return claim_secret() is not None and not claim_marker().exists()


async def pool_claim_auth_middleware(request, call_next):
    """Only an unclaimed slot's own secret opens the claim route: 404 anywhere else, 401 without it."""
    from fastapi.responses import JSONResponse
    from hermes_cli.dashboard_auth.audit import AuditEvent, audit_log
    from hermes_cli.dashboard_auth.request_utils import client_ip, extract_bearer

    if not is_pool_unclaimed():
        return JSONResponse({"detail": "Not Found"}, status_code=404)
    if hmac.compare_digest((extract_bearer(request) or "").encode(), (claim_secret() or "").encode()):
        request.state.token_authenticated = True
        return await call_next(request)
    audit_log(AuditEvent.TOKEN_AUTH_FAILURE, reason="pool_claim_secret_rejected",
              path=request.url.path, ip=client_ip(request))
    return JSONResponse({"detail": "A valid pool claim secret is required."}, status_code=401)
