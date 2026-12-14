"""One authenticated handover on the gateway's Webapp listener, before user sign-in."""
from __future__ import annotations

import asyncio
import hmac
import logging
import os
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, ValidationError
from starlette.datastructures import Headers
from starlette.responses import JSONResponse

from hermes_cli import managed_scope
from hermes_cli.config import (
    _deep_merge, env_write_refusal, is_managed, require_readable_config_before_write, save_config, save_env_value)
from hermes_cli.config_backend import CONFIG_MUTATION_LOCK
from hermes_cli.pool_claim import claim_marker, claim_secret
from hermes_constants import get_process_hermes_home


class ClaimConflict(Exception):
    pass


class PoolClaimBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    auth_json: Optional[dict[str, Any]] = None
    env: dict[str, str] = {}
    config: dict[str, Any] = {}
    soul: Optional[str] = None
    # With the credential that names the agent's address, for the gateway's memory alone: launch-only,
    # so never in ``env`` or a file.
    status_report_url: str = ""


def _persist(body: PoolClaimBody) -> None:
    from hermes_cli.auth import _auth_store_lock, _save_auth_store
    from utils import atomic_write_text

    # The writers below refuse a locked setting by returning, which would read as a claim that worked.
    locked = [key for key in body.env if env_write_refusal(key, "set")]
    if body.config:  # a pin wins at load over the key itself, anything under it and anything above it
        pins = managed_scope.managed_config_keys()
        locked += ["config.yaml"] if is_managed() else sorted(
            key for key in managed_scope._flatten_keys(body.config)
            if any(f"{key}.".startswith(f"{pin}.") or f"{pin}.".startswith(f"{key}.") for pin in pins))
    if locked:
        raise ClaimConflict(f"Locked settings cannot be claimed: {', '.join(locked)}")
    try:  # O_EXCL: the marker is the single-use lock. Taken first, so a claim that fails retires the slot.
        os.close(os.open(claim_marker(), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    except FileExistsError as exc:
        raise ClaimConflict("This instance has already been claimed.") from exc
    if body.auth_json is not None:
        with _auth_store_lock():
            _save_auth_store(body.auth_json)
    for key, value in body.env.items():
        save_env_value(key, value)
    if body.config:
        with CONFIG_MUTATION_LOCK:
            save_config(_deep_merge(require_readable_config_before_write(), body.config))
    if body.soul is not None:
        atomic_write_text(get_process_hermes_home() / "SOUL.md", body.soul)


async def claim_pool_instance(runner, scope, receive) -> JSONResponse:
    from gateway.pool_claim import apply_claim
    from gateway.run_api import _read_bounded_http_body

    secret = claim_secret()
    if (scope["method"] != "POST" or not secret or claim_marker().exists()
            or runner.webapp_status.get("state") != "serving"):
        return JSONResponse({"detail": "Not Found"}, status_code=404)
    auth = Headers(scope=scope).getlist("authorization")
    if len(auth) != 1 or not hmac.compare_digest(auth[0].encode(), f"Bearer {secret}".encode()):
        return JSONResponse({"detail": "A valid pool claim secret is required."}, status_code=401)
    raw, _ = await _read_bounded_http_body(scope, receive, 1024 * 1024)
    if raw is None:
        return JSONResponse({"detail": "Invalid claim size."}, status_code=413)
    try:
        body = PoolClaimBody.model_validate_json(raw)
    except ValidationError:  # never echo a login or status credential
        return JSONResponse({"detail": "Invalid claim."}, status_code=422)
    try:
        await asyncio.to_thread(_persist, body)
        await asyncio.wait_for(apply_claim(runner, body.status_report_url), timeout=12.0)
    except ClaimConflict as exc:
        return JSONResponse({"detail": str(exc)}, status_code=409)
    except Exception as exc:  # health: allow BLE001 -- credential boundary: writer and plugin errors can contain owner secrets; log only the class
        logging.getLogger(__name__).warning("Pool claim failed: %s", type(exc).__name__)
        return JSONResponse({"detail": "The gateway did not apply the claim."}, status_code=502)
    return JSONResponse({"ok": True})
