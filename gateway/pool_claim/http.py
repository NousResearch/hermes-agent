"""One authenticated handover on the gateway's Webapp listener, before user sign-in."""
from __future__ import annotations

import asyncio
import hmac
import logging
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError
from starlette.datastructures import Headers
from starlette.responses import JSONResponse

from gateway.pool_claim.apply import apply_claim
from gateway.run_api import _read_bounded_http_body
from hermes_cli import managed_scope
from hermes_cli.config import (
    _deep_merge, env_write_refusal, is_managed, require_readable_config_before_write, save_config, save_env_value)
from hermes_cli.config_backend import ConfigBackendUnavailable, config_mutation_lock
from hermes_cli.pool_claim import available_claim_secret, claim_started
from hermes_constants import get_process_hermes_home


class PoolClaimBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    auth_json: dict[str, Any] | None = None
    env: dict[str, str] = {}
    config: dict[str, Any] = {}
    soul: str | None = None


def _persist(body: PoolClaimBody) -> str | None:
    """Return a refusal before reservation. Any failure after it retires the slot."""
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
        return f"Locked settings cannot be claimed: {', '.join(locked)}"
    try:  # Exclusive even for two requests that both passed the initial check.
        claim_started().touch(mode=0o600, exist_ok=False)
    except FileExistsError:
        return "This instance has already been claimed."
    if body.auth_json is not None:
        with _auth_store_lock():
            _save_auth_store(body.auth_json)
    for key, value in body.env.items():
        save_env_value(key, value)
    if body.config:
        with config_mutation_lock():
            save_config(_deep_merge(require_readable_config_before_write(), body.config))
    if body.soul is not None:
        atomic_write_text(get_process_hermes_home() / "SOUL.md", body.soul)
    return None


async def claim_pool_instance(runner, scope, receive) -> JSONResponse:
    secret = available_claim_secret()
    if scope["method"] != "POST" or not secret or runner.webapp_status.get("state") != "serving":
        return JSONResponse({"detail": "Not Found"}, status_code=404)
    auth = Headers(scope=scope).getlist("authorization")
    if len(auth) != 1 or not hmac.compare_digest(auth[0].encode(), f"Bearer {secret}".encode()):
        return JSONResponse({"detail": "A valid pool claim secret is required."}, status_code=401)
    raw, _ = await _read_bounded_http_body(scope, receive, 1024 * 1024)
    if raw is None:
        return JSONResponse({"detail": "Invalid claim size."}, status_code=413)
    try:
        body = PoolClaimBody.model_validate_json(raw)
    except ValidationError:  # never echo a login
        return JSONResponse({"detail": "Invalid claim."}, status_code=422)
    try:
        if refusal := await asyncio.to_thread(_persist, body):
            return JSONResponse({"detail": refusal}, status_code=409)
        async with asyncio.timeout(12):
            await apply_claim(runner)
    except (Exception, ConfigBackendUnavailable, asyncio.CancelledError) as exc:  # health: allow BLE001 -- redact owner data
        runner._request_clean_exit("Pool claim failed; retire this slot")
        if isinstance(exc, asyncio.CancelledError):
            raise
        logging.getLogger(__name__).warning("Pool claim failed: %s", type(exc).__name__)
        return JSONResponse({"detail": "The gateway did not apply the claim."}, status_code=502)
    return JSONResponse({"ok": True})
