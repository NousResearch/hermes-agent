"""``POST /api/pool/claim``: hand a warm-pool slot its owner, once (auth: ``hermes_cli/pool_claim.py``)."""
from __future__ import annotations

import asyncio
import os
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict

from hermes_cli import managed_scope
from hermes_cli.config import (
    _deep_merge, env_write_refusal, is_managed, require_readable_config_before_write, save_config, save_env_value)
from hermes_cli.config_backend import CONFIG_MUTATION_LOCK
from hermes_cli.pool_claim import claim_marker
from hermes_constants import get_process_hermes_home

router = APIRouter()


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
        raise HTTPException(status_code=409, detail=f"Locked settings cannot be claimed: {', '.join(locked)}")
    try:  # O_EXCL: the marker is the single-use lock. Taken first, so a claim that fails retires the slot.
        os.close(os.open(claim_marker(), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail="This instance has already been claimed.") from exc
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


@router.post("/api/pool/claim")
async def claim_pool_instance(body: PoolClaimBody):
    from gateway.control_socket import query_gateway_control

    await asyncio.to_thread(_persist, body)
    # The gateway owns the Webapp listener, the cron scheduler and the relay: it applies the rest live.
    applied = await asyncio.to_thread(
        query_gateway_control, get_process_hermes_home(), "apply-claim",
        params={"status_report_url": body.status_report_url}, timeout=15.0)
    if not applied:
        raise HTTPException(status_code=502, detail="The gateway did not apply the claim.")
    return {"ok": True}
