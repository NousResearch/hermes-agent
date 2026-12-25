"""Pairing, webhooks, gateway lifecycle, credential pool, memory provider and
operations (doctor/backup/import/hooks/checkpoints) dashboard routes.

Helpers/state that tests monkeypatch on ``web_server`` stay there and are
reached through the late-binding seam (cycle-safe).
"""

import asyncio
import contextlib
import logging
import os
import re
import secrets
import time
import zipfile
from datetime import datetime, timezone, UTC
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from starlette.datastructures import UploadFile as StarletteUploadFile

from hermes_cli.config import redact_key
from hermes_cli.config_backend import ConfigBackendUnavailable, require_file_tooling
from hermes_cli.web_deps import late
from hermes_cli.web_server_files import _path_is_under
from hermes_cli.web_server_gateway import _restart_gateway_after
from hermes_cli.web_server_memory import _normalize_memory_provider_name, _require_memory_provider_ready
from hermes_cli.web_models import (
    BackupRequest, CredentialPoolAdd, HookCreate, HookDelete, ImportRequest, MemoryProviderSelect,
    MemoryReset, PairingApprove, PairingRevoke, WebhookCreate, WebhookEnabledToggle,
)
from hermes_cli.web_routers._common import (
    config_scoped_to_thread, config_write_allowed_or_409, config_write_scope, destructive_profile,
    http_failure, spawn_profile_action,
)
from hermes_cli.web_routers import import_ops
from hermes_cli.web_routers.files import stream_upload_to_path

_log = logging.getLogger("hermes_cli.web_server")
router = APIRouter()

# Late-bound so a test's monkeypatch on the owning module wins at call time.
_discover_memory_provider_statuses = late("_discover_memory_provider_statuses", "hermes_cli.web_server_memory")
_gateway_subcommand = late("_gateway_subcommand", "hermes_cli.web_server_gateway")
_config_profile_scope = late("_config_profile_scope", "hermes_cli.web_server_profiles")
_resolve_profile_dir = late("_resolve_profile_dir", "hermes_cli.web_server_profiles")
_spawn_hermes_action = late("_spawn_hermes_action", "hermes_cli.web_server_gateway")
_write_platform_enabled = late("_write_platform_enabled", "hermes_cli.web_server_messaging")
get_hermes_home = late("get_hermes_home", "hermes_cli.config")
load_config = late("load_config", "hermes_cli.config")
save_config = late("save_config", "hermes_cli.config")


def _spawn_action(argv: list[str], name: str, *, log_msg: str, prefix: str,
                  profile: Optional[str] = None) -> dict:
    """Spawn a ``hermes -p <profile> <argv>`` action; spawn failure -> 500.

    The profile reaches the child as argv (``_profile_cli_args``) — the only mechanism
    that retargets a fresh process's import-time home bindings.
    """
    return spawn_profile_action(profile, argv, name, log_msg=log_msg, prefix=prefix)


# --- Pairing: how a remote admin onboards messaging users without shell access.


def _pairing_store(profile: Optional[str] = None):
    """Pairing store for ``profile`` — the dashboard's own when unspecified.

    The gateway keeps one store per served profile, so without scoping an
    operator on a named profile would approve into a whitelist their gateway
    never consults. ``PairingStore`` resolves the profile home itself
    (``default`` maps to the global store); only the name is validated here,
    so nothing process-global is swapped across the ``await`` boundary.
    """
    from gateway.pairing import PairingStore

    requested = (profile or "").strip()
    if not requested or requested.lower() == "current":
        return PairingStore()
    _resolve_profile_dir(requested)  # 400/404 on an unknown profile
    return PairingStore(profile=requested)


@router.get("/api/pairing")
async def list_pairing(profile: Optional[str] = None):
    store = _pairing_store(profile)
    # Pairing edits wait on a cross-process lock (gateway, CLI): never on the server's event loop.
    return {"pending": await asyncio.to_thread(store.list_pending), "approved": store.list_approved()}


@router.post("/api/pairing/approve")
async def approve_pairing(body: PairingApprove):
    store = _pairing_store(body.profile)
    platform = (body.platform or "").lower().strip()
    # `request_id` is what an admin surface sends after listing pending requests;
    # `code` is the one-time code the user relays. A request-id-shaped value in
    # the older `code` field still routes to the request path.
    target = (body.request_id or body.code or "").strip()
    if not platform or not target:
        raise HTTPException(status_code=400, detail="platform and request_id or code are required")

    by_request_id = bool(body.request_id) or store.looks_like_request_id(target)
    if by_request_id:
        result = await asyncio.to_thread(store.approve_request, platform, target)
    else:
        result = await asyncio.to_thread(store.approve_code, platform, target.upper())
    if result:
        return {"ok": True, "user": result}
    # Lockout only gates the code path — a stale request id must not surface
    # as a bogus 429 while the platform is locked out for an unrelated reason.
    if not by_request_id and store._is_locked_out(platform):
        raise HTTPException(
            status_code=429, detail=f"Platform '{platform}' is locked out after too many failed approvals.",
        )
    raise HTTPException(
        status_code=404, detail=f"Pairing request or code not found or expired for platform '{platform}'.",
    )


@router.post("/api/pairing/revoke")
async def revoke_pairing(body: PairingRevoke):
    store = _pairing_store(body.profile)
    platform = (body.platform or "").lower().strip()
    if not platform or not body.user_id:
        raise HTTPException(status_code=400, detail="platform and user_id are required")
    if await asyncio.to_thread(store.revoke, platform, body.user_id):
        return {"ok": True}
    raise HTTPException(status_code=404, detail=f"User {body.user_id} not found in approved list for {platform}.")


@router.post("/api/pairing/clear-pending")
async def clear_pending_pairing(profile: Optional[str] = None):
    return {"ok": True, "cleared": await asyncio.to_thread(_pairing_store(profile).clear_pending)}


# --- Webhooks: same JSON store as the CLI (hermes_cli.webhook); the adapter
# hot-reloads it. Per-route HMAC secrets are redacted on read, surfaced once on create.


def _webhook_route_summary(name: str, route: dict[str, Any], base_url: str) -> dict[str, Any]:
    return {
        "name": name,
        "description": route.get("description", ""),
        "events": list(route.get("events") or []),
        "deliver": route.get("deliver", "log"),
        "deliver_only": bool(route.get("deliver_only")),
        "prompt": route.get("prompt", ""),
        "script": route.get("script", ""),
        "skills": list(route.get("skills") or []),
        "created_at": route.get("created_at"),
        "url": f"{base_url}/webhooks/{name}",
        "signature": route.get("signature"),
        "secret_set": bool(route.get("secret")),
        # Default-enabled; only an explicit enabled:false turns a route off.
        "enabled": route.get("enabled", True) is not False,
    }


@router.get("/api/webhooks")
async def list_webhooks(profile: Optional[str] = None):
    def _run():
        import hermes_cli.webhook as wh

        base_url = wh._get_webhook_base_url()
        return {
            "enabled": wh._is_webhook_enabled(),
            "base_url": base_url,
            "subscriptions": [
                _webhook_route_summary(name, route, base_url)
                for name, route in wh._load_subscriptions().items()
            ],
        }

    return await config_scoped_to_thread(profile, _run)


@router.post("/api/webhooks/enable")
async def enable_webhooks(profile: Optional[str] = None):
    def _run():
        with config_write_scope(profile):
            config_write_allowed_or_409("enable the webhook platform")
            _write_platform_enabled("webhook", True)

    with http_failure("Failed to enable webhook platform from dashboard", 500, detail="Failed to enable webhook platform."):
        await asyncio.to_thread(_run)
    restart_result = _restart_gateway_after(profile, what="enabling webhooks", label="Webhook enable")
    return {
        "ok": True,
        "platform": "webhook",
        "enabled": True,
        "needs_restart": not restart_result["restart_started"],
        **restart_result,
    }


def _dashboard_route_signature(requested: Optional[str], expected: object) -> dict[str, str]:
    """The saved route's ``signature`` key (#84265). An unpinned route accepts every scheme, so
    body-only GitHub/Linear MACs replay a captured V1 request; new routes are pinned to generic.
    A re-POST replaces the record, so an omitted field keeps the stored pin verbatim (even one the
    gateway refuses, like ``False``); an explicit pick replaces it."""
    if requested is not None:
        return {"signature": requested}
    if not isinstance(expected, dict):
        return {"signature": "generic"}
    return {"signature": expected["signature"]} if "signature" in expected else {}


@router.post("/api/webhooks")
async def create_webhook(body: WebhookCreate, profile: Optional[str] = None):
    import hermes_cli.webhook as wh

    def _enabled():
        return wh._is_webhook_enabled()

    if not await config_scoped_to_thread(profile, _enabled):
        raise HTTPException(
            status_code=400, detail="Webhook platform is not enabled. Enable it from the Webhooks page first.",
        )
    name = (body.name or "").strip().lower().replace(" ", "-")
    if not re.match(r"^[a-z0-9][a-z0-9_-]*$", name):
        raise HTTPException(
            status_code=400, detail="Invalid name. Use lowercase alphanumeric with hyphens/underscores.",
        )
    if body.deliver_only and body.deliver == "log":
        raise HTTPException(
            status_code=400, detail="Direct delivery requires a real target (telegram, discord, …), not 'log'.",
        )

    def _snapshot():
        subscriptions = wh._load_subscriptions()
        return subscriptions.get(name, wh._MISSING_SUBSCRIPTION)

    expected = await config_scoped_to_thread(profile, _snapshot)

    secret = body.secret or secrets.token_urlsafe(32)
    route: dict[str, Any] = {
        "description": body.description or f"Dashboard-created subscription: {name}",
        "events": [e.strip() for e in body.events if e.strip()],
        "secret": secret,
        "prompt": body.prompt or "",
        "skills": [s.strip() for s in body.skills if s.strip()],
        "deliver": body.deliver or "log",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **_dashboard_route_signature(body.signature, expected),
    }
    if body.script and body.script.strip():
        route["script"] = body.script.strip()
    if body.deliver_only:
        route["deliver_only"] = True
    if body.deliver_chat_id:
        route["deliver_extra"] = {"chat_id": body.deliver_chat_id}

    def _save():
        try:
            published = wh._replace_subscription(name, route, expected)
        except wh.SubscriptionMutationConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return _webhook_route_summary(name, published, wh._get_webhook_base_url())

    summary = await config_scoped_to_thread(profile, _save)
    summary["secret"] = secret  # surfaced exactly once, on create
    return summary


def _webhook_key_in(subscriptions: dict[str, dict], name: str) -> str:
    """Normalized key for an existing route in a lock-held subscription snapshot."""
    key = (name or "").strip().lower()
    if key not in subscriptions:
        raise HTTPException(status_code=404, detail=f"No subscription named '{key}'")
    return key


@router.delete("/api/webhooks/{name}")
async def delete_webhook(name: str, profile: Optional[str] = None):
    profile = destructive_profile(profile, "DELETE /api/webhooks/{name}")

    def _run():
        import hermes_cli.webhook as wh

        def remove(subscriptions):
            del subscriptions[_webhook_key_in(subscriptions, name)]

        wh._mutate_subscriptions(remove)

    await config_scoped_to_thread(profile, _run)
    return {"ok": True}


@router.put("/api/webhooks/{name}/enabled")
async def set_webhook_enabled(name: str, body: WebhookEnabledToggle, profile: Optional[str] = None):
    """Disabled routes stay on disk (re-enable later) but the gateway rejects
    their events with 403; it hot-reloads the file, so no restart is needed."""
    def _run():
        import hermes_cli.webhook as wh

        def toggle(subscriptions):
            key = _webhook_key_in(subscriptions, name)
            subscriptions[key]["enabled"] = bool(body.enabled)
            return key

        return wh._mutate_subscriptions(toggle)

    key = await config_scoped_to_thread(profile, _run)
    return {"ok": True, "name": key, "enabled": bool(body.enabled)}


# --- Gateway lifecycle: spawn the real `hermes gateway <verb>` so behaviour
# matches the CLI exactly (status is surfaced by /api/status).


@router.post("/api/gateway/start")
async def start_gateway(profile: Optional[str] = None):
    from hermes_cli.web_server_gateway import multiplexed_profile_refusal
    # The spawned `hermes -p X gateway start` would refuse with exit 78 into an action log nobody reads;
    # surface the same refusal here so the UI can point at the multiplexer instead of showing "started".
    refusal = await asyncio.to_thread(multiplexed_profile_refusal, profile, "start")
    if refusal:
        raise HTTPException(status_code=409, detail=refusal)
    with http_failure("Failed to spawn gateway start", 500, "Failed to start gateway"):
        proc = _spawn_hermes_action(_gateway_subcommand(profile, "start"), "gateway-start")
    return {"ok": True, "pid": proc.pid, "name": "gateway-start"}


@router.post("/api/gateway/stop")
async def stop_gateway(profile: Optional[str] = None, interrupt: bool = False):
    from hermes_cli.web_server_gateway import live_session_refusal, multiplexed_profile_refusal
    # A served profile has no gateway of its own to stop: the child prints "No gateway running for this
    # profile" (exit 0) while the multiplexer keeps serving it and the UI flips to "stopped".
    refusal = await asyncio.to_thread(multiplexed_profile_refusal, profile, "stop")
    if refusal:
        raise HTTPException(status_code=409, detail=refusal)
    # Live sessions refuse a stop unless the caller interrupts them deliberately (`?interrupt=true`).
    if not interrupt and (refusal := await asyncio.to_thread(live_session_refusal, profile, "stop")):
        raise HTTPException(status_code=409, detail=refusal)
    with http_failure("Failed to spawn gateway stop", 500, "Failed to stop gateway"):
        proc = _spawn_hermes_action(_gateway_subcommand(profile, "stop") + ["--interrupt"] * interrupt, "gateway-stop")
    return {"ok": True, "pid": proc.pid, "name": "gateway-stop"}


# --- Credential pool (auth.json -> credential_pool.<provider>[]): secrets are
# redacted on read; only the agent sees raw values at session start.
#
# load_pool() may hit the network synchronously (a provider token exchange over raw
# urllib, whose timeout does NOT bound DNS resolution) — on a networkless host it
# once froze the uvicorn loop for 17 minutes. Every pool load below runs off-loop.


def _pool_entry_summary(entry: Any, index: int) -> dict[str, Any]:
    """Redacted view of one PooledCredential; ``index`` is 1-based to match
    CredentialPool.remove_index()."""
    token = entry.access_token or ""
    return {
        "index": index,
        "id": entry.id,
        "label": entry.label,
        "auth_type": entry.auth_type,
        "source": entry.source,
        "priority": entry.priority,
        "last_status": entry.last_status,
        "request_count": entry.request_count,
        "token_preview": redact_key(token) if token else "",
        "has_refresh": bool(entry.refresh_token),
    }


@router.get("/api/credentials/pool")
async def list_credential_pool(profile: Optional[str] = None):
    from agent.credential_pool import load_pool
    from hermes_cli.auth import read_credential_pool

    def _run():
        providers = []
        # read_credential_pool(None) lists every provider with pooled entries;
        # load_pool() gives the rich PooledCredential objects per provider.
        for provider_id in sorted(read_credential_pool().keys()):
            try:
                pool = load_pool(provider_id)
            except Exception:
                _log.exception("load_pool(%s) failed", provider_id)
                continue
            entries = pool.entries()
            if entries:
                providers.append({
                    "provider": provider_id,
                    "entries": [_pool_entry_summary(e, i) for i, e in enumerate(entries, start=1)],
                })
        return {"providers": providers}

    # A named profile reads only its own auth.json (#111724), and the store path
    # resolves at call time — so the pool the dashboard shows is the one the
    # requested profile's agent would actually use.
    return await config_scoped_to_thread(profile, _run)


@router.post("/api/credentials/pool")
async def add_credential_pool_entry(body: CredentialPoolAdd, profile: Optional[str] = None):
    import uuid
    from agent.credential_pool import (
        AUTH_TYPE_API_KEY,
        CUSTOM_POOL_PREFIX,
        SOURCE_MANUAL,
        PooledCredential,
        load_pool,
    )

    from hermes_cli.auth_commands import _provider_base_url

    provider = (body.provider or "").strip().lower()
    api_key = (body.api_key or "").strip()
    if not provider or not api_key:
        raise HTTPException(status_code=400, detail="provider and api_key are required")

    def _run():
        try:
            pool = load_pool(provider)
            label = (body.label or "").strip() or f"key #{len(pool.entries()) + 1}"
            pool.add_entry(PooledCredential(
                provider=provider,
                # Add a distinct, self-contained pool entry per account (matching the qwen-oauth /
                # minimax-oauth multi-account patterns, and the xai-oauth path below) instead of routing
                # through the singleton ``_save_codex_tokens`` save path. The singleton round-trip collapsed
                # every added account into the latest login: a second ``hermes auth add openai-codex``
                # overwrote the first account's singleton-mirrored ``device_code`` entry rather than
                # creating an independent one (#39236). ``manual:device_code`` entries refresh from their
                # own token pair, so they need no singleton shadow.
                id=uuid.uuid4().hex[:6],
                label=label,
                auth_type=AUTH_TYPE_API_KEY,
                priority=0,
                source=SOURCE_MANUAL,
                access_token=api_key,
                # The key is bound to the address it was entered for (#130410), as `hermes auth add` does.
                base_url=_provider_base_url(provider) or None,
            ))
            # Re-adding is an explicit re-engagement signal: lift every suppression
            # for this provider so a source deleted earlier can seed again
            # (mirrors `hermes auth add`).
            if not provider.startswith(CUSTOM_POOL_PREFIX):
                try:
                    from hermes_cli.auth import _load_auth_store, unsuppress_credential_source

                    suppressed = _load_auth_store().get("suppressed_sources", {})
                    for src in list(suppressed.get(provider, []) or []):
                        unsuppress_credential_source(provider, src)
                except Exception:
                    _log.exception("unsuppress after pool add failed (non-fatal)")
            return {"ok": True, "provider": provider, "count": len(pool.entries())}
        except HTTPException:
            raise
        except Exception as exc:
            _log.exception("POST /api/credentials/pool failed")
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return await config_scoped_to_thread(profile, _run)


@router.delete("/api/credentials/pool/{provider}/{index}")
async def remove_credential_pool_entry(provider: str, index: int, profile: Optional[str] = None):
    """Remove a pool entry (``index`` is 1-based, as listed).

    Removal must be sticky: ``load_pool()`` re-seeds entries from their backing
    source (.env var, OAuth file, custom-provider config) on every call, so
    deleting only the row silently reverts on the next refresh. Dispatch through
    the same RemovalStep registry as ``hermes auth remove``: each source cleans
    its external state and suppresses ``(provider, source)`` so seeders skip it.
    Manual entries have no step — nothing external, and they aren't re-seeded.

    See #55217.
    """
    from agent.credential_pool import load_pool
    from agent.credential_sources import find_removal_step
    from hermes_cli.auth import suppress_credential_source

    provider = (provider or "").strip().lower()

    def _run():
        try:
            pool = load_pool(provider)
            removed = pool.remove_index(index)
        except Exception as exc:
            _log.exception("DELETE /api/credentials/pool failed")
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if removed is None:
            raise HTTPException(status_code=404, detail="No pool entry at that index")

        cleaned: list[str] = []
        hints: list[str] = []
        step = find_removal_step(provider, removed.source or "")
        if step is not None:
            try:
                result = step.remove_fn(provider, removed)
                cleaned = list(result.cleaned)
                hints = list(result.hints)
                if result.suppress:
                    suppress_credential_source(provider, removed.source)
            except Exception:
                # Cleanup is best-effort, but suppression is the actual fix —
                # without it the entry resurrects on the next load_pool().
                _log.exception("credential source cleanup failed for %s/%s; suppressing anyway", provider, removed.source)
                try:
                    suppress_credential_source(provider, removed.source)
                except Exception:
                    _log.exception("suppress_credential_source failed")
        return {"ok": True, "provider": provider, "count": len(pool.entries()), "cleaned": cleaned, "hints": hints}

    return await config_scoped_to_thread(
        destructive_profile(profile, "DELETE /api/credentials/pool/{provider}/{index}"), _run)


# --- Memory provider: setup is dashboard-native only via get_config_schema();
# interactive setup hooks never run here, and activation requires the provider
# to be discoverable, available and fully configured.

_MEMORY_FILES = (("MEMORY.md", "memory"), ("USER.md", "user"))


@router.get("/api/memory")
async def get_memory_status(profile: Optional[str] = None):
    def _run():  # load_config(), stats and discovery are disk reads — off-loop
        from approval import write_approval as wa

        cfg = load_config()
        mem = cfg.get("memory")
        active = _normalize_memory_provider_name(mem.get("provider")) if isinstance(mem, dict) else ""
        mem_dir = get_hermes_home() / "memories"
        files = {}  # sizes so the UI can show what a reset would erase
        for fname, key in _MEMORY_FILES:
            path = mem_dir / fname
            files[key] = path.stat().st_size if path.exists() else 0
        return {"active": active, "providers": _discover_memory_provider_statuses(),
                "builtin_files": files, "pending_count": wa.pending_count(wa.MEMORY)}

    return await config_scoped_to_thread(profile, _run)


@router.put("/api/memory/provider")
async def set_memory_provider(body: MemoryProviderSelect, profile: Optional[str] = None):
    provider = _normalize_memory_provider_name(body.provider)

    def _run():
        # Readiness resolves through load_config()/_discover_memory_provider_statuses(), so it
        # MUST run inside the scope: outside it a provider configured only in the target profile
        # reads as "not ready" (refused) and one configured only in the launch profile reads as
        # ready and gets written into the target as a broken setting.
        with config_write_scope(profile):
            config_write_allowed_or_409(f"save memory provider {provider}")
            _require_memory_provider_ready(provider)
            cfg = load_config()
            if not isinstance(cfg.get("memory"), dict):
                cfg["memory"] = {}
            cfg["memory"]["provider"] = provider
            save_config(cfg)
        return {"ok": True, "active": provider}

    return await asyncio.to_thread(_run)


@router.post("/api/memory/reset")
async def reset_memory(body: MemoryReset, profile: Optional[str] = None):
    target = (body.target or "all").strip().lower()
    if target not in {"all", "memory", "user"}:
        raise HTTPException(status_code=400, detail="target must be all, memory, or user")
    profile = destructive_profile(profile, "POST /api/memory/reset")

    def _run():
        mem_dir = get_hermes_home() / "memories"
        deleted = []
        for fname, key in _MEMORY_FILES:
            path = mem_dir / fname
            if target in {"all", key} and path.exists():
                try:
                    path.unlink()
                    deleted.append(fname)
                except OSError as exc:
                    raise HTTPException(status_code=500, detail=f"Could not delete {fname}: {exc}")
        return {"ok": True, "deleted": deleted}

    return await config_scoped_to_thread(profile, _run)


# --- Pending memory writes: the desktop review list and its approve/discard actions. The
# payload shapes come from the write-approval gate, so resolve each op against the live
# entries ONCE here — the desktop shows whole entries, not the old_text search spans.

_PENDING_MEMORY_ID_RE = re.compile(r"[0-9a-f]{8}")


def _review_pending_id(pending_id: str) -> str:
    """``all`` (any case) or an 8-hex pending id; 400 before a malformed id can reach disk."""
    if pending_id.lower() == "all":
        return "all"
    if not _PENDING_MEMORY_ID_RE.fullmatch(pending_id):
        raise HTTPException(status_code=400, detail="Invalid pending memory write id")
    return pending_id


def _pending_targets(pending_id: str) -> list:
    """The pending records a review action covers; a named id that is gone is a 404."""
    from approval import write_approval as wa

    if pending_id == "all":
        return wa.list_pending(wa.MEMORY)
    rec = wa.get_pending(wa.MEMORY, pending_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"No pending memory write with id '{pending_id}'.")
    return [rec]


def _pending_entry(action: str, target: str, *, before, after, old_text, new_text,
                   pinned: bool, stale: bool) -> dict:
    """One staged operation in review terms: the entry it starts from, the entry it leaves
    behind, and whether the entry it was pinned to is still on disk."""
    return {"action": action, "target": target, "before": before, "after": after,
            "old_text": old_text, "new_text": new_text, "pinned": pinned, "stale": stale}


def _pending_operation(op: dict, target: str, working_entries: list, *, singleton: bool) -> dict:
    """Resolve one staged add/patch/replace/remove against the running working list and advance it."""
    from tools.memory_tool_store import _disk_text, _pinned_index, _span_occurrences

    action = str(op.get("action") or "")
    matched = op.get("matched_entry")
    old_text = op.get("old_text")
    raw_content = op.get("content") or op.get("new_text") or ""
    pinned = bool(matched)
    idx = _pinned_index(working_entries, matched) if matched else None
    stale = bool(matched and idx is None)

    if action == "add":
        content = raw_content.strip()
        if singleton:
            content = _disk_text(content)
        if content and content not in working_entries:
            working_entries.append(content)
        return _pending_entry(action, target, before=None, after=content, old_text=None,
                              new_text=content, pinned=True, stale=False)
    if action == "remove":
        if idx is not None:
            working_entries.pop(idx)
        return _pending_entry(action, target, before=matched or old_text, after=None,
                              old_text=old_text, new_text=None, pinned=pinned, stale=stale)
    if action == "replace":  # legacy action: the whole matched entry becomes content
        content = raw_content.strip()
        if singleton:
            content = _disk_text(content)
        if idx is not None and content:
            working_entries[idx] = content
        return _pending_entry(action, target, before=matched or old_text, after=content,
                              old_text=old_text, new_text=content, pinned=pinned, stale=stale)
    if action == "patch":  # preview the same single-span fold the applier performs
        span = old_text or ""
        unique_span = bool(matched and span and _span_occurrences(matched, span) == 1)
        after = matched.replace(span, raw_content, 1) if unique_span else (raw_content if not matched else matched)
        if singleton and unique_span:
            after = _disk_text(after.strip())
        if idx is not None and unique_span:
            working_entries[idx] = after
        return _pending_entry(action, target, before=matched or span, after=after,
                              old_text=span, new_text=raw_content, pinned=pinned, stale=stale)
    return _pending_entry(action, target, before=matched or old_text, after=raw_content or None,
                          old_text=old_text, new_text=raw_content or None, pinned=pinned, stale=stale)


def _pending_item(rec: dict, store, live: dict) -> dict:
    """One pending record as the desktop review list sees it (single-op or batch payload)."""
    payload = rec.get("payload") or {}
    target = str(payload.get("target") or "memory")
    op_list = (payload.get("operations") or []) if payload.get("action") == "batch" else [payload]
    singleton = len(op_list) == 1
    working: dict[str, list] = {}
    ops = []
    for op in op_list:
        op = op or {}
        op_target = str(op.get("target") or target)
        if op_target not in live:
            live[op_target] = store._entries_for(op_target)
        if op_target not in working:
            working[op_target] = list(live[op_target])
        ops.append(_pending_operation(op, op_target, working[op_target], singleton=singleton))
    return {
        "id": rec.get("id", ""),
        "origin": rec.get("origin", "foreground"),
        "target": target,
        "action": str(payload.get("action") or ""),
        "created_at": rec.get("created_at", 0.0),
        "summary": rec.get("summary", ""),
        "stale": any(o["stale"] for o in ops),
        "unpinned": any(not o["pinned"] for o in ops),
        "operations": ops,
    }


@router.get("/api/memory/pending")
async def list_pending_memory(profile: Optional[str] = None):
    def _run():
        from approval import write_approval as wa
        from tools.memory_tool import load_on_disk_store

        records = wa.list_pending(wa.MEMORY)
        store, live = (load_on_disk_store(), {}) if records else (None, {})
        return {"write_approval": wa.write_approval_enabled(wa.MEMORY),
                "items": [_pending_item(rec, store, live) for rec in records]}

    return await config_scoped_to_thread(profile, _run)


@router.post("/api/memory/pending/{pending_id}/approve")
async def approve_pending_memory(pending_id: str, profile: Optional[str] = None):
    target = _review_pending_id(pending_id)
    profile = destructive_profile(profile, "POST /api/memory/pending/{pending_id}/approve")

    def _run():
        from approval import write_approval as wa
        from hermes_cli.write_approval_commands import _apply_one
        from tools.memory_tool import load_on_disk_store

        records = _pending_targets(target)
        store = load_on_disk_store() if records else None
        applied, failed, warnings = 0, [], []
        for rec in records:
            ok, message, result = _apply_one(wa.MEMORY, rec, store)
            if not ok:  # a stale or unpinned record stays pending for a fresh review
                failed.append({"id": rec["id"], "error": message})
                continue
            wa.discard_pending(wa.MEMORY, rec["id"])
            applied += 1
            if result.get("cron_warning"):
                warnings.append(f"{rec['id']}: {result['cron_warning']}")
        return {"ok": not failed, "applied": applied, "failed": failed,
                "warnings": warnings, "remaining": wa.pending_count(wa.MEMORY)}

    return await config_scoped_to_thread(profile, _run)


@router.post("/api/memory/pending/{pending_id}/discard")
async def discard_pending_memory(pending_id: str, profile: Optional[str] = None):
    target = _review_pending_id(pending_id)
    profile = destructive_profile(profile, "POST /api/memory/pending/{pending_id}/discard")

    def _run():
        from approval import write_approval as wa

        records = _pending_targets(target)
        discarded = sum(1 for rec in records if wa.discard_pending(wa.MEMORY, rec["id"]))
        return {"ok": True, "discarded": discarded, "remaining": wa.pending_count(wa.MEMORY)}

    return await config_scoped_to_thread(profile, _run)


# --- Operations: long-running text-output commands (doctor, audit, backup,
# import) are spawned as background actions whose logs the dashboard tails via
# /api/actions/{name}/status; cheap structured reads return JSON directly.


@router.post("/api/ops/doctor")
async def run_doctor(profile: Optional[str] = None):
    return _spawn_action(["doctor"], "doctor", log_msg="Failed to spawn doctor",
                         prefix="Failed to run doctor", profile=profile)


@router.post("/api/ops/security-audit")
async def run_security_audit(profile: Optional[str] = None):
    return _spawn_action(
        ["security", "audit"], "security-audit",
        log_msg="Failed to spawn security audit", prefix="Failed to run security audit", profile=profile,
    )


def _dashboard_backup_dir(profile: Optional[str] = None) -> Path:
    """``<profile home>/backups`` — the archive belongs to the profile it backs up."""
    with _config_profile_scope(profile):
        return get_hermes_home() / "backups"


def refuse_without_config_file(what: str) -> None:
    """409 before spawning *what* (a command that copies config.yaml) on a backend with no such
    file (Remote Config): the command would only fail mid-run with the same message. Clients
    read ``config_file_tooling`` on ``/api/status`` to disable the action up front."""
    try:
        require_file_tooling(what)
    except ConfigBackendUnavailable as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/api/ops/backup")
async def run_backup(body: BackupRequest, profile: Optional[str] = None):
    refuse_without_config_file("Backup")
    archive: Optional[Path] = None
    output = (body.output or "").strip()
    if not output:
        stamp = datetime.now().strftime("%Y-%m-%d-%H%M%S")
        archive = _dashboard_backup_dir(profile) / f"hermes-backup-{stamp}-{secrets.token_hex(4)}.zip"
        try:
            archive.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"Could not create backup directory: {exc}")
        output = str(archive)
    response = _spawn_action(["backup", "-o", output, *(["--routines-paused"] if body.routines_paused else [])],
                             "backup", log_msg="Failed to spawn backup", prefix="Failed to run backup", profile=profile)
    if archive is not None:
        response["archive"] = str(archive)
    return response


def _dashboard_backup_path(archive: str, profile: Optional[str]) -> Path:
    """``archive`` resolved, when it is a file in this profile's backups directory (403/404 else)."""
    try:
        backup_dir = _dashboard_backup_dir(profile).expanduser().resolve(strict=False)
        target = Path(archive).expanduser().resolve(strict=True)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Backup not found")
    except (OSError, RuntimeError):
        raise HTTPException(status_code=400, detail="Invalid backup path")
    if not _path_is_under(backup_dir, target):
        raise HTTPException(status_code=403, detail="Backup is outside the dashboard backup directory")
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Backup not found")
    return target


@router.get("/api/ops/backup/download")
async def download_dashboard_backup(archive: str, profile: Optional[str] = None):
    target = _dashboard_backup_path(archive, profile)
    return FileResponse(
        path=str(target), media_type="application/zip", filename=target.name, content_disposition_type="attachment",
    )


def _spawn_import(archive: str, force: bool, profile: Optional[str] = None, *, keep_host: bool = False,
                  messaging_off: bool = False, routines_paused: bool = False,
                  request_key: Optional[str] = None) -> dict:
    """``hermes import``; ``keep_host`` (the Hermes Cloud transfer and its undo) also forces it,
    ``messaging_off`` (the transfer only) brings the bots over switched off, and ``routines_paused``
    (the transfer only) brings the scheduled jobs over paused. The undo point the import
    takes is reported by ``/api/actions/import/status`` once it exists. One import runs at a time,
    and a repeated *request_key* answers with the import it started (``import_ops``)."""
    refuse_without_config_file("Restore")
    args = ["import", archive]
    if force or keep_host:
        args.append("--force")
    if keep_host:
        args.append("--keep-host")
    if keep_host and messaging_off:
        args.append("--messaging-off")
    if keep_host and routines_paused:
        args.append("--routines-paused")
    return import_ops.start_import(args, profile, request_key, undo_archive=archive if keep_host else None)


@router.post("/api/ops/import")
async def run_import(body: ImportRequest, profile: Optional[str] = None):
    profile = destructive_profile(profile, "POST /api/ops/import")
    archive = (body.archive or "").strip()
    if not archive:
        raise HTTPException(status_code=400, detail="archive path is required")
    if not os.path.isfile(archive):
        raise HTTPException(status_code=404, detail=f"Archive not found: {archive}")
    return _spawn_import(archive, body.force, profile, keep_host=body.keep_host, request_key=body.request_key)


def _safe_backup_upload_name(filename: str | None) -> str:
    name = Path(filename or "backup.zip").name.strip()
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip(".-") or "backup.zip"
    if not name.lower().endswith(".zip"):
        name = f"{name}.zip"
    return name


_FORM_TRUE = frozenset({"1", "true", "on", "yes"})


@router.post("/api/ops/import-upload")
async def run_import_upload(request: Request, profile: Optional[str] = None):
    # The multipart body is parsed here, not by File()/Form() params: FastAPI parses those before
    # the handler runs, spooling the whole archive to a temp file a refused restore never reads.
    profile = destructive_profile(profile, "POST /api/ops/import-upload")
    refuse_without_config_file("Restore")
    async with request.form() as form:
        file = form.get("file")
        if not isinstance(file, StarletteUploadFile):
            raise HTTPException(status_code=422, detail="Missing archive file")
        key = form.get("request_key")
        if key is not None and not isinstance(key, str):
            raise HTTPException(status_code=422, detail="request_key must be text")
        force = str(form.get("force") or "").strip().lower() in _FORM_TRUE
        return await _stage_import_upload(file, force, profile, key)


async def _stage_import_upload(file: StarletteUploadFile, force: bool, profile: Optional[str],
                               request_key: Optional[str]) -> dict:
    staging_dir = _dashboard_backup_dir(profile)
    try:
        staging_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not create import staging directory: {exc}")

    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    target = staging_dir / f"dashboard-import-{stamp}-{secrets.token_hex(4)}-{_safe_backup_upload_name(file.filename)}"
    total = await stream_upload_to_path(
        file, target, too_large="Archive is too large",
        not_writable="Import staging directory is not writable", write_failed="Could not write uploaded archive",
    )
    if not zipfile.is_zipfile(target):
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded archive is not a valid zip file")
    try:
        started = _spawn_import(str(target), force, profile, request_key=request_key)
    except HTTPException:
        target.unlink(missing_ok=True)
        raise
    if started.get("replayed"):
        target.unlink(missing_ok=True)
        return started
    return {**started, "archive": str(target), "uploaded_bytes": total}


@router.get("/api/ops/hooks")
async def list_hooks(profile: Optional[str] = None):
    """Configured shell hooks with consent (allowlist) status, whether the
    script is currently executable, and the valid hook events for the form."""
    def _run():
        from hermes_cli.config import load_config as _load_config
        from agent import shell_hooks

        valid_events = []
        with contextlib.suppress(Exception):
            from hermes_cli.plugins import VALID_HOOKS
            valid_events = sorted(VALID_HOOKS)

        specs = []
        try:
            specs = shell_hooks.iter_configured_hooks(_load_config())
        except Exception:
            _log.exception("iter_configured_hooks failed")

        out = []
        for spec in specs:
            entry = None
            executable = False
            with contextlib.suppress(Exception):
                entry = shell_hooks.allowlist_entry_for(spec.event, spec.command)
            with contextlib.suppress(Exception):
                executable = shell_hooks.script_is_executable(spec.command)
            out.append({
                "event": spec.event,
                "matcher": spec.matcher,
                "command": spec.command,
                "timeout": spec.timeout,
                "allowed": entry is not None,
                "approved_at": (entry or {}).get("approved_at"),
                "executable": executable,
            })
        return {"hooks": out, "valid_events": valid_events}

    return await config_scoped_to_thread(profile, _run)


def _hook_body_fields(body) -> tuple[str, str]:
    event = (body.event or "").strip()
    command = (body.command or "").strip()
    if not event or not command:
        raise HTTPException(status_code=400, detail="event and command are required")
    return event, command


@router.post("/api/ops/hooks")
async def create_hook(body: HookCreate, profile: Optional[str] = None):
    """Add a shell hook to config.yaml and optionally record consent.

    Shell hooks run arbitrary commands, so this is privileged: it writes the
    ``hooks:`` block and, with ``approve``, records the allowlist entry so the
    hook actually fires. Takes effect on the next session / gateway restart.
    """
    from agent import shell_hooks

    # Creating an auto-approved shell hook is strictly more privileged than removing one:
    # it writes an arbitrary command into `hooks:` and, with `approve`, into that profile's
    # consent allowlist. Same rule as DELETE — an unnamed profile is refused while several
    # are served rather than silently arming the launch profile.
    profile = destructive_profile(profile, "POST /api/ops/hooks")
    event, command = _hook_body_fields(body)
    valid_hooks = None
    with contextlib.suppress(Exception):
        from hermes_cli.plugins import VALID_HOOKS as valid_hooks
    if valid_hooks is not None and event not in valid_hooks:
        raise HTTPException(status_code=400, detail=f"Unknown event '{event}'. Valid: {', '.join(sorted(valid_hooks))}")

    def _run():
        with config_write_scope(profile):
            config_write_allowed_or_409("add shell hook")
            cfg = load_config()
            hooks_cfg = cfg.get("hooks")
            if not isinstance(hooks_cfg, dict):
                hooks_cfg = cfg["hooks"] = {}
            entries = hooks_cfg.get(event)
            if not isinstance(entries, list):
                entries = hooks_cfg[event] = []
            new_entry: dict[str, Any] = {"command": command}
            if body.matcher:
                new_entry["matcher"] = body.matcher
            if body.timeout is not None:
                new_entry["timeout"] = int(body.timeout)
            entries.append(new_entry)
            save_config(cfg)

        approved = False
        if body.approve:
            try:
                shell_hooks.record_approval(event, command)
                approved = True
            except Exception:
                _log.exception("hook consent record failed")
        return {"ok": True, "event": event, "command": command, "approved": approved}

    return await config_scoped_to_thread(profile, _run)


@router.delete("/api/ops/hooks")
async def delete_hook(body: HookDelete, profile: Optional[str] = None):
    """Remove a hook from config.yaml and revoke its consent allowlist entry."""
    from agent import shell_hooks

    profile = destructive_profile(profile, "DELETE /api/ops/hooks")
    event, command = _hook_body_fields(body)

    def _run():
        removed = False
        with config_write_scope(profile):
            config_write_allowed_or_409("remove shell hook")
            cfg = load_config()
            hooks_cfg = cfg.get("hooks")
            if isinstance(hooks_cfg, dict) and isinstance(hooks_cfg.get(event), list):
                before = len(hooks_cfg[event])
                hooks_cfg[event] = [
                    e for e in hooks_cfg[event]
                    if not (isinstance(e, dict) and e.get("command") == command)
                ]
                removed = len(hooks_cfg[event]) < before
                if not hooks_cfg[event]:
                    del hooks_cfg[event]
                if not hooks_cfg:
                    cfg.pop("hooks", None)
                save_config(cfg)
        # Revoke consent regardless so a re-add re-prompts.
        with contextlib.suppress(Exception):
            shell_hooks.revoke(command)
        return removed

    if not await config_scoped_to_thread(profile, _run):
        raise HTTPException(status_code=404, detail="No matching hook found")
    return {"ok": True}


@router.get("/api/ops/checkpoints")
async def list_checkpoints(profile: Optional[str] = None):
    """/rollback shadow-store checkpoints (read-only): count + size per session
    so the UI can show what a prune reclaims; pruning itself is a spawned CLI
    action so the confirmation logic stays in one place."""
    def _run():
        cp_dir = get_hermes_home() / "checkpoints"
        sessions = []
        total_bytes = 0
        if cp_dir.is_dir():
            with os.scandir(cp_dir) as scan:
                children = sorted((Path(e.path) for e in scan), key=lambda p: p.name)
            for child in children:
                if not child.is_dir():
                    continue
                size = count = 0
                for f in child.rglob("*"):
                    if f.is_file():
                        try:
                            size += f.stat().st_size
                            count += 1
                        except OSError:
                            pass
                total_bytes += size
                sessions.append({"session": child.name, "files": count, "bytes": size})
        return {"sessions": sessions, "total_bytes": total_bytes}

    return await config_scoped_to_thread(profile, _run)


@router.post("/api/ops/checkpoints/prune")
async def prune_checkpoints(profile: Optional[str] = None):
    return _spawn_action(
        ["checkpoints", "prune"], "checkpoints-prune",
        log_msg="Failed to spawn checkpoints prune", prefix="Failed to prune checkpoints",
        profile=destructive_profile(profile, "POST /api/ops/checkpoints/prune"),
    )
