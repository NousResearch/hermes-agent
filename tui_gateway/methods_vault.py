"""Credential-vault JSON-RPC handlers — the Desktop's door to the local vault.

The Desktop's Settings → Credential Vault panel manages the encrypted,
model-blind vault (``agent/vault_store.py``) over the same localhost WS
JSON-RPC channel every other Settings surface uses. Contracts:

- ``vault.list``   → metadata only ({id, kind, label, origin, created_at,
  and for logins identifier/identifier_type — identifiers are visible
  metadata by design}); passwords NEVER appear in any response.
- ``vault.add``    → validates via ``VaultStore.add_item``; the secret
  payload arrives over the local RPC channel, goes straight into the
  encrypted store, and is never logged. Error strings are defensively
  scrubbed with ``scrub_secret_from_text`` before they leave the handler.
- ``vault.update`` → edits a LOCAL item in place: ``label?``, ``origin?`` and a partial ``secret?``
  (a field left out keeps its stored value, so a blank password keeps the saved one). Same
  validation and error scrubbing as ``vault.add``; the result is ``{id}`` only.
- ``vault.remove`` → {removed: bool}.
- ``vault.sources`` / ``vault.source.set`` → external password-manager status and enable toggle.
- ``vault.preview.fill`` → the Browser bar's key button: fill a saved login (identifier + password) into
  the in-app browser tab the renderer pinned. The secret is resolved here and written through
  ``preview.act`` server requests on the calling socket; the result carries counts and the origin only.
- ``vault.unlock`` / ``vault.lock`` → profile-scoped unlock of a manager from Settings; the master
  password is consumed by the manager CLI through its non-interactive channel and never stored
  or logged.

Every handler honours ``params.profile`` (app-global remote mode serves several profiles from one
backend): the requested profile's HERMES_HOME and secret scope are bound around the body, so the
vault file, manager config and manager tokens all resolve to that profile.

Handlers are rebound onto server.py's globals at install time (see
method_ctx.py) and may reference server module globals (``_ok``, ``_err``).
"""

from .method_ctx import HandlerRegistry

_registry = HandlerRegistry()
method = _registry.method
# server.py's ``@_profile_scoped`` (applied at install): the one scoping path every RPC uses, so the
# launch profile (no ``params.profile``) keeps its secret scope bound once the process multiplexes
# instead of its manager-token reads raising ``UnscopedSecretError``.
_profile_scoped = _registry.profile_scoped

# JSON-RPC error code 5095 = vault failure (validation + store errors).
# Kept as a literal inside handler bodies: handlers are rebound onto
# server.py's globals, so module-level constants are not reachable there.


@method("vault.list")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """Metadata-only listing across every enabled backend (local + unlocked password managers).
    Each item carries ``backend``; locked managers contribute nothing (see vault.sources)."""
    try:
        from agent.vault_backends import UnlockRequired, enabled_backends

        items = []
        for backend in enabled_backends():
            if backend.needs_unlock and not backend.is_unlocked():
                continue
            try:
                metadata = backend.list_items()
            except UnlockRequired:
                # A manager can reject an expired session during the read. Keep other sources visible.
                continue
            items.extend({**meta.to_dict(), "backend": backend.name} for meta in metadata)
        return _ok(rid, {"items": items})
    except Exception as e:
        return _err(rid, 5095, str(e))


@method("vault.sources")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """Status of every login source: {name, display_name, enabled, needs_unlock, unlocked, installed}."""
    from agent.vault_backends import enabled_backends
    from agent.vault_backends.base import external_backend_classes, is_installed

    enabled = {b.name: b for b in enabled_backends()}
    rows = [{"name": "local", "display_name": "Hermes vault", "enabled": True, "needs_unlock": False,
             "unlocked": True, "installed": True}]
    for cls in external_backend_classes():
        live = enabled.get(cls.name)
        rows.append({"name": cls.name, "display_name": cls.display_name, "enabled": live is not None,
                     "needs_unlock": True, "unlocked": bool(live and live.is_unlocked()),
                     "installed": is_installed(cls.name)})
    return _ok(rid, {"sources": rows})


@method("vault.source.set")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """Enable/disable an external manager: writes ``vault.<name>.enabled`` and locks it when disabling."""
    # Owner-only control surface (design §3/§7): writes the profile's vault config and
    # changes which credential backends the profile unlocks.
    from tui_gateway.rbac_owner_gate import OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE, owner_denied
    if owner_denied():
        return _err(rid, OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE)
    from agent.vault_backends.base import external_backend_classes
    from agent.vault_backends.unlock import lock
    from hermes_cli.config import _ensure_dict, load_config, save_config
    from hermes_cli.config_backend import refuse_ignored_write

    name = str(params.get("name") or "")
    if name not in {cls.name for cls in external_backend_classes()}:
        return _err(rid, 5095, f"unknown vault source: {name}")
    enabled = bool(params.get("enabled"))
    cfg = load_config()
    section = _ensure_dict(_ensure_dict(cfg, "vault"), name)
    if enabled:
        section.pop("enabled", None)  # detected managers are on by default; this removes the opt-out
    else:
        section["enabled"] = False
    if not enabled:
        refuse_ignored_write()  # before the lock, which the refused save would not undo
        lock(name)
    save_config(cfg)
    return _ok(rid, {"name": name, "enabled": enabled})


@method("vault.unlock")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """Unlock a manager with the master password typed in the Settings dialog (consumed by the CLI on stdin)."""
    # Owner-only control surface (design §3/§7): unlocking widens the credentials the profile's
    # agent tools (browser_vault) can use.
    from tui_gateway.rbac_owner_gate import OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE, owner_denied
    if owner_denied():
        return _err(rid, OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE)
    from agent.vault_backends import enabled_backends

    name = str(params.get("name") or "")
    password = str(params.get("password") or "")
    backend = next((b for b in enabled_backends() if b.name == name and b.needs_unlock), None)
    if backend is None:
        return _err(rid, 5095, f"{name} is not an enabled password manager")
    if not password:
        return _err(rid, 5095, "master password is required")
    try:
        backend.unlock(password)  # type: ignore[attr-defined]
    except Exception as e:
        return _err(rid, 5095, str(e).replace(password, "[REDACTED]"))
    finally:
        del password
    return _ok(rid, {"name": name, "unlocked": True})


@method("vault.lock")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """Forget a manager's session token (or every one when ``name`` is omitted)."""
    from agent.vault_backends.unlock import lock

    name = params.get("name")
    lock(str(name) if name else None)
    return _ok(rid, {"locked": True})


@method("vault.add")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """Add a vault item. ``secret`` values go straight into the encrypted store.

    Params: ``kind`` (login|payment|address), ``label``, ``origin?``,
    ``secret`` (dict). Result: ``{id}`` — metadata only. Exception text is
    scrubbed of secret values before it can reach a response or a log line.
    """
    # Owner-only control surface (design §3/§7): writes the profile's credential store.
    from tui_gateway.rbac_owner_gate import OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE, owner_denied
    if owner_denied():
        return _err(rid, OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE)
    from agent.vault_store import (
        VaultError,
        get_vault_store,
        scrub_secret_from_text,
    )

    secret = params.get("secret")
    if not isinstance(secret, dict) or not secret:
        return _err(rid, 5095, "secret payload is required")
    try:
        meta = get_vault_store().add_item(
            kind=str(params.get("kind") or ""),
            label=str(params.get("label") or ""),
            origin=(str(params.get("origin")) if params.get("origin") else None),
            secret=secret,
        )
        return _ok(rid, {"id": meta.id})
    except VaultError as e:
        # VaultError messages are metadata-safe by contract, but scrub anyway.
        return _err(rid, 5095, scrub_secret_from_text(str(e), secret))
    except Exception as e:
        return _err(rid, 5095, scrub_secret_from_text(str(e), secret))


@method("vault.update")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """Edit a local vault item. ``secret`` is partial: a field left out keeps its stored value.

    Params: ``id``, ``expected_revision?``, ``label?``, ``origin?``, ``secret?`` (dict). ``kind`` is fixed at creation.
    Result: ``{id}`` — metadata only. Exception text is scrubbed of secret values.
    """
    # Owner-only control surface (design §3/§7): rewrites a stored credential (origin, label, secret).
    from tui_gateway.rbac_owner_gate import OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE, owner_denied
    if owner_denied():
        return _err(rid, OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE)
    from agent.vault_store import VaultError, VaultRevisionConflict, get_vault_store, scrub_secret_from_text

    item_id = str(params.get("id") or "")
    if not item_id:
        return _err(rid, 5095, "id is required")  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
    secret = params.get("secret")
    if secret is not None and not isinstance(secret, dict):
        return _err(rid, 5095, "secret must be an object")  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
    secret = secret or {}
    try:
        meta = get_vault_store().update_item(
            item_id,
            expected_revision=params.get("expected_revision"),
            label=(str(params["label"]) if params.get("label") is not None else None),
            origin=(str(params["origin"]) if params.get("origin") is not None else None),
            secret=secret,
        )
        return _ok(rid, {"id": meta.id})  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
    except VaultRevisionConflict as e:
        return _err(rid, 5195, str(e))  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
    except VaultError as e:
        # VaultError messages are metadata-safe by contract, but scrub anyway (as vault.add does).
        return _err(rid, 5095, scrub_secret_from_text(str(e), secret))  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
    except Exception as e:  # health: allow BLE001 -- any store failure becomes a scrubbed RPC error, as in vault.add
        return _err(rid, 5095, scrub_secret_from_text(str(e), secret))  # ty: ignore[unresolved-reference]  # rebound onto server.py globals


@method("vault.remove")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """Remove a vault item by id. Result: ``{removed: bool}``."""
    # Owner-only control surface (design §3/§7): deletes a stored profile credential.
    from tui_gateway.rbac_owner_gate import OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE, owner_denied
    if owner_denied():
        return _err(rid, OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE)
    try:
        from agent.vault_store import get_vault_store

        item_id = str(params.get("id") or "")
        if not item_id:
            return _err(rid, 5095, "id is required")
        return _ok(rid, {"removed": get_vault_store().remove_item(item_id)})
    except Exception as e:
        return _err(rid, 5095, str(e))


@method("vault.preview.fill")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """Fill login ``handle`` into the in-app browser tab the renderer pinned as ``target``. Same vault path
    as the agent's ``browser_vault`` fill (origin guard before any secret read, re-asserted in the page;
    nonce-bound fields; redaction registration); never submits. Each page script travels as a session-less
    ``preview.act`` request on THIS socket, so only the window that asked can answer it."""
    import json as _json

    # Owner-only control surface (design §3/§7): hands a stored login (identifier + password) to a page.
    from tui_gateway.rbac_owner_gate import OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE, owner_denied
    if owner_denied():
        return _err(rid, OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE)
    from tools.browser_vault_preview import run_preview_vault
    from tools.browser_vault_tool import browser_vault_fill
    from tui_gateway import server_requests
    from tui_gateway.transport import current_transport

    from agent.vault_backends import UnlockRequired, backend_for_handle

    handle, target = str(params.get("handle") or ""), str(params.get("target") or "")
    if not handle or not target:
        return _err(rid, 5095, "handle and target are required")
    backend = backend_for_handle(handle)
    try:
        meta = backend.get_meta(handle) if backend is not None else None
    except UnlockRequired:
        return _ok(rid, {"success": False, "error_type": "unlock_required",
                         "error": f"Unlock {backend.display_name} first."})
    if meta is None or meta.kind != "login":
        return _err(rid, 5095, "no saved login with this handle")

    caller = current_transport()

    def ask(payload: dict):
        # Pinned to the socket that asked: only the window that minted ``target`` gets the scripts.
        answer = server_requests.send("preview.act", "", dict(payload), timeout=30, transport=caller)
        return (answer or {}).get("value", "")

    raw = run_preview_vault(ask, lambda: browser_vault_fill(handle, task_id="desktop-browser-bar", with_identifier=True),
                            target=target)
    out = _json.loads(raw)
    return _ok(rid, {key: out[key] for key in ("success", "filled_fields", "origin", "error", "error_type") if key in out})


def register(server) -> None:
    """Bind this module's handlers onto ``server``'s globals and registry."""
    _registry.install(server)
    # ``vault.preview.fill`` round-trips page scripts through the renderer; ``vault.list`` can now
    # prepare the real-profile snapshot and launch Chrome (up to ~30 s) the first time the browser
    # login source is listed. Both must run on the RPC pool, never the socket's ordered request
    # reader, or they hold later requests — Stop included — behind that work.
    server._LONG_HANDLERS = server._LONG_HANDLERS | {"vault.preview.fill", "vault.list"}
