"""MCP dashboard routes.

The OAuth flow registry (``_mcp_oauth_flows``) and the worker/helpers stay in
web_server — reached via the late-binding seam so tests that mutate
``web_server._mcp_oauth_flows`` or monkeypatch its helpers keep working.
"""

import asyncio
from contextlib import contextmanager, nullcontext
import hashlib
import json
from pathlib import Path
import secrets
import threading
import time
from typing import Any, Dict, Optional
import urllib.error
from urllib.parse import quote, urlencode
import urllib.request

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import HTMLResponse

from hermes_cli.config_backend import CONFIG_MUTATION_LOCK
from hermes_cli.oauth_callback_page import CALLBACK_SECURITY_HEADERS, render_oauth_callback_page
from hermes_cli.web_deps import late
from hermes_cli.web_server_mcp import _mcp_oauth_flows, _mcp_server_summary, normalize_mcp_server_create
from hermes_cli.web_models import MCPEnabledToggle, MCPServerCreate, MCPServersReplace, MCPServerToolsUpdate
from hermes_cli.web_routers._common import (
    _profile_scope, config_write_allowed_or_409, config_write_scope, env_write_allowed_or_409,
    log as _log,
)
from hermes_cli.web_routers.save_gate import SAVE_GATE

router = APIRouter()

_config_profile_scope = late("_config_profile_scope", "hermes_cli.web_server_profiles")
_require_token = late("_require_token")
_run_dashboard_mcp_oauth = late("_run_dashboard_mcp_oauth", "hermes_cli.web_server_mcp")
load_config = late("load_config", "hermes_cli.config")
save_config = late("save_config", "hermes_cli.config")

_mcp_oauth_flows_lock = threading.Lock()
_MCP_DASHBOARD_OAUTH_TTL = 15 * 60
_MAX_PENDING_MCP_OAUTH_FLOWS = 8


@contextmanager
def _profile_secret_scope(profile: Optional[str]):
    """Home + secret scope for a probe-class request (#109901). ``_config_profile_scope`` now binds
    the secret scope itself; this stays the probe/OAuth callers' name. Home-only, NOT
    ``_profile_scope``: the body can block for seconds and the latter holds the process-global
    skills lock."""
    with _config_profile_scope(profile):
        yield


def _secret_scoped(profile: Optional[str], fn):
    def _run():
        with _profile_secret_scope(profile):
            return fn()
    return _run


def _gc_mcp_oauth_flows() -> None:
    cutoff = time.time() - _MCP_DASHBOARD_OAUTH_TTL
    with _mcp_oauth_flows_lock:
        stale = [fid for fid, flow in _mcp_oauth_flows.items() if getattr(flow, "created_at", 0) < cutoff]
        for flow_id in stale:
            _mcp_oauth_flows.pop(flow_id, None)


def _mcp_oauth_callback_url(request: Request, server_name: str) -> str:
    """Externally reachable callback URL for a dashboard flow."""
    from hermes_cli.dashboard_auth.prefix import browser_base

    return f"{browser_base(request)}/api/mcp/oauth/callback/{quote(server_name, safe='')}"


_MCP_SERVERS_CACHE: dict[tuple, tuple[float, bytes, str]] = {}
_MCP_SERVERS_CACHE_LOCK = threading.Lock()
_MCP_SERVERS_TTL_S = 5.0


def _invalidate_mcp_servers_cache() -> None:
    with _MCP_SERVERS_CACHE_LOCK:
        _MCP_SERVERS_CACHE.clear()


def _mcp_stat_sig(p: Path) -> Optional[tuple[int, int]]:
    try:
        st = p.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


@router.get("/api/mcp/servers")
async def list_mcp_servers(request: Request, profile: Optional[str] = None):
    from hermes_cli.mcp_config import _get_mcp_servers

    def _read():
        from hermes_constants import get_hermes_home
        from tui_gateway.mcp_rpc_helpers import plugin_server_descriptions, server_configs_with_sources

        home = Path(get_hermes_home())
        key = (
            str(home),
            profile or "",
            _mcp_stat_sig(home / "config.yaml"),
            _mcp_stat_sig(home / ".env"),
            _mcp_stat_sig(home / "plugins"),
            id(_get_mcp_servers),
            id(server_configs_with_sources),
            id(plugin_server_descriptions),
        )
        now = time.monotonic()
        with _MCP_SERVERS_CACHE_LOCK:
            cached = _MCP_SERVERS_CACHE.get(key)
            if cached is not None and (now - cached[0]) < _MCP_SERVERS_TTL_S:
                return cached[1], cached[2]

        config_servers = _get_mcp_servers()
        servers, plugins = server_configs_with_sources(config_servers)
        descriptions = plugin_server_descriptions()
        payload = {"servers": [
            _mcp_server_summary(name, cfg, plugins[name], description=descriptions.get(name))
            for name, cfg in sorted(servers.items())
        ]}
        body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        etag = f'W/"{hashlib.sha256(body).hexdigest()[:16]}"'
        with _MCP_SERVERS_CACHE_LOCK:
            if len(_MCP_SERVERS_CACHE) >= 16:
                _MCP_SERVERS_CACHE.clear()
            _MCP_SERVERS_CACHE[key] = (time.monotonic(), body, etag)
        return body, etag

    body, etag = await asyncio.to_thread(_secret_scoped(profile, _read))
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers={"ETag": etag})
    return Response(content=body, media_type="application/json", headers={"ETag": etag})


@router.post("/api/mcp/servers")
async def add_mcp_server(body: MCPServerCreate, profile: Optional[str] = None):
    from hermes_cli.mcp_config import (
        _env_key_for_server, _get_mcp_servers, _save_bearer_auth_token, _save_mcp_server, record_mcp_install,
    )

    try:
        name, server_config, bearer_token = normalize_mcp_server_create(body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _save() -> bool:
        # _save_mcp_server does its own load→mutate→save; the duplicate-name
        # check sits under the same lock span so a concurrent add can't slip
        # between check and save.
        from tui_gateway.mcp_rpc_helpers import server_configs_with_sources

        with _profile_scope(body.profile or profile):
            config_write_allowed_or_409(f"add MCP server {name}")
            server_configs_with_sources({})  # a first plugin load can be slow: not while reads wait
            # A bearer token is two writes: .env, then the server that refers to it.
            with (SAVE_GATE.save() if bearer_token is not None else nullcontext()), CONFIG_MUTATION_LOCK:
                servers, plugins = server_configs_with_sources(_get_mcp_servers())
                if plugin := plugins.get(name):
                    raise HTTPException(
                        status_code=409,
                        detail=f"Server '{name}' is provided by plugin '{plugin}' and cannot be modified",
                    )
                if name in servers:
                    raise HTTPException(status_code=409, detail=f"Server '{name}' already exists")
                if bearer_token is not None:
                    env_write_allowed_or_409(_env_key_for_server(name), "set")
                    server_config["headers"] = _save_bearer_auth_token(name, bearer_token)
                return _save_mcp_server(name, server_config)

    def _run():
        saved = _save()
        # Outside the config mutation lock: a cold first metric call costs imports.
        with _profile_scope(body.profile or profile):
            record_mcp_install("url" if server_config.get("url") else "local", None,
                               "success" if saved else "failed", failure_class=None if saved else "config_rejected")
        if not saved:
            raise HTTPException(
                status_code=400, detail=f"Server '{name}' rejected: suspicious command/args configuration",
            )

    try:
        await asyncio.to_thread(_run)
    except HTTPException:
        raise
    except Exception as exc:
        _log.exception("POST /api/mcp/servers failed")
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _invalidate_mcp_servers_cache()
    return _mcp_server_summary(name, server_config)


@router.put("/api/mcp/servers")
async def replace_mcp_servers(body: MCPServersReplace, profile: Optional[str] = None):
    """Replace the entire ``mcp_servers`` map (the mcp.json editor's save) —
    the deep-merging ``/api/config`` can never delete a key or drop an
    ``enabled: false``, so removals wouldn't persist through it."""
    from hermes_cli.mcp_config import _replace_mcp_servers, changed_mcp_servers

    def _run():
        with config_write_scope(body.profile or profile):
            config_write_allowed_or_409("save the MCP server list")
            from tui_gateway.mcp_rpc_helpers import server_configs_with_sources

            _servers, plugins = server_configs_with_sources({})
            for name in changed_mcp_servers(body.servers):
                if plugin := plugins.get(name):
                    return False, [f"Server '{name}' is provided by plugin '{plugin}' and cannot be modified"]
            return _replace_mcp_servers(body.servers)

    ok, issues = await asyncio.to_thread(_run)
    if not ok:
        raise HTTPException(status_code=400, detail="; ".join(issues))
    _invalidate_mcp_servers_cache()
    return {"ok": True}


@router.delete("/api/mcp/servers/{name:path}")
async def remove_mcp_server(name: str, profile: Optional[str] = None):
    from hermes_cli.mcp_config import _get_mcp_servers, _remove_mcp_server

    def _run():
        with config_write_scope(profile):
            config_write_allowed_or_409(f"remove MCP server {name}")
            config_servers = _get_mcp_servers()
            from tui_gateway.mcp_rpc_helpers import server_configs_with_sources

            _servers, plugins = server_configs_with_sources(config_servers)
            if plugin := plugins.get(name):
                raise HTTPException(
                    status_code=409, detail=f"Server '{name}' is provided by plugin '{plugin}' and cannot be modified",
                )
            return _remove_mcp_server(name)

    if not await asyncio.to_thread(_run):
        raise HTTPException(status_code=404, detail=f"Server '{name}' not found")
    _invalidate_mcp_servers_cache()
    return {"ok": True}


@router.post("/api/mcp/servers/{name:path}/test")
async def test_mcp_server(name: str, profile: Optional[str] = None, refresh: bool = False):
    """Return cached tools from a live server when available, else connect, list tools, disconnect."""
    from hermes_cli.mcp_config import _get_mcp_servers, probe_or_live_mcp_server

    def _read():
        config_servers = _get_mcp_servers()
        from tui_gateway.mcp_rpc_helpers import server_configs_with_sources

        return server_configs_with_sources(config_servers)[0]

    servers = await asyncio.to_thread(_secret_scoped(profile, _read))
    if name not in servers:
        raise HTTPException(status_code=404, detail=f"Server '{name}' not found")

    def _probe():
        return probe_or_live_mcp_server(name, servers[name], refresh=refresh)

    try:  # probe blocks on a dedicated MCP event loop — keep it off the FastAPI loop
        result = await asyncio.to_thread(_secret_scoped(profile, _probe))
    except Exception as exc:
        from hermes_cli.mcp_config import redact_mcp_probe_text

        error = redact_mcp_probe_text(exc)
        _log.warning("MCP server '%s': test connection failed: %s", name, error or type(exc).__name__)
        return {"ok": False, "error": error, "tools": []}
    if not result["ok"]:
        return {"ok": False, "error": result.get("error", ""), "tools": []}
    payload: dict[str, Any] = {"ok": True, "tools": result["tools"]}
    if result.get("prompts") is not None:
        payload["prompts"] = result["prompts"]
    if result.get("resources") is not None:
        payload["resources"] = result["resources"]
    return payload


@router.post("/api/mcp/servers/{name:path}/auth")
async def auth_mcp_server(name: str, request: Request, profile: Optional[str] = None):
    """Start MCP OAuth and hand the authorization URL to the dashboard browser."""
    from hermes_cli.mcp_config import _get_mcp_servers
    from hermes_constants import get_hermes_home
    from tools.mcp.auth.flows import DashboardOAuthFlow, exception_message

    _require_token(request)
    _gc_mcp_oauth_flows()

    def _home() -> str:
        return str(get_hermes_home().expanduser().resolve(strict=False))

    process_home = _home()

    def _read():
        # The managed guard must read the SELECTED profile's `.managed` marker, so it runs
        # inside the same scope as the config read: leaving the scope first would check the
        # launch home instead, refusing a writable profile or allowing a locked one.
        with _profile_secret_scope(profile):
            config_servers = _get_mcp_servers()
            from tui_gateway.mcp_rpc_helpers import server_configs_with_sources

            servers, plugins = server_configs_with_sources(config_servers)
            if name not in servers:
                raise HTTPException(status_code=404, detail=f"Server '{name}' not found")
            plugin = plugins.get(name)
            if plugin is None:
                from hermes_cli.config_backend import ConfigIgnoredError, user_config_ignored

                if user_config_ignored():
                    raise HTTPException(status_code=400, detail=str(ConfigIgnoredError()))
                # The flow persists `auth: oauth` (and its client registration) through save_config.
                config_write_allowed_or_409(f"authorize MCP server {name}")
            return servers, plugin, _home()

    servers, plugin, flow_home = await asyncio.to_thread(_read)
    cfg = dict(servers[name])
    if not cfg.get("url"):
        raise HTTPException(status_code=400, detail="stdio servers authenticate via env keys, not OAuth")
    if cfg.get("headers") and cfg.get("auth") != "oauth":
        raise HTTPException(status_code=400, detail="This server uses header/API-key auth, not OAuth")
    cfg["auth"] = "oauth"

    flow_id = secrets.token_urlsafe(24)
    flow = DashboardOAuthFlow(
        flow_id=flow_id,
        server_name=name,
        hermes_home=flow_home,
        redirect_uri=(cfg.get("oauth") or {}).get("redirect_uri") or _mcp_oauth_callback_url(request, name),
        reconnect_live=flow_home == process_home,
        persist_config=plugin is None,
    )
    with _mcp_oauth_flows_lock:
        live = [f for f in _mcp_oauth_flows.values() if not f.worker_done]
        if len(live) >= _MAX_PENDING_MCP_OAUTH_FLOWS:
            raise HTTPException(status_code=429, detail="Too many MCP OAuth flows are already in progress")
        if any(f.server_name == name and f.hermes_home == flow_home for f in live):
            raise HTTPException(status_code=409, detail=f"MCP OAuth for '{name}' is already in progress")
        _mcp_oauth_flows[flow_id] = flow
    threading.Thread(target=_run_dashboard_mcp_oauth, args=(flow, cfg), daemon=True, name=f"mcp-oauth-{name}").start()
    try:
        await flow.wait_for_authorization_url(timeout=30)
    except Exception as exc:
        flow.mark_error(exception_message(exc))
    return flow.snapshot()


@router.get("/api/mcp/servers/{name:path}/auth")
async def mcp_server_sign_in(name: str, request: Request, profile: Optional[str] = None):
    """Whether *name* has a stored sign-in: after a failed new one, that is the one still in use."""
    from hermes_cli.mcp_config import stored_sign_in  # health: allow PLC0415 -- as the other MCP routes

    _require_token(request)
    return {"stored": await asyncio.to_thread(_secret_scoped(profile, lambda: stored_sign_in(name)))}


@router.post("/api/mcp/servers/{name:path}/sign-out")
async def sign_out_mcp_server(name: str, request: Request, profile: Optional[str] = None):
    """Delete the stored sign-in of *name*, as ``hermes mcp logout`` does. Its configuration stays."""
    from tools.mcp.auth.coordinator import get_manager  # health: allow PLC0415 -- loads the MCP SDK

    _require_token(request)
    await asyncio.to_thread(_secret_scoped(profile, lambda: get_manager().remove(name)))
    return {"ok": True}


def _lookup_mcp_oauth_flow(flow_id: str, profile: Optional[str]):
    """Return ``flow_id`` only when it belongs to the caller's resolved profile scope. No ``profile``
    is the request's own home (as on the start route), so the comparison always runs."""
    from hermes_constants import get_hermes_home, hermes_home_key

    flow = _mcp_oauth_flows.get(flow_id)
    if flow is None:
        return None
    with _profile_secret_scope(profile):
        expected_home = hermes_home_key(get_hermes_home())
    return flow if hermes_home_key(flow.hermes_home) == expected_home else None


@router.get("/api/mcp/oauth/flows/{flow_id}")
async def mcp_oauth_flow_status(flow_id: str, request: Request, profile: Optional[str] = None):
    _require_token(request)
    _gc_mcp_oauth_flows()
    flow = await asyncio.to_thread(_lookup_mcp_oauth_flow, flow_id, profile)
    if flow is None:
        raise HTTPException(status_code=404, detail="OAuth flow not found or expired")
    snapshot = flow.snapshot()
    snapshot["tools"] = flow.tools
    return snapshot


@router.delete("/api/mcp/oauth/flows/{flow_id}")
async def cancel_mcp_oauth_flow(flow_id: str, request: Request, profile: Optional[str] = None):
    """Cancel an in-flight flow. mark_error unblocks the worker so it frees the
    per-server "already in progress" slot — otherwise a renderer that stops
    polling leaves the flow squatting until the 300s callback timeout and every
    retry 409s. Idempotent: a settled flow is left as-is."""
    _require_token(request)
    flow = await asyncio.to_thread(_lookup_mcp_oauth_flow, flow_id, profile)
    if flow is None:  # expired/GC'd or outside this profile — not an error, and never cancel another profile's flow
        return {"ok": True, "status": "expired"}
    flow.mark_error("Cancelled by user", cancelled=True)
    return {"ok": True, "status": flow.snapshot()["status"]}


async def _callback_from_gateway(request: Request, params: dict[str, Optional[str]]) -> Optional[HTMLResponse]:
    """The gateway's own answer to a redirect this process has no flow for, or None.

    The browser returns to ``hermes serve`` or ``hermes dashboard``, but a chat card's sign-in runs in the
    gateway process. Only this home's gateway and those whose chats this process relays are asked, each at
    the address it published itself, and each checks the ``state`` as for any redirect. urllib, because it
    logs no URL: this one carries the code."""
    if not params["state"] or getattr(request.app.state, "gateway_runner", None) is not None:
        return None
    from hermes_cli.gateway_runtime import discover_gateway_endpoint
    from hermes_constants import get_process_hermes_home

    query = urlencode({key: value for key, value in params.items() if value is not None})

    def _ask(home) -> Optional[tuple[int, bytes]]:
        found = discover_gateway_endpoint(home, timeout=1.5)
        if found.endpoint is None:
            return None
        path = f"/api/mcp/oauth/callback/{quote(request.path_params['server_name'], safe='')}"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(f"{found.endpoint.api_origin}{path}?{query}", timeout=10) as reply:
                return reply.status, reply.read()
        except urllib.error.HTTPError as refused:
            with refused:
                return refused.code, refused.read()
        except OSError:
            return None

    answer = None
    relayed = getattr(getattr(request.app.state, "session_relay", None), "homes", ())
    for home in dict.fromkeys((get_process_hermes_home(), *relayed)):
        answer = await asyncio.to_thread(_ask, home) or answer
        if answer is not None and answer[0] != 404:
            break
    if answer is None:
        return None
    return HTMLResponse(answer[1], status_code=answer[0], headers=CALLBACK_SECURITY_HEADERS)


@router.get("/api/mcp/oauth/callback/{server_name:path}")
async def mcp_oauth_callback(
    request: Request,
    server_name: str,
    code: Optional[str] = None,
    state: Optional[str] = None,
    error: Optional[str] = None,
    iss: Optional[str] = None,
):
    _gc_mcp_oauth_flows()
    with _mcp_oauth_flows_lock:
        candidates = [
            flow for flow in _mcp_oauth_flows.values()
            if flow.server_name == server_name and flow.status == "authorization_required"
        ]
    flow = next((c for c in candidates if c.state_matches(state)), None)
    if flow is None:
        from tui_gateway.mcp_oauth_sessions import pending_flow_by_state  # health: allow PLC0415 -- as the other MCP routes
        flow = pending_flow_by_state(server_name, state)
    if flow is None:
        answered = await _callback_from_gateway(request, {"code": code, "state": state, "error": error, "iss": iss})
        if answered is not None:
            return answered
        return HTMLResponse(
            render_oauth_callback_page(
                heading="Sign-in link expired.",
                subtitle="Return to Hermes Agent and start sign-in again.",
                status="error",
                pill=server_name,
            ),
            status_code=404,
            headers=CALLBACK_SECURITY_HEADERS,
        )
    try:
        flow.deliver_callback(code=code, state=state, error=error, iss=iss)
    except ValueError as exc:
        return HTMLResponse(
            render_oauth_callback_page(
                heading="Sign-in link rejected.",
                subtitle="This callback was invalid or already used.",
                status="error",
                pill=server_name,
            ),
            status_code=409 if "already received" in str(exc) else 400,
            headers=CALLBACK_SECURITY_HEADERS,
        )
    if error:
        canceled = error == "access_denied"
        return HTMLResponse(
            render_oauth_callback_page(
                heading="Sign-in canceled." if canceled else "Authorization failed.",
                subtitle="Return to Hermes Agent for details.",
                status="canceled" if canceled else "error",
                pill=server_name,
            ),
            status_code=400,
            headers=CALLBACK_SECURITY_HEADERS,
        )
    return HTMLResponse(
        render_oauth_callback_page(
            heading="Authorization received.",
            subtitle="You can close this tab and return to Hermes Agent.",
            status="success",
            pill=server_name,
        ),
        headers=CALLBACK_SECURITY_HEADERS,
    )


@router.put("/api/mcp/servers/{name:path}/enabled")
async def set_mcp_server_enabled(name: str, body: MCPEnabledToggle, profile: Optional[str] = None):
    """Toggle ``enabled`` for config or plugin MCP servers."""
    from hermes_cli.mcp_config import save_mcp_server_enabled

    def _run():
        with config_write_scope(body.profile or profile):
            try:
                enabled = save_mcp_server_enabled(name, body.enabled)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except PermissionError as exc:  # managed install / administrator-pinned setting
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "name": name, "enabled": enabled}

    res = await asyncio.to_thread(_run)
    _invalidate_mcp_servers_cache()
    return res


@router.put("/api/mcp/servers/{name:path}/tools")
async def set_mcp_server_tools(name: str, body: MCPServerToolsUpdate, profile: Optional[str] = None):
    """Persist per-server include/exclude tool filters for both config and plugin MCP servers."""
    from hermes_cli.mcp_config import save_mcp_server_tools_filter

    def _run():
        with config_write_scope(body.profile or profile):
            try:
                tools = save_mcp_server_tools_filter(name, include=body.include, exclude=body.exclude)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except PermissionError as exc:  # managed install / administrator-pinned setting
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "name": name, "tools": tools}

    res = await asyncio.to_thread(_run)
    _invalidate_mcp_servers_cache()
    return res


@router.get("/api/mcp/catalog")
async def list_removed_catalog():
    """The in-tree MCP catalog is gone; released desktops and dashboards still poll this route."""
    return {"entries": [], "diagnostics": []}


@router.post("/api/mcp/catalog/install")
async def install_removed_catalog_entry():
    raise HTTPException(
        status_code=410,
        detail="The MCP catalog was removed. Add the server with "
        "`hermes mcp add <name> --url <url> [--auth oauth]` or POST /api/mcp/servers.",
    )
