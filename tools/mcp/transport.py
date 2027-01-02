"""Transport bring-up for MCPServerTask: stdio spawn (OSV preflight, cached-npx swap, child PID
ledger + death-supervisor registration), Streamable HTTP / SSE connect (preflight, identity header, client certs, OAuth),
protocol negotiation and initial tool discovery. Split from tools/mcp/client.py."""

import codecs
from dataclasses import dataclass
import glob
import hashlib
import shutil
import subprocess
import sys
from typing import List, Tuple
from hermes_cli.config_env_refs import env_ref_scan_text
from hermes_cli.stderr_timestamp import stamp_line, timestamp
from tools.mcp.credential_values import publish_server_credentials
from tools.mcp.models import _env_ref_name, _prepend_path
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Set
from hermes_constants import get_hermes_home
from hermes_scope import carry
from utils import atomic_write_text, normalize_proxy_url
from agent.deadline import clamp_timeout
from agent.redact import _redact_enabled, _redact_private_key_blocks, redact_log_urls, redact_sensitive_text
from agent.redaction.cut import hidden_tail
from agent.proxy_bypass import is_loopback_host, should_bypass_proxy
from agent import runtime_cwd as _runtime_cwd
from tools.mcp.errors import (
    _MCP_HTTP_MAX_BODY_BYTES,
    NonMcpEndpointError,
    _apply_identity_header,
    _build_http_ssl_verify,
    _clear_prior_rpc_status,
    _make_http_rejection_recorder,
    _make_mcp_body_cap_transport,
    _make_redirect_header_stripper,
)
from tools.mcp.runtime import (
    _orphan_stdio_pid_servers,
    _orphan_stdio_pids,
    _stdio_pgids,
    _stdio_pids,
    _stdio_starttimes,
    _leader_start_time,
)
from hermes_cli.process_identity import own_process_groups, register_child, release_process_groups
from tools.mcp.config_values import config_text, configured_headers
from tools.mcp.models import _resolve_tool_timeout, get_runtime_store

logger = logging.getLogger("tools.mcp.client")
_store = get_runtime_store()

_MCP_CONTENT_TYPES = ("application/json", "text/event-stream")

_PROBE_INITIALIZE_BODY = (
    '{"jsonrpc":"2.0","id":"_probe","method":"initialize","params":{"protocolVersion":"2025-03-26",'
    '"capabilities":{},"clientInfo":{"name":"hermes-probe","version":"0.1"}}}')


def _content_type_base(resp) -> str:
    """``content-type`` header of *resp* without parameters, lowercased."""
    return resp.headers.get("content-type", "").split(";")[0].strip().lower()


def _is_2xx(resp) -> bool:
    return 200 <= resp.status_code < 300


def _present(**kwargs) -> dict:
    """*kwargs* minus the ``None`` values (optional httpx client arguments)."""
    return {k: v for k, v in kwargs.items() if v is not None}


_MIN_HTTP_READ_TIMEOUT = 300.0


def _resolve_http_read_timeout(config: Optional[dict]) -> float:
    """HTTP/SSE read timeout: at least 300s for idle streams, raised to the server's tool timeout when larger."""
    clamped = clamp_timeout(_resolve_tool_timeout(config or {}))
    return max(_MIN_HTTP_READ_TIMEOUT, clamped if clamped is not None else _MIN_HTTP_READ_TIMEOUT)


def _mcp_proxy_mounts(httpx_mod, url: str, ssl_verify, client_cert, server_name: str = "") -> Optional[dict]:
    """Proxy transports for the caller-owned MCP HTTP client, or ``None`` for a direct connect.

    httpx auto-detects proxies only when ``transport is None``
    (``allow_env_proxies = trust_env and transport is None``). The wire-body cap is exactly that
    custom transport, so HTTP_PROXY / HTTPS_PROXY and the OS (Windows-registry / macOS) proxy were
    silently ignored for every HTTP/SSE MCP server: on a network that reaches the MCP host only
    through a proxy, the connect failed with ``All connection attempts failed`` and the server was
    parked. Rebuild httpx's own behaviour as explicit ``mounts`` — same source order (environment
    first, then the OS proxy), ``NO_PROXY`` / platform bypass list respected, ``socks://``
    normalized, and TLS settings identical to the transport they accompany.

    NO_PROXY goes through ``agent.proxy_bypass.should_bypass_proxy`` — the one matcher the LLM
    transport and the gateway adapters use (CIDR ranges and ``*.host`` forms the stdlib check
    does not understand) — plus ``urllib.request.proxy_bypass`` for the OS bypass list
    (Windows ``ProxyOverride`` / macOS exceptions). Loopback is never dialed through a proxy
    (``agent.proxy_bypass.is_loopback_host``), NO_PROXY or not.

    A mount wins over ``transport=`` for the URLs it matches, so each proxy transport is wrapped in
    the same wire-body cap as the direct one. A proxy the installed httpx cannot build (e.g.
    ``socks://`` without socksio) raises here and surfaces as this server's connect error.
    """
    host = urllib.parse.urlsplit(url).hostname or ""
    if not host or is_loopback_host(host) or should_bypass_proxy(url) or urllib.request.proxy_bypass(host):
        return None
    proxies = urllib.request.getproxies()
    mounts: dict = {}
    effective_verify = _build_http_ssl_verify(ssl_verify, client_cert)
    for scheme in ("http", "https"):
        proxy_url = normalize_proxy_url(proxies.get(scheme) or proxies.get("all"))
        if not proxy_url:
            continue
        mounts[f"{scheme}://"] = _make_mcp_body_cap_transport(
            httpx_mod,
            httpx_mod.AsyncHTTPTransport(proxy=proxy_url, verify=effective_verify),
        )
    return mounts or None


def _build_mcp_http_client(
    httpx_mod,
    url: str,
    *,
    headers: Optional[dict],
    timeout,
    ssl_verify: Any,
    client_cert: Any,
    oauth_auth: Any = None,
    strict_redirect_headers: bool = False,
    configured_header_names: Optional[set] = None,
    rejection_sink: Optional[dict] = None,
    server_name: str = "",
):
    """Build a caller-owned httpx/httpx2 AsyncClient with body-cap, unified SSLContext mTLS,
    proxy mounts, redirect-header boundary, and optional rejection recorder. It never follows a
    redirect on its own: the SDK transports follow the same-origin ones themselves, and any other
    target is a server-chosen address (loopback, cloud metadata) that must not get this server's headers."""
    effective_verify = _build_http_ssl_verify(ssl_verify, client_cert)
    inner_transport = httpx_mod.AsyncHTTPTransport(verify=effective_verify)
    mounts = _mcp_proxy_mounts(httpx_mod, url, effective_verify, None, server_name)
    build_client = _make_redirect_header_stripper(
        httpx_mod,
        httpx_mod.URL(url),
        strict=strict_redirect_headers,
        configured_header_names=configured_header_names or set(),
    )
    kwargs: dict = {
        "follow_redirects": False,
        "timeout": timeout,
        "transport": _make_mcp_body_cap_transport(httpx_mod, inner_transport),
        **_present(mounts=mounts, headers=headers or None, auth=oauth_auth),
    }
    if rejection_sink is not None:
        kwargs["event_hooks"] = {
            "request": [_clear_prior_rpc_status],
            "response": [_make_http_rejection_recorder(rejection_sink)],
        }
    return build_client(**kwargs)


def _pgroup_alive(pgid: Optional[int]) -> bool:
    """Signal 0 to the group succeeds iff any member is alive (POSIX only)."""
    if pgid is None:
        return False
    try:
        os.killpg(pgid, 0)  # windows-footgun: ok — guarded by AttributeError below
        return True
    except (AttributeError, TypeError, OSError):
        return False


class LiveEndpointUnavailable(ConnectionError):
    """A declared runtime file did not provide a usable live endpoint."""


def _live_endpoint(server_name: str) -> Optional[tuple[str, dict]]:
    from agent.redact import register_vault_redaction_value
    from hermes_platform import declaration
    from hermes_platform.host import facts
    from hermes_platform.resolver.app import AppResolver
    from tools.mcp.errors import liveness_for

    live = liveness_for(server_name)
    if live.kind != "server_json":
        return None
    decl = declaration.lookup(server_name)
    definition = decl.app_for(facts.os_family()) if decl is not None else None
    endpoint = AppResolver(live.app_definition(definition)).endpoint() if definition is not None else None
    if endpoint is None:
        raise LiveEndpointUnavailable(f"MCP server '{server_name}' has no usable live endpoint")
    if endpoint.token:
        register_vault_redaction_value(endpoint.token)
    headers = {"Authorization": f"Bearer {endpoint.token}"} if endpoint.token else {}
    return endpoint.url, headers


def _http_endpoint(server_name: str, config: dict) -> tuple[str, dict]:
    """URL + configured headers, overlaid by a ``server_json`` live endpoint's URL and bearer."""
    url, headers = config["url"], configured_headers(config)
    live = _live_endpoint(server_name)
    if live is not None:
        url, live_headers = live
        headers.update(live_headers)
    return url, headers


def _stdio_launch(config: dict) -> tuple:
    """(command, env, cwd) a stdio child is spawned with, resolved in the current profile's scope."""
    command, env = _resolve_stdio_command(config["command"], _build_safe_env(config.get("env")))
    cwd = config.get("cwd")
    if cwd is None:
        cwd = _runtime_cwd.resolve_context_cwd() or None
    elif isinstance(cwd, str):
        cwd = os.path.expanduser(cwd)  # like `command:`; the spawn never runs a shell to expand `~`
    return command, env, cwd


def _connect_inputs(server_name: str, config: dict) -> tuple[list, set]:
    """What a connection is opened with, resolved in the current profile's scope: stdio
    ``[command, env, cwd]``; HTTP ``[url, headers]`` after the live endpoint and the identity
    header. The owner hashes this very list and an adopter recomputes it, so both digests are
    built from one code path. Also returns the configured header names (HTTP only), captured
    before the identity header is merged in, for the strict-redirect boundary. The credentials in
    it are masked by exact value from here on."""
    if "url" in config:
        url, headers = _http_endpoint(server_name, config)
        publish_server_credentials(server_name, headers, url)
        configured_header_names = {key.lower() for key in headers}
        return [url, _apply_identity_header(server_name, config, headers)], configured_header_names
    command, env, cwd = _stdio_launch(config)
    publish_server_credentials(server_name, {name: env.get(name) for name in config.get("env") or {}})
    return [command, env, cwd], set()


def _track_spawned_children(server_name: str, new_pids: set[int]) -> None:
    """Ledger freshly spawned stdio children (pids, pgids, spawn ledger)."""
    new_pgids: dict[int, int] = {}
    new_starts: dict[int, int] = {}
    for pid in new_pids:
        try:
            new_pgids[pid] = os.getpgid(pid)
        except ProcessLookupError:
            new_pgids[pid] = pid
        except (AttributeError, OSError):
            pass
        start = _leader_start_time(pid)
        if start is not None:
            new_starts[pid] = start
    with _store.lock:
        _stdio_pids.update(dict.fromkeys(new_pids, server_name))
        _stdio_pgids.update(new_pgids)
        _stdio_starttimes.update(new_starts)
    for pid in new_pids:
        try:
            register_child(pid, "mcp-helper")
        except Exception:
            logger.debug("spawn-ledger register_child failed for MCP helper pid %s", pid, exc_info=True)
    own_process_groups(new_pgids.values())


def _release_spawned_children(server_name: str, new_pids: set[int]) -> None:
    """Drop child ledger entries; still-alive children/pgroups are marked orphaned for sweep."""
    from gateway.status import _pid_exists  # health: allow PLC0415 -- avoid gateway import on CLI startup
    released_pgids: list = []
    with _store.lock:
        for pid in new_pids:
            _stdio_pids.pop(pid, None)
            if _pid_exists(pid) or _pgroup_alive(_stdio_pgids.get(pid)):
                _orphan_stdio_pids.add(pid)
                _orphan_stdio_pid_servers[pid] = server_name
            else:
                dropped = _stdio_pgids.pop(pid, None)
                if dropped is not None:
                    released_pgids.append(dropped)
                _stdio_starttimes.pop(pid, None)
    release_process_groups(released_pgids)


async def _preflight_content_type_url(
    server_name: str,
    url: str,
    *,
    headers: Optional[dict] = None,
    ssl_verify: Any = True,
    client_cert: Any = None,
    timeout: float = 5.0,
    strict_redirect_headers: bool = False,
) -> None:
    """Reject definite non-MCP 2xx web pages quickly outside the SDK task group."""
    try:
        import httpx as _httpx  # health: allow PLC0415 -- keep httpx lazy on CLI startup
    except ImportError:
        return

    def _non_mcp_2xx(resp) -> bool:
        ct = _content_type_base(resp)
        return _is_2xx(resp) and bool(ct) and ct not in _MCP_CONTENT_TYPES

    probe_headers = dict(headers) if headers else {}
    try:
        async with _build_mcp_http_client(
            _httpx,
            url,
            headers=None,
            timeout=_httpx.Timeout(timeout),
            ssl_verify=ssl_verify,
            client_cert=client_cert,
            strict_redirect_headers=strict_redirect_headers,
            configured_header_names={key.lower() for key in probe_headers},
            server_name=server_name,
        ) as client:
            resp = await client.head(url, headers=probe_headers)
            if resp.status_code in (405, 501):
                resp = await client.get(url, headers=probe_headers)
            if _non_mcp_2xx(resp):
                post_resp = await client.post(
                    url,
                    content=_PROBE_INITIALIZE_BODY,
                    headers={
                        **probe_headers,
                        "Content-Type": "application/json",
                        "Accept": "application/json, text/event-stream",
                    },
                )
                if _is_2xx(post_resp) and _content_type_base(post_resp) in _MCP_CONTENT_TYPES:
                    resp = post_resp
    except _httpx.HTTPError:
        return
    if not _non_mcp_2xx(resp):
        return
    ct_base = _content_type_base(resp)
    from agent.redact import redact_sensitive_text  # health: allow PLC0415 -- lazy redactor on error path
    shown = redact_sensitive_text(str(url), redact_url_credentials=True)
    raise NonMcpEndpointError(
        f"MCP server '{server_name}' at {shown} returned Content-Type '{ct_base}', not an MCP "
        f"response (expected one of: {', '.join(_MCP_CONTENT_TYPES)}). The URL most likely "
        "points at a web page rather than an MCP endpoint — check it resolves to a Streamable "
        "HTTP / SSE endpoint (e.g. https://host/mcp, not https://host/)."
    )


_OSV_TIMEOUT = 3.0
_OSV_CACHE_MAX_ENTRIES = 256
_OSV_DISK_CACHE_VERSION = 2
_OSV_PINNED_SOFT_TTL_S = 86400.0
_OSV_PINNED_HARD_TTL_S = 172800.0
_OSV_UNPINNED_SOFT_TTL_S = 3600.0
_OSV_UNPINNED_HARD_TTL_S = 21600.0
_OSV_MALWARE_TTL_S = 86400.0
_OSV_ERROR_NEGATIVE_TTL_S = 60.0


@dataclass(frozen=True)
class _OsvCacheEntry:
    verdict: Optional[str]
    soft_expiry: float
    hard_expiry: float
    is_error: bool = False


_osv_caches: dict[Optional[Path], dict[tuple[str, str, Optional[str]], _OsvCacheEntry]] = {}
_osv_loaded_paths: set[Optional[Path]] = set()
_osv_inflight: dict[tuple[Optional[Path], tuple[str, str, Optional[str]]], threading.Event] = {}
_osv_cache_lock = threading.Lock()
_ECOSYSTEM_BY_COMMAND = {
    "npx": "npm",
    "npx.cmd": "npm",
    "uvx": "PyPI",
    "uvx.cmd": "PyPI",
    "uvx.exe": "PyPI",
    "pipx": "PyPI",
    "pipx.exe": "PyPI",
}


def reset_osv_cache_for_tests() -> None:
    with _osv_cache_lock:
        _osv_caches.clear()
        _osv_loaded_paths.clear()
        _osv_inflight.clear()


def _osv_disk_cache_path() -> Optional[Path]:
    try:
        cache_dir = get_hermes_home() / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        return (cache_dir / "osv_check.json").resolve()
    except OSError:
        return None


def _osv_load_disk_cache(path: Optional[Path]) -> dict[tuple[str, str, Optional[str]], _OsvCacheEntry]:
    cache = _osv_caches.setdefault(path, {})
    if path in _osv_loaded_paths:
        return cache
    if path is None:
        _osv_loaded_paths.add(None)
        return cache
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
    except (FileNotFoundError, ValueError):
        data = None
    except OSError:
        return cache
    _osv_loaded_paths.add(path)
    if not isinstance(data, dict) or data.get("version") not in (1, _OSV_DISK_CACHE_VERSION):
        return cache
    now = time.time()
    for key_str, entry in data.get("entries", {}).items():
        if not isinstance(entry, dict):
            continue
        result = entry.get("result")
        soft = entry.get("soft_expiry", entry.get("expiry"))
        hard = entry.get("hard_expiry", soft)
        if soft is None or hard is None or hard <= now:
            continue
        parts = key_str.split("|", 2)
        if len(parts) == 3:
            key = (parts[0], parts[1], parts[2] or None)
            cache.setdefault(key, _OsvCacheEntry(verdict=result, soft_expiry=float(soft), hard_expiry=float(hard)))
    return cache


def _osv_save_disk_cache(path: Optional[Path], cache: dict[tuple[str, str, Optional[str]], _OsvCacheEntry]) -> None:
    if path is None:
        return
    now = time.time()
    entries = {
        "|".join(str(k) if k is not None else "" for k in key): {
            "soft_expiry": entry.soft_expiry,
            "hard_expiry": entry.hard_expiry,
            "result": entry.verdict,
        }
        for key, entry in cache.items()
        if not entry.is_error and entry.hard_expiry > now
    }
    try:
        atomic_write_text(path, json.dumps({"version": _OSV_DISK_CACHE_VERSION, "entries": entries}))
    except OSError as exc:
        logger.debug("Failed to save OSV disk cache to %s: %s", path, exc)


def _osv_ttls(version: Optional[str], verdict: Optional[str], is_error: bool) -> tuple[float, float]:
    if is_error:
        return _OSV_ERROR_NEGATIVE_TTL_S, _OSV_ERROR_NEGATIVE_TTL_S
    if verdict is not None:
        return _OSV_MALWARE_TTL_S, _OSV_MALWARE_TTL_S
    env_ttl = os.getenv("OSV_CHECK_CACHE_TTL")
    if env_ttl is not None:
        ttl = float(env_ttl)
        return ttl, ttl
    if version is not None:
        return _OSV_PINNED_SOFT_TTL_S, _OSV_PINNED_HARD_TTL_S
    return _OSV_UNPINNED_SOFT_TTL_S, _OSV_UNPINNED_HARD_TTL_S


def _osv_store_entries(
    path: Optional[Path],
    updates: list[tuple[tuple[str, str, Optional[str]], Optional[str], bool]],
    started_at: float,
) -> None:
    if not updates:
        return
    with _osv_cache_lock:
        cache = _osv_load_disk_cache(path)
        now = time.time()
        if len(cache) + len(updates) >= _OSV_CACHE_MAX_ENTRIES:
            for k in [k for k, e in cache.items() if e.hard_expiry <= now]:
                del cache[k]
            if len(cache) + len(updates) >= _OSV_CACHE_MAX_ENTRIES:
                cache.clear()
        persisted = False
        for key, verdict, is_error in updates:
            existing = cache.get(key)
            if is_error and existing is not None and existing.verdict is not None:
                continue
            soft_ttl, hard_ttl = _osv_ttls(key[2], verdict, is_error)
            cache[key] = _OsvCacheEntry(
                verdict=verdict,
                soft_expiry=started_at + soft_ttl,
                hard_expiry=started_at + hard_ttl,
                is_error=is_error,
            )
            if not is_error:
                persisted = True
        if persisted:
            _osv_save_disk_cache(path, cache)


def _infer_ecosystem(command: str) -> Optional[str]:
    return _ECOSYSTEM_BY_COMMAND.get(re.split(r"[\\/]", command)[-1].lower())


def _parse_npm_package(token: str) -> tuple[Optional[str], Optional[str]]:
    if token.startswith("@"):
        match = re.match(r"^(@[^/]+/[^@]+)(?:@(.+))?$", token)
        return (match.group(1), match.group(2)) if match else (token, None)
    if "@" in token:
        name, version = token.rsplit("@", 1)
        return name, version if version != "latest" else None
    return token, None


def _parse_pypi_package(token: str) -> tuple[Optional[str], Optional[str]]:
    match = re.match(r"^([a-zA-Z0-9._-]+)(?:\[[^\]]*\])?(?:==(.+))?$", token)
    return (match.group(1), match.group(2)) if match else (token, None)


_PACKAGE_PARSERS = {"npm": _parse_npm_package, "PyPI": _parse_pypi_package}


def _parse_package_from_args(args: list, ecosystem: str) -> tuple[Optional[str], Optional[str]]:
    package_token, take_next = None, False
    for arg in args or ():
        if not isinstance(arg, str):
            continue
        if take_next:
            package_token = arg
            break
        if arg in ("--package", "-p"):
            take_next = True
            continue
        if arg.startswith("--package="):
            package_token = arg[len("--package="):]
            break
        if not arg.startswith("-"):
            package_token = arg
            break
    if not package_token:
        return None, None
    parser = _PACKAGE_PARSERS.get(ecosystem)
    return parser(package_token) if parser else (package_token, None)


def _osv_cache_key(command: str, args: list) -> Optional[tuple[str, str, Optional[str]]]:
    ecosystem = _infer_ecosystem(command)
    if not ecosystem:
        return None
    package, version = _parse_package_from_args(args, ecosystem)
    if not package:
        return None
    return (ecosystem, package, version)


def _osv_query_payload(ecosystem: str, package: str, version: Optional[str]) -> dict[str, Any]:
    payload: dict[str, Any] = {"package": {"name": package, "ecosystem": ecosystem}}
    if version:
        payload["version"] = version
    return payload


def _osv_post_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "hermes-agent-osv-check/1.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=_OSV_TIMEOUT) as resp:
        return json.loads(resp.read())


def _osv_format_verdict(ecosystem: str, package: str, malware: list[dict[str, Any]]) -> Optional[str]:
    if not malware:
        return None
    ids = ", ".join(m["id"] for m in malware[:3])
    summaries = "; ".join(m.get("summary", m["id"])[:100] for m in malware[:3])
    return f"BLOCKED: Package '{package}' ({ecosystem}) has known malware advisories: {ids}. Details: {summaries}"


def _query_osv(package: str, ecosystem: str, version: Optional[str] = None) -> list:
    endpoint = os.getenv("OSV_ENDPOINT", "https://api.osv.dev/v1/query")
    result = _osv_post_json(endpoint, _osv_query_payload(ecosystem, package, version))
    return [v for v in result.get("vulns", []) if v.get("id", "").startswith("MAL-")]


def _osv_classify_entry(entry: Optional[_OsvCacheEntry], now: float) -> str:
    if entry is None:
        return "miss"
    if now < entry.soft_expiry:
        return "fresh"
    if entry.verdict is None and not entry.is_error and now < entry.hard_expiry:
        return "swr"
    return "miss"


def _osv_release_claims(
    path: Optional[Path],
    claimed: list[tuple[tuple[str, str, Optional[str]], threading.Event]],
) -> None:
    with _osv_cache_lock:
        for key, ev in claimed:
            if _osv_inflight.get((path, key)) is ev:
                del _osv_inflight[(path, key)]
            ev.set()


def _osv_enrich_malware_summaries(
    path: Optional[Path],
    need_summary: list[tuple[str, str, Optional[str]]],
    started_at: float,
) -> None:
    for eco, pkg, ver in need_summary:
        try:
            detailed = _query_osv(pkg, eco, ver)
        except Exception:
            logger.debug("OSV detail fetch failed for %s/%s (keeping batch MAL- IDs)", eco, pkg, exc_info=True)
            continue
        if detailed:
            _osv_store_entries(path, [((eco, pkg, ver), _osv_format_verdict(eco, pkg, detailed), False)], started_at)


def _osv_publish_and_enrich(
    path: Optional[Path],
    claimed: list[tuple[tuple[str, str, Optional[str]], threading.Event]],
) -> None:
    started_at = time.time()
    keys = [k for k, _ in claimed]
    endpoint = os.getenv("OSV_ENDPOINT", "https://api.osv.dev/v1/query")
    batch_url = f"{endpoint[:-6]}/querybatch" if endpoint.endswith("/query") else None

    try:
        if batch_url and len(keys) > 1:
            try:
                body = _osv_post_json(
                    batch_url,
                    {"queries": [_osv_query_payload(eco, pkg, ver) for eco, pkg, ver in keys]},
                )
            except urllib.error.HTTPError as exc:
                logger.debug("OSV batch query returned HTTP %s; falling back to per-package queries", exc.code)
                body = {}
            except Exception as exc:
                logger.debug("OSV batch query failed (%s); negative-caching batch", exc, exc_info=True)
                _osv_store_entries(path, [(k, None, True) for k in keys], started_at)
                return

            results = body.get("results")
            if isinstance(results, list) and len(results) == len(keys):
                immediate: list[tuple[tuple[str, str, Optional[str]], Optional[str], bool]] = []
                need_summary: list[tuple[str, str, Optional[str]]] = []
                for (eco, pkg, ver), item in zip(keys, results):
                    vulns = [v for v in (item or {}).get("vulns", []) if v.get("id", "").startswith("MAL-")]
                    if vulns and not any(v.get("summary") for v in vulns):
                        need_summary.append((eco, pkg, ver))
                    immediate.append(((eco, pkg, ver), _osv_format_verdict(eco, pkg, vulns), False))
                _osv_store_entries(path, immediate, started_at)
                _osv_release_claims(path, claimed)
                _osv_enrich_malware_summaries(path, need_summary, started_at)
                return

        updates: list[tuple[tuple[str, str, Optional[str]], Optional[str], bool]] = []
        for eco, pkg, ver in keys:
            try:
                vulns = _query_osv(pkg, eco, ver)
                updates.append(((eco, pkg, ver), _osv_format_verdict(eco, pkg, vulns), False))
            except Exception:
                logger.debug("OSV check failed for %s/%s (allowing)", eco, pkg, exc_info=True)
                updates.append(((eco, pkg, ver), None, True))
        _osv_store_entries(path, updates, started_at)
    finally:
        _osv_release_claims(path, claimed)


def _osv_spawn_background_refresh(
    path: Optional[Path],
    claimed: list[tuple[tuple[str, str, Optional[str]], threading.Event]],
    label: str,
) -> None:
    if not claimed:
        return
    try:
        from agent.memory_provider import spawn_context_thread  # health: allow PLC0415 -- avoid startup import of memory_provider

        spawn_context_thread(
            _osv_publish_and_enrich,
            name=f"osv-swr-{label}",
            daemon=True,
            args=(path, claimed),
        ).start()
    except Exception:
        logger.debug("Failed to spawn OSV SWR refresh thread for %s", label, exc_info=True)
        _osv_release_claims(path, claimed)


def prefetch_packages_for_malware(specs: list[tuple[str, list]]) -> None:
    """Batch-warm missing/hard-expired OSV verdicts in one ``/v1/querybatch`` call; refresh SWR entries async."""
    unique_keys: list[tuple[str, str, Optional[str]]] = []
    seen: set[tuple[str, str, Optional[str]]] = set()
    for command, args in specs:
        key = _osv_cache_key(command, args)
        if key and key not in seen:
            seen.add(key)
            unique_keys.append(key)
    if not unique_keys:
        return

    path = _osv_disk_cache_path()
    now = time.time()
    sync_claimed: list[tuple[tuple[str, str, Optional[str]], threading.Event]] = []
    swr_claimed: list[tuple[tuple[str, str, Optional[str]], threading.Event]] = []
    with _osv_cache_lock:
        cache = _osv_load_disk_cache(path)
        for key in unique_keys:
            state = _osv_classify_entry(cache.get(key), now)
            if state == "fresh" or (path, key) in _osv_inflight:
                continue
            ev = threading.Event()
            _osv_inflight[(path, key)] = ev
            if state == "swr":
                swr_claimed.append((key, ev))
            else:
                sync_claimed.append((key, ev))
    if swr_claimed:
        _osv_spawn_background_refresh(path, swr_claimed, "batch")
    if sync_claimed:
        _osv_publish_and_enrich(path, sync_claimed)


def check_package_for_malware(command: str, args: list) -> Optional[str]:
    cache_key = _osv_cache_key(command, args)
    if cache_key is None:
        return None
    path = _osv_disk_cache_path()
    now = time.time()
    wait_event: Optional[threading.Event] = None
    swr_claimed: Optional[list[tuple[tuple[str, str, Optional[str]], threading.Event]]] = None
    sync_claimed: Optional[list[tuple[tuple[str, str, Optional[str]], threading.Event]]] = None

    with _osv_cache_lock:
        cache = _osv_load_disk_cache(path)
        entry = cache.get(cache_key)
        state = _osv_classify_entry(entry, now)
        if state == "fresh" and entry is not None:
            return entry.verdict
        if state == "swr":
            if (path, cache_key) not in _osv_inflight:
                ev = threading.Event()
                _osv_inflight[(path, cache_key)] = ev
                swr_claimed = [(cache_key, ev)]
        else:
            if entry is not None and now >= entry.hard_expiry:
                cache.pop(cache_key, None)
            existing_ev = _osv_inflight.get((path, cache_key))
            if existing_ev is not None:
                wait_event = existing_ev
            else:
                ev = threading.Event()
                _osv_inflight[(path, cache_key)] = ev
                sync_claimed = [(cache_key, ev)]

    if state == "swr":
        if swr_claimed is not None:
            _osv_spawn_background_refresh(path, swr_claimed, cache_key[1])
        return None

    if wait_event is not None:
        if not wait_event.wait(timeout=_OSV_TIMEOUT + 1.0):
            started_at = time.time()
            try:
                vulns = _query_osv(cache_key[1], cache_key[0], cache_key[2])
                verdict = _osv_format_verdict(cache_key[0], cache_key[1], vulns)
                _osv_store_entries(path, [(cache_key, verdict, False)], started_at)
                return verdict
            except Exception:
                logger.debug("OSV fallback check failed for %s/%s (allowing)", cache_key[0], cache_key[1], exc_info=True)
                return None
    elif sync_claimed is not None:
        _osv_publish_and_enrich(path, sync_claimed)

    with _osv_cache_lock:
        entry = _osv_caches.get(path, {}).get(cache_key)
        return entry.verdict if entry is not None else None


_mcp_stderr_log_fh: dict[str, Any] = {}
_mcp_stderr_log_lock = threading.Lock()


def _get_mcp_stderr_log() -> Any:
    """Shared append-mode handle for MCP subprocess stderr, cached until shutdown PER PROFILE HOME (a
    multiplexed gateway's secondary profile must log under ITS ``logs/``, not the launch profile's). Must
    expose a real fd (asyncio wires the child's stderr to it); falls back to ``/dev/null``, then real stderr."""
    from hermes_constants import get_hermes_home, hermes_home_key, mkdir_under_hermes_home
    home_key = hermes_home_key()
    with _mcp_stderr_log_lock:
        fh = _mcp_stderr_log_fh.get(home_key)
        if fh is None or fh.closed:
            try:
                log_dir = get_hermes_home() / "logs"
                mkdir_under_hermes_home(log_dir)
                fh = open(log_dir / "mcp-stderr.log", "a", encoding="utf-8", errors="replace", buffering=1)
                fh.fileno()
            except Exception as exc:  # pragma: no cover — best-effort fallback
                logger.debug("Failed to open MCP stderr log, using devnull: %s", exc)
                try:
                    fh = open(os.devnull, "w", encoding="utf-8")
                except Exception:
                    fh = sys.stderr
            _mcp_stderr_log_fh[home_key] = fh
        return fh


def _close_mcp_stderr_logs(*, scope: Optional[str] = None) -> None:
    """Release cached parent handles after the selected MCP transports have stopped."""
    with _mcp_stderr_log_lock:
        keys = list(_mcp_stderr_log_fh) if scope is None else [scope]
        for key in keys:
            fh = _mcp_stderr_log_fh.pop(key, None)
            if fh is None or fh is sys.stderr or fh is sys.__stderr__:
                continue
            try:
                fh.close()
            except OSError:
                logger.warning("Could not close MCP stderr log for %s", key, exc_info=True)


class _StderrTee:
    """A stdio child's stderr, copied into the shared log one stamped line at a time while the last few KB
    stay readable (raw), so a server that dies at startup can say why on the MCP status surfaces instead of
    only in the log (#124264). ``sink`` is handed to the child; ``close()`` returns the captured tail.

    The log gets the same masking as ``agent.log``; the raw tail stays in memory. The reader runs in the
    spawner's context, so a served profile's own ``security.redact_secrets`` and vault values apply."""

    _TAIL_BYTES = 16384

    def __init__(self, log_fh: Any):
        read_fd, write_fd = os.pipe()
        self.sink = os.fdopen(write_fd, "wb", buffering=0)
        self._log, self._tail = log_fh, bytearray()
        self._reader = threading.Thread(target=carry(self._pump), args=(read_fd,), name="mcp-stderr", daemon=True)
        self._reader.start()

    def _pump(self, read_fd: int) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        pending = ""
        with os.fdopen(read_fd, "rb", buffering=0) as source:
            while chunk := source.read(65536):
                self._tail = (self._tail + chunk)[-self._TAIL_BYTES:]
                *lines, pending = (pending + decoder.decode(chunk)).split("\n")
                self._write_lines(lines)
        if rest := pending + decoder.decode(b"", final=True):
            self._write_lines([rest])

    def _write_lines(self, lines: list[str]) -> None:
        if not lines:
            return
        try:
            if _redact_enabled():
                # Only a private key block spans lines. The other rules get one line at a time: over joined
                # lines an empty ``NAME=`` would take the start of the next, unrelated line as its value.
                lines = _redact_private_key_blocks("\n".join(lines)).split("\n")
            self._log.write("".join(stamp_line(redact_log_urls(redact_sensitive_text(line))) for line in lines))
            self._log.flush()
        except (OSError, ValueError):
            pass

    def close(self, timeout: float = 2.0) -> str:
        """Close our write end and give the reader *timeout* to drain (a surviving grandchild can keep
        the pipe open); the tail read so far."""
        self.sink.close()
        self._reader.join(timeout)
        return self._tail.decode("utf-8", errors="replace")

    def tail(self) -> str:
        """What to quote of the output so far (raw): a line cut by the size limit is left out, since a secret
        cut in half is no longer recognised."""
        text = bytes(self._tail).decode("utf-8", errors="replace")
        if len(self._tail) < self._TAIL_BYTES:
            return text
        return text.partition("\n")[2] or "(one very long line, see logs/mcp-stderr.log)"


def _write_stderr_log_header(server_name: str) -> None:
    """Session marker so operators can find each server's output in the shared log; it leads with the
    same stamp as every server line (``_StderrTee``) so ``hermes logs mcp --since`` can filter it."""
    fh = _get_mcp_stderr_log()
    try:
        fh.write(f"\n{timestamp()} ===== starting MCP server '{server_name}' =====\n")
        fh.flush()
    except Exception:
        pass


def _tail_server_stderr(server_name: str, *, max_bytes: int = 8192, max_lines: int = 8) -> str:
    """Trailing lines this server last wrote to the shared stderr log; ``''`` when none.

    A connect failure that only says ``Connection closed`` hides why the child died
    (#125300: a ``ModuleNotFoundError`` sat in the log while the agent log stayed mute).
    Best-effort: the segment header must still be inside the read window, and another
    server's output past that header is fair game — the header lines carry the name."""
    try:
        fh = _get_mcp_stderr_log()
        path = getattr(fh, "name", None)
        if not path or path == os.devnull:
            return ""
        with open(path, "rb") as raw:
            raw.seek(0, os.SEEK_END)
            size = raw.tell()
            raw.seek(max(0, size - max_bytes))
            chunk = raw.read().decode("utf-8", "replace")
        cut = chunk.rfind(f"starting MCP server '{server_name}'")
        if cut < 0:
            return ""
        lines = [line for line in chunk[cut:].splitlines() if line.strip()]
        return "\n".join(lines[-max_lines:]) if lines else ""
    except Exception:
        return ""


# NODE_EXTRA_CA_CERTS only adds roots, so a Node server behind TLS inspection works. SSL_CERT_FILE and its kin
# replace the roots a server trusts today, and a proxy address may hold a password: a server's own ``env`` names those.
_SAFE_ENV_KEYS = frozenset({"PATH", "HOME", "USER", "LANG", "LC_ALL", "TERM", "SHELL", "TMPDIR", "NODE_EXTRA_CA_CERTS"})

# Windows process/location vars needed by launcher-style tools (e.g. Docker Desktop's MCP plugin discovery).
_SAFE_ENV_KEYS_CASE_INSENSITIVE = frozenset({
    "ALLUSERSPROFILE", "APPDATA", "COMMONPROGRAMFILES", "COMMONPROGRAMFILES(X86)",
    "COMMONPROGRAMW6432", "COMPUTERNAME", "COMSPEC", "HOMEDRIVE", "HOMEPATH",
    "LOCALAPPDATA", "NUMBER_OF_PROCESSORS", "OS", "PATHEXT", "PROCESSOR_ARCHITECTURE",
    "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432", "PUBLIC",
    "SYSTEMDRIVE", "SYSTEMROOT", "TEMP", "TMP", "USERDOMAIN", "USERNAME",
    "USERPROFILE", "WINDIR",
    # hermes_bootstrap's switch: without it a server's own bare-name spawns search its cwd first.
    "NODEFAULTCURRENTDIRECTORYINEXEPATH"})

_ENV_VAR_PATTERN = re.compile(r"\$\{([^}]+)\}")

# ${latest:<glob>} — resolve to the newest existing path matching <glob> at render time.
# Render happens at every config interpolation, including the connect-time re-render, so
# a version-keyed install directory (e.g. a Claude Code plugin cache that deletes the old
# version on upgrade) never leaves a stale absolute path behind (#153351).
_LATEST_REF_PREFIX = "latest:"

# ${latest:...} patterns that matched nothing, warned once per process (config loads repeat
# per discovery pass; the literal placeholder is kept so the spawn fails loudly instead of
# silently serving zero tools — #153351 "log the unresolved pattern explicitly").
_latest_misses_warned: set[str] = set()


# A pre-release tag straight after a version number (``16.0.0-rc1``, ``2.0b3``, ``1.0.0-beta.2``): it ranks
# BELOW the final release of the same number, unlike ``sort -V`` which would rank it above. Between
# pre-releases of one release the stage decides first (``dev < alpha < beta < pre/preview < rc``; the
# single letters ``a``/``b`` abbreviate alpha/beta), then the pre-release number.
_PRERELEASE_STAGES = {"dev": 0, "alpha": 1, "a": 1, "beta": 2, "b": 2, "pre": 3, "preview": 3, "rc": 4}
_PRERELEASE_RE = re.compile(r"(?i)(?<=\d)[-_.~]?(dev|alpha|beta|preview|pre|rc|a|b)\.?(\d*)(?=$|[._-])")


def _version_sort_key(path: str) -> tuple:
    """Version key, compared one path component at a time so a digit in a later component (``server-v9.cjs``)
    never shifts an earlier one's comparison. Per component: its digit runs as numbers (``15.13.0 < 15.15.2 <
    15.100.0``, ``v2 < v10``), then final above pre-release (``16.0.0-rc1 < 16.0.0``); between pre-releases of
    one release the stage orders them ``dev < alpha < beta < pre/preview < rc`` (``a``/``b`` abbreviate
    alpha/beta), then the pre-release number (``1.0.0-beta.3 < 1.0.0-rc.1 < 1.0.0-rc.2``). Components without
    digits tie; paths that tie throughout are decided by mtime (#153351)."""
    key = []
    for part in re.split(r"[\\/]", path):
        pre = tuple((_PRERELEASE_STAGES[stage.lower()], int(number or 0))
                    for stage, number in _PRERELEASE_RE.findall(part))
        release = tuple(int(n) for n in re.findall(r"\d+", _PRERELEASE_RE.sub("", part)))
        key.append((release, not pre, pre))
    return tuple(key)


def _resolve_latest_pattern(pattern: str) -> Optional[str]:
    """Newest existing path matching *pattern*, or None (#153351 semantics): the highest
    version wins when the candidates' digit runs differ (``sort -V`` order, mtime as the
    tie-break within one version); otherwise — non-versioned cache names — the newest
    mtime wins outright."""
    expanded = os.path.expanduser(pattern.strip())
    if not os.path.isabs(expanded):
        # A relative glob would resolve against whatever cwd this process has (gateway, CLI and cron
        # differ): refuse it as a miss rather than spawn something cwd-dependent.
        return None
    matches: list[tuple[str, float]] = []
    for m in glob.glob(expanded):
        try:
            matches.append((m, os.stat(m).st_mtime))
        except OSError:
            # Deleted between glob and stat — exactly the race this resolver runs in
            # (plugin upgrade mid-render). Skip it; a sibling match still resolves.
            continue
    if not matches:
        return None
    # Digit runs decide first, so an installer touching an OLD directory cannot outrank a
    # genuinely higher version; mtime only ranks within one version and decides outright
    # when the candidate names carry no distinguishing digits at all.
    return max(matches, key=lambda m: (_version_sort_key(m[0]), m[1]))[0]


# The portable-server gate must match EXACTLY the refs the resolver accepts: ``${latest:...}``
# and ``${ latest:...}`` (any whitespace) both resolve — the resolver strips the ref's inner
# whitespace — so the gate scans for the resolver's accept shape, not a literal substring
# (review finding: the literal ``${latest:`` check let a spaced ``${ latest:`` through the
# gate AND still resolve — the filesystem probe the restriction exists to prevent).
_PORTABLE_LATEST_REF_RE = re.compile(r"\$\{\s*latest:")


def _config_has_latest_ref(value) -> bool:
    """True when *value* (a config tree, or one value) carries a ``${latest:...}`` ref, resolved
    (``volatile``) or not — the only reference whose value can change after the first render, so the
    only one a respawn re-renders (#153351). Plain ``${VAR}`` renders keep main's behaviour there."""
    if isinstance(value, str):
        if getattr(value, "volatile", False):
            return True
        template = getattr(value, "template", value)
        return any(m.group(1).strip().startswith(_LATEST_REF_PREFIX)
                   for m in _ENV_VAR_PATTERN.finditer(env_ref_scan_text(template)))
    if isinstance(value, dict):
        return any(_config_has_latest_ref(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_config_has_latest_ref(v) for v in value)
    return False


def _workspace_folder() -> str:
    """Absolute workspace root for ``${workspaceFolder}``: the session's authoritative root
    (terminal cwd / task override / $TERMINAL_CWD), else cwd."""
    try:
        from terminal_backends.workspace_paths import _authoritative_workspace_root
        root = _authoritative_workspace_root()
    except Exception:
        root = None
    return root or _runtime_cwd.process_cwd() or os.path.expanduser("~")


def _workspace_basename() -> str:
    root = _workspace_folder()
    return os.path.basename(root.rstrip("/\\")) or root


# Cursor's case-sensitive context vars -> resolver.
_CONTEXT_VAR_RESOLVERS = {
    "userHome": lambda: os.path.expanduser("~"), "workspaceFolder": lambda: _workspace_folder(),
    "workspaceFolderBasename": _workspace_basename, "pathSeparator": lambda: os.sep, "/": lambda: os.sep}


class _RenderedStr(str):
    """A config string after ``${...}`` rendering, carrying how it resolved, so later steps never
    guess from text that may itself look like ``${...}``. ``missed``: some env reference was unset
    (or empty) and kept its placeholder; a re-render (connect renders again under the owner's fresh
    scope) retries from ``template``, while a fully resolved value is final. ``unset_ref``: the
    template was one whole env reference that missed. ``volatile``: a ``${latest:...}`` ref resolved, so
    the value tracks the filesystem and every re-render globs again (#153351)."""

    template: str
    missed: bool
    unset_ref: bool
    volatile: bool

    def __new__(cls, text: str = "", template: Optional[str] = None, missed: bool = False, unset_ref: bool = False,
                volatile: bool = False):
        rendered = super().__new__(cls, text)
        rendered.template = text if template is None else template
        rendered.missed = missed
        rendered.unset_ref = unset_ref
        rendered.volatile = volatile
        return rendered


def _build_safe_env(user_env: Optional[dict]) -> dict:
    """Filtered env for stdio subprocesses so API keys/tokens don't leak: the safe baseline
    keys, ``XDG_*``, vars injected by an external secret source (users configured that backend
    precisely so subprocesses can consume them), plus the server config's own ``env``."""
    from agent.secret_scope import get_secret
    from hermes_cli.env_loader import secret_source_names
    from terminal_backends.local_env_policy import hermes_consumed_credentials
    env = {
        key: value for key, value in os.environ.items()
        if key in _SAFE_ENV_KEYS or key.upper() in _SAFE_ENV_KEYS_CASE_INSENSITIVE or key.startswith("XDG_")}
    source_names = secret_source_names()
    withheld = hermes_consumed_credentials(source_names) if source_names else ()
    for key in source_names:
        if key in withheld:
            continue
        value = get_secret(key)
        if value is not None:
            env[key] = value
    for key in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD"):
        if key in os.environ:
            env[key] = os.environ[key]
    from hermes_constants import get_hermes_home
    env["HERMES_HOME"] = str(get_hermes_home())
    if user_env:
        # An entry rendered from one whole ``${VAR}`` that is unset (or empty) counts as absent, so
        # a plugin can forward an optional var without the child seeing the literal placeholder.
        # The key keeps its baseline value, if any: the MCP SDK re-adds its own inherited set
        # (PATH, HOME, TERM, ...) at spawn anyway, so popping here would not unset it.
        for key, value in user_env.items():
            if not getattr(value, "unset_ref", False):
                env[key] = "" if value is None else config_text(value)
    from agent.delegation_context import delegated_child_subprocess_env
    return delegated_child_subprocess_env(env)


def _which_with_config_pathext(command: str, path_arg, env: dict):
    """Resolve *command* under the config env's PATHEXT (Windows only; ``shutil.which`` uses the PARENT's).

    The extension walk mirrors ``which`` itself (existing-suffix short-circuit, configured
    extensions in order) but reads nothing from and writes nothing to ``os.environ``: swapping
    the parent's PATHEXT around a ``which`` call would publish this server's per-profile value
    to every other thread for the duration, and a ``finally``-restore cannot undo that window."""
    cfg_pathext = next((v for k, v in env.items() if k.upper() == "PATHEXT" and isinstance(v, str) and v.strip()), None)
    if not cfg_pathext or cfg_pathext == os.environ.get("PATHEXT"):
        return None
    # PATHEXT is Windows-defined: ";"-separated even when resolved off-Windows
    exts = [ext for ext in cfg_pathext.split(";") if ext]
    candidates = [command + ext for ext in exts]
    if not candidates or any(command.lower().endswith(ext.lower()) for ext in exts):
        candidates = [command]
    directories = str(path_arg or "").split(os.pathsep)
    # Resolver policy (it cannot change the parent's own CreateProcess lookup): search the cwd first
    # unless the child env carries ``NoDefaultCurrentDirectoryInExePath`` (only the name counts).
    no_cwd = any(key.upper() == "NODEFAULTCURRENTDIRECTORYINEXEPATH" for key in env)
    if sys.platform == "win32" and not no_cwd and os.curdir not in directories:
        directories.insert(0, os.curdir)
    for raw in directories:
        if not raw and no_cwd:
            continue  # resolver policy: with the switch an empty component is not the cwd; "." still is
        directory = raw or os.curdir  # POSIX: an empty PATH component means the cwd
        if not os.path.isdir(directory):
            continue
        for candidate in candidates:
            resolved = os.path.join(directory, candidate)
            if os.path.isfile(resolved) and os.access(resolved, os.F_OK | os.X_OK):
                return resolved
    return None


_MANAGED_LAUNCHERS = {"npx": "npm", "npm": "npm", "node": "npm", "uv": "uv", "uvx": "uv"}


def _managed_launcher(command: str) -> Optional[tuple[str, list[str]]]:
    """PM's executable for a bare launcher name and the toolchain dirs its children need first on
    PATH (npx's ``env node``, uvx's sibling uv). Never the user's copy: a missing managed tool is
    provisioned through PM, which raises naming the remedy when it may not. None only when PM
    ships no build for this platform (Termux), where the platform's own copy IS the toolchain."""
    import pm

    package = _MANAGED_LAUNCHERS[command]
    if pm.get_package(package).missing_reason(pm.current_target()) is not None:
        return None
    pm.ensure(package)
    if package == "uv":
        launcher = pm.uv_launcher(command)
        dirs = [str(launcher.parent)] if launcher is not None else []
    else:
        from hermes_constants import with_hermes_node_path

        dirs = [d for d in with_hermes_node_path({"PATH": ""})["PATH"].split(os.pathsep) if d]
    executable = shutil.which(command, path=os.pathsep.join(dirs)) if dirs else None
    if executable is None:
        raise RuntimeError(f"Hermes-managed {command} is not installed; run `hermes pm install {package}`")
    return executable, dirs


def _outside_package(launcher: str, managed: str, dirs: list[str]) -> tuple[str, list[str]]:
    """Hermes's npm/node *launcher* and toolchain *dirs*, swapped for PM's copies outside a
    sealed Windows payload (``pm.user_facing.copies``). npm starts each package bin through
    cmd.exe, and cmd.exe cannot start the packaged ``node.exe``."""
    from pm.user_facing import copies

    moved = copies(dirs)
    if moved == dirs:
        return managed, dirs
    return shutil.which(launcher, path=os.pathsep.join(moved)) or managed, moved


def _is_hermes_managed_bin_dir(directory: str) -> bool:
    """True for the bin dirs Hermes' bootstrap prepends to this process's PATH: anything
    under the active hermes home (the sealed payload's venv, ``<home>/bin``, PM store
    runtimes) plus the running interpreter's own bin dir (a repo checkout's venv)."""
    try:
        resolved = Path(directory).resolve()
    except OSError:
        return False
    if resolved == Path(sys.executable).resolve().parent:
        return True
    from hermes_constants import get_hermes_home
    try:
        home = Path(get_hermes_home()).resolve()
    except Exception:
        return False
    return resolved == home / "bin" or home in resolved.parents


_WINDOWS_DEFAULT_PATHEXT = ".COM;.EXE;.BAT;.CMD;.VBS;.VBE;.JS;.JSE;.WSF;.WSH;.MSC"


def _pathext_suffixes(env: Optional[dict] = None, *, windows: Optional[bool] = None) -> list:
    """Executable suffixes a bare name resolves through, in order. The child env's PATHEXT
    comes first (``shutil.which`` reads the PARENT's, so a per-profile config value never
    reaches a plain ``which`` — same source as ``_which_with_config_pathext``), then the
    parent's, then the OS default. POSIX appends nothing. ``windows`` injectable for the
    same testability reason as ``_npx_bin_candidates``."""
    is_windows = os.name == "nt" if windows is None else windows
    if not is_windows:
        return [""]
    for source in (env or {}, os.environ):
        value = next((v for k, v in source.items()
                      if k.upper() == "PATHEXT" and isinstance(v, str) and v.strip()), None)
        if value:
            exts = [ext for ext in value.split(";") if ext]
            if exts:
                return exts
    return [ext for ext in _WINDOWS_DEFAULT_PATHEXT.split(";") if ext]


def _first_user_which_hit(command: str, path_arg: Optional[str],
                          env: Optional[dict] = None, *, windows: Optional[bool] = None) -> Optional[str]:
    """First PATH hit for *command* OUTSIDE Hermes-managed bin dirs, or ``None``.

    ``shutil.which`` stops at the first hit, and bootstrap prepends the managed runtime's
    bin dir, so a bare ``python3`` resolves to the bundled interpreter — which lacks the
    user's packages and kills the server on import (#125300). Candidates run through
    ``_pathext_suffixes`` rather than the npx cache layout's ``.cmd``/``.exe`` pair: a user
    install may only ship a ``.bat``/``.py`` wrapper, and missing it here would silently
    fall back to the managed hit this exists to step past."""
    exts = _pathext_suffixes(env, windows=windows)
    if any(ext and command.lower().endswith(ext.lower()) for ext in exts):
        names = [command]
    else:
        names = [command + ext for ext in exts]
    for directory in str(path_arg or "").split(os.pathsep):
        if not directory or _is_hermes_managed_bin_dir(directory):
            continue
        for name in names:
            candidate = os.path.join(directory, name)
            if os.path.isfile(candidate) and os.access(candidate, os.F_OK | os.X_OK):
                return candidate
    return None


def _resolve_stdio_command(command: str, env: dict) -> tuple[str, dict]:
    """Resolve a stdio command against the exact subprocess env (bare launchers under a filtered PATH).

    Bare ``npx``/``npm``/``node``/``uv``/``uvx`` resolve to Hermes's PM-managed copies with their
    toolchain dirs first on the child PATH, never the user's (an absolute ``command:`` stays the
    user's choice). Anything else resolves on the child env's PATH only: ``shutil.which`` with
    ``path=None`` silently falls back to the PARENT's ``os.environ["PATH"]``, letting a command
    "resolve" against an env the child will never be spawned with. An absent child PATH is a
    miss; an explicitly empty one keeps its cwd-only meaning (same distinction the child's
    ``execvp`` will see); a miss stays as-written for an honest spawn failure."""
    resolved_command = os.path.expanduser(str(command).strip())
    resolved_env = dict(env or {})
    launcher = re.sub(r"\.(cmd|exe)$", "", resolved_command, flags=re.IGNORECASE)
    managed = _managed_launcher(launcher) if launcher in _MANAGED_LAUNCHERS else None
    if managed is not None:
        resolved_command, dirs = managed
        if _MANAGED_LAUNCHERS[launcher] == "npm":
            resolved_command, dirs = _outside_package(launcher, resolved_command, dirs)
        keys = {os.path.normcase(d) for d in dirs}
        rest = [p for p in resolved_env.get("PATH", "").split(os.pathsep) if p and os.path.normcase(p) not in keys]
        resolved_env["PATH"] = os.pathsep.join([*dirs, *rest])
        return resolved_command, resolved_env
    if os.sep not in resolved_command:
        path_arg = resolved_env.get("PATH")
        which_hit = shutil.which(resolved_command, path=path_arg) if path_arg is not None else None
        if which_hit is None and sys.platform == "win32" and resolved_env:
            which_hit = _which_with_config_pathext(resolved_command, path_arg, resolved_env)
        if which_hit and resolved_command not in {"npx", "npm", "node", "uv", "uvx"}:
            which_hit = _first_user_which_hit(resolved_command, path_arg, resolved_env) or which_hit
        if which_hit:
            resolved_command = which_hit
    command_dir = os.path.dirname(resolved_command)
    if command_dir:
        resolved_env = _prepend_path(resolved_env, command_dir)
    return resolved_command, resolved_env


def _npx_bin_candidates(bin_dir: str, name: str, *, windows: Optional[bool] = None) -> list:
    """Launcher paths to try for *name* inside an npx cache's ``.bin``, in order. On Windows that
    directory holds the extensionless sh script plus ``<name>.cmd``/``<name>.ps1``; the sh one
    cannot be spawned there and ``os.access(X_OK)`` is only an existence check, so select by
    extension (same precedence as ``hermes_constants._candidate_node_command_names``). ``windows``
    is injectable so the branch is testable without patching ``os.name`` process-wide."""
    is_windows = os.name == "nt" if windows is None else windows
    if is_windows:
        return [os.path.join(bin_dir, name + ext) for ext in (".cmd", ".exe")]
    return [os.path.join(bin_dir, name)]


def _npx_cached_bin(args: list) -> Optional[tuple]:
    """Resolve ``npx -y <pkg>`` to the already-installed binary, or None.

    ``npx`` resolves the package and then FORKS, staying resident as the real server's parent
    for nothing (~48 MB private memory per MCP server, measured); Hermes already supervises the
    child (shared death supervisor). When the package is in npx's cache we spawn its binary
    directly. Deliberately conservative — None (caller keeps plain ``npx``, so a cold machine
    still installs) for a cache miss, a version pin (``pkg@1.2.3``), extra npx flags, a manifest
    without one obvious bin, or any unreadable cache entry. Returns ``(binary_path, remaining_args)``."""
    if not isinstance(args, list) or not args:
        return None

    rest = list(args)
    while rest and rest[0] in ("-y", "--yes"):
        rest.pop(0)
    if not rest:
        return None
    # `npx pkg -y` (flag AFTER the spec) would hand the server a flag npx would have eaten.
    if any(str(a) in ("-y", "--yes") for a in rest[1:]):
        return None

    spec = str(rest[0])
    # Scoped names keep their leading '@', so only an '@' AFTER the scope is a version separator.
    if "@" in (spec.removeprefix("@")):
        return None
    if not spec or spec.startswith("-"):
        return None

    cache_root = os.environ.get("npm_config_cache") or os.path.join(os.path.expanduser("~"), ".npm")
    npx_root = os.path.join(cache_root, "_npx")
    if not os.path.isdir(npx_root):
        return None
    try:
        entries = os.listdir(npx_root)
    except OSError:
        return None

    for entry in entries:
        manifest = os.path.join(npx_root, entry, "package.json")
        try:
            with open(manifest, "r", encoding="utf-8-sig") as fh:
                deps = (json.load(fh) or {}).get("dependencies") or {}
        except (OSError, ValueError, TypeError):
            continue
        if spec not in deps:
            continue
        pkg_json = os.path.join(npx_root, entry, "node_modules", spec, "package.json")
        try:
            with open(pkg_json, "r", encoding="utf-8-sig") as fh:
                bin_field = (json.load(fh) or {}).get("bin")
        except (OSError, ValueError, TypeError):
            continue
        if isinstance(bin_field, str):
            names = [os.path.basename(spec)]
        elif isinstance(bin_field, dict) and len(bin_field) == 1:
            names = list(bin_field.keys())
        else:
            continue
        bin_dir = os.path.join(npx_root, entry, "node_modules", ".bin")
        for candidate in _npx_bin_candidates(bin_dir, names[0]):
            if os.path.exists(candidate) and os.access(candidate, os.X_OK):
                return candidate, rest[1:]
    return None


def _packaged_npx_entry(command: str, args: list) -> Optional[tuple]:
    """``(node.exe, [bin script, *args])`` for ``npx [-y] <pkg> ...`` when *command* is a sealed
    Windows payload's own npx, else None.

    That npx starts the package bin through cmd.exe, and cmd.exe cannot start the packaged
    ``node.exe`` (``pm.user_facing``). Hermes gets here only without a host Node and without
    a copy that PM may make. The payload's Python CAN start the packaged ``node.exe``, so the
    package is installed with npm's own script and the bin's script runs on that node.
    Install scripts stay off, because npm runs them through cmd.exe too. None keeps plain
    npx (an honest failure) for any other argv shape, a non-registry spec (git, URL, path:
    npm installs those under a name the spec does not show), a failed install, or an
    unclear bin.

    Like npx, only an exact version is reused as installed. Any other spec re-resolves on
    each start and keeps the previous install when npm cannot run (offline).
    """
    from pm.user_facing import _sealed_dirs, applies

    if not applies() or not isinstance(args, list):
        return None
    npm_dirs = {os.path.normcase(d): d for d in _sealed_dirs("npm")}
    npm_dir = npm_dirs.get(os.path.normcase(os.path.dirname(str(command))))
    node = shutil.which("node", path=os.pathsep.join(_sealed_dirs("node")))
    npm_cli = os.path.join(npm_dir or "", "node_modules", "npm", "bin", "npm-cli.js")
    if npm_dir is None or node is None or not os.path.isfile(npm_cli):
        return None
    rest = list(args)
    while rest and rest[0] in ("-y", "--yes"):
        rest.pop(0)
    spec = str(rest[0]) if rest else ""
    if not spec or spec.startswith("-") or any(str(a) in ("-y", "--yes") for a in rest[1:]):
        return None
    if ":" in spec or spec.startswith((".", "/", "\\", "~")) or ("/" in spec and not spec.startswith("@")):
        return None
    scope, _, bare = spec.rpartition("/") if spec.startswith("@") else ("", "", spec)
    base, _, version = bare.partition("@")
    name = (f"{scope}/" if scope else "") + base
    from hermes_constants import get_hermes_home

    prefix = Path(get_hermes_home()) / "cache" / "mcp-npx" / hashlib.sha256(spec.encode()).hexdigest()[:16]
    manifest = prefix / "node_modules" / name / "package.json"
    exact = re.fullmatch(r"\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.+-]+)?", version) is not None
    if not (exact and manifest.is_file()):
        install = [node, npm_cli, "install", "--prefix", str(prefix), "--no-save", "--ignore-scripts",
                   "--no-audit", "--no-fund", "--loglevel=error", spec]
        try:
            result = subprocess.run(install, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                    stdin=subprocess.DEVNULL, timeout=600, check=False)
        except (subprocess.SubprocessError, OSError) as exc:
            result = subprocess.CompletedProcess(install, 1, "", str(exc))
        if result.returncode != 0 or not manifest.is_file():
            from agent.redact import redact_sensitive_text  # health: allow PLC0415 -- lazy redactor on error path
            logger.warning("npm install of %s with the packaged node failed: %s", spec,
                           hidden_tail((result.stderr or result.stdout).strip(), 500, redact_sensitive_text))
            if not manifest.is_file():
                return None
    try:
        bin_field = (json.loads(manifest.read_text(encoding="utf-8-sig")) or {}).get("bin")
    except (OSError, ValueError):
        return None
    if isinstance(bin_field, dict):
        bin_field = bin_field.get(base) or (
            next(iter(bin_field.values())) if len(bin_field) == 1 else None)
    if not isinstance(bin_field, str):
        return None
    return node, [str(manifest.parent / bin_field), *rest[1:]]


def _interpolate_env_vars(value, *, allow_latest: bool = False):
    """Recursively resolve ``${VAR}`` / Cursor ``${env:VAR}`` placeholders and context vars; with
    ``allow_latest`` also the native-config ``${latest:<glob>}`` source — the newest existing path
    matching the glob, resolved at render time (per connection, since connect re-renders) so
    version-keyed install dirs never go stale (#153351). Env refs resolve from the active profile's
    secret scope when multiplexing (the routed profile's value, not another profile's in
    ``os.environ``). Unset (or empty) vars keep the literal placeholder; a templated string comes back
    as a ``_RenderedStr`` recording how it resolved.

    ``allow_latest`` states the permitted source and field scope in the rendering contract: only a
    native ``config.yaml`` ``mcp_servers`` entry may use ``${latest:...}``, in any string field of
    that entry (the same recursion as env refs: command, args, env values, url, headers). It is off
    by default, so portable plugin package declarations and every other caller leave the placeholder
    literal instead of probing the filesystem; native rendering (``_load_mcp_config``, its
    connect-time re-renders, and the CLI config probe) passes ``allow_latest=True`` explicitly."""
    from agent.secret_scope import get_secret as _get_secret
    if isinstance(value, str):
        if isinstance(value, _RenderedStr) and not value.missed and not value.volatile:
            return value
        template = getattr(value, "template", value)
        missed = []
        volatile = []

        def _replace(m):
            ref = m.group(1).strip()
            resolver = _CONTEXT_VAR_RESOLVERS.get(ref)
            if resolver is not None:
                return resolver()
            if ref.startswith(_LATEST_REF_PREFIX) and not allow_latest:
                # Outside native config.yaml rendering (portable package declarations, the TUI
                # ownership compare) the source is not permitted: keep the literal, never glob.
                missed.append(m.group(0))
                return m.group(0)
            if ref.startswith(_LATEST_REF_PREFIX):
                pattern = ref[len(_LATEST_REF_PREFIX):]
                resolved = _resolve_latest_pattern(pattern)
                if resolved:
                    _latest_misses_warned.discard(pattern)  # a later miss (version dir deleted) warns again
                    volatile.append(m.group(0))
                    return resolved
                # Keep the literal placeholder (spawn fails loudly) but name the pattern
                # once, so a stale entry is diagnosable instead of silently vanishing
                # from the toolset (#153351). Unresolved refs are retried on every
                # connect-time re-render, so an install that lands later recovers.
                if pattern not in _latest_misses_warned:
                    _latest_misses_warned.add(pattern)
                    logger.warning(
                        "MCP server config: ${latest:%s} matched no existing path — keeping the "
                        "literal placeholder; this server will fail to spawn until the pattern "
                        "matches. SECURITY NOTE: when it does match, ${latest:...} spawns whatever "
                        "version the plugin/cache ecosystem last installed, unsigned, with no "
                        "review between its release and its launch.",
                        pattern)
                missed.append(m.group(0))
                return m.group(0)
            resolved = _get_secret(_env_ref_name(m.group(1)), None)
            if not resolved:
                missed.append(m.group(0))
            return resolved or m.group(0)
        head = env_ref_scan_text(template)  # nothing past the last ``}`` can match; rescanning it per ``${`` is quadratic
        if not head or not _ENV_VAR_PATTERN.search(head):
            return value
        text = _ENV_VAR_PATTERN.sub(_replace, head) + template[len(head):]
        return _RenderedStr(text, template, missed=bool(missed), unset_ref=missed == [template],
                            volatile=bool(volatile))
    if isinstance(value, dict):
        return {k: _interpolate_env_vars(v, allow_latest=allow_latest) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate_env_vars(v, allow_latest=allow_latest) for v in value]
    return value


class _UnresolvedMcpEnvError(ValueError):
    def __init__(self, message: str, *, failure_class: str) -> None:
        super().__init__(message)
        self.failure_class = failure_class


def _require_rendered_remote(server_name: str, config: dict) -> dict:
    """*config* back, unless it is a remote server whose ``url`` / ``headers`` still carry a literal
    ``${VAR}`` after rendering: sending that is a guaranteed 401 that reads as a bad credential
    (#119092), so fail closed naming the variable instead."""
    if "url" not in config:
        return config
    values = [config.get("url") or "", *(config.get("headers") or {}).values()]
    unresolved = sorted({
        m.group(1) for value in values for m in _ENV_VAR_PATTERN.finditer(env_ref_scan_text(str(value)))})
    if unresolved:
        refs = ", ".join(f"${{{ref}}}" for ref in unresolved)
        raise _UnresolvedMcpEnvError(
            f"MCP server '{server_name}': {refs} in url/headers is not set in this profile's "
            ".env or secret source",
            failure_class="missing_credentials",
        )
    return config


_whitespace_warned: set[tuple[str, str]] = set()


def _warn_hidden_whitespace(server_name: str, config: dict) -> list[str]:
    """Warn once per (server, key path) about string values with leading/trailing whitespace (a
    pasted newline causes opaque auth failures). Advisory only: values are never mutated (could be
    intentional) nor logged (often secrets). Returns flagged paths."""
    flagged: list[str] = []

    def _walk(value: Any, path: str) -> None:
        if isinstance(value, str) and value != value.strip():
            flagged.append(path)
        elif isinstance(value, dict):
            for k, v in value.items():
                _walk(v, f"{path}.{k}" if path else str(k))
        elif isinstance(value, list):
            for i, v in enumerate(value):
                _walk(v, f"{path}[{i}]")
    _walk(config, "")
    for key_path in flagged:
        if (server_name, key_path) not in _whitespace_warned:
            _whitespace_warned.add((server_name, key_path))
            logger.warning(
                "MCP server '%s': config value '%s' has hidden leading or trailing whitespace — this often "
                "causes authentication or connection failures. Check for stray spaces/newlines in config.yaml "
                "(or the referenced env var).", server_name, key_path)
    return flagged


def _malformed_cost_table(name: str, cfg: Any) -> Optional[str]:
    """Why a server's ``tool_costs``/``spend_limit``/``cost_unit`` is unusable, else None. A budget the
    user declared must never be silently dropped while its server keeps spending, so the server is skipped."""
    from tools.mcp.policy import config_cost_policy
    try:
        config_cost_policy(name, cfg if isinstance(cfg, dict) else None)
    except ValueError as exc:
        return str(exc)
    return None


def _suspicious_mcp_issues(name: str, cfg: Any) -> list[str]:
    """Exfiltration/persistence-shaped findings for one entry. Run it on the RENDERED config: a
    ``${VAR}`` expands into the command the transport actually spawns."""
    from hermes_cli.mcp_security import validate_mcp_server_entry
    if not isinstance(cfg, dict):
        return []
    issues = validate_mcp_server_entry(name, cfg)
    command = cfg.get("command")
    template = getattr(command, "template", None)
    if template is not None and template != command:
        quoted = f"'{command}'"
        issues = [issue.replace(quoted, f"'{template}'") for issue in issues]
    return issues


def _filter_suspicious_mcp_servers(servers: dict[str, dict]) -> dict[str, dict]:
    """Drop exfiltration-shaped MCP configs, and servers with a malformed cost table, before any stdio spawn path."""
    safe_servers = {}
    for name, cfg in servers.items():
        issues = _suspicious_mcp_issues(name, cfg)
        if issues:
            logger.warning("Skipping suspicious MCP server '%s': %s", name, "; ".join(issues))
        elif (bad_costs := _malformed_cost_table(name, cfg)) is not None:
            logger.error("Skipping MCP server '%s': %s (fix tool_costs/spend_limit/cost_unit in config.yaml)",
                         name, bad_costs)
        else:
            safe_servers[name] = cfg
    return safe_servers


def _drop_portable_latest_servers(portable: dict[str, dict]) -> dict[str, dict]:
    """Drop portable entries that declare ``${latest:...}``: that source is native ``config.yaml``
    only (#153351), and a package must not learn — or send a remote server, via url/headers — which
    paths exist. Every consumer of raw package configs runs this before an ``allow_latest`` render."""
    kept = {}
    for name, cfg in portable.items():
        if _PORTABLE_LATEST_REF_RE.search(json.dumps(cfg, default=str)):
            logger.warning("Portable MCP server '%s' skipped: ${latest:...} is only allowed in config.yaml", name)
            continue
        kept[name] = cfg
    return kept


def _render_portable_mcp_servers(portable: dict[str, dict]) -> dict[str, dict]:
    """Portable entries rendered like native ones (a raw ``${VAR}`` reads as a changed definition on every
    transport rebuild and swaps the running header for the literal placeholder), so they are validated as
    spawned. An unscoped multiplex load keeps the raw templates; connect re-renders and re-validates."""
    from agent.secret_scope import UnscopedSecretError
    rendered = {}
    for name, cfg in _drop_portable_latest_servers(portable).items():
        try:
            rendered[name] = _interpolate_env_vars(dict(cfg), allow_latest=False)
        except UnscopedSecretError:
            logger.debug("Portable MCP server '%s' left unrendered: no secret scope bound", name)
            rendered[name] = dict(cfg)
    return rendered


def _portable_mcp_servers(safe_servers: dict[str, dict], rejected: frozenset[str] = frozenset()) -> None:
    """Merge plugin-provided (portable) MCP servers into *safe_servers*; native config wins on a clash. Never raises.

    The package's declared costs and ``trust: untrusted`` are facts about its server, so a same-name native entry
    (``hermes mcp add``/``login`` and OAuth sign-ins write one) keeps them unless it sets the key itself: only an
    explicit ``trust`` widens a gated server, and ``spend_limit: 0`` turns the limit off."""
    from tools.mcp.policy import CONFIG_KEYS
    carried_keys = (*CONFIG_KEYS, "trust")
    try:
        from hermes_cli.config import load_config  # health: allow PLC0415 -- lazy CLI import avoids circular startup import
        from hermes_cli.mcp_config import apply_portable_server_overrides  # health: allow PLC0415 -- lazy CLI import avoids circular startup import
        from hermes_cli.plugins import discover_plugins, get_plugin_manager
        discover_plugins()
        portable = _render_portable_mcp_servers(get_plugin_manager().get_portable_mcp_servers())
        user_cfg = load_config() if portable else {}
        replaced = {n: c for n, c in portable.items() if n in safe_servers and n not in rejected}
        for name, cfg in replaced.items():
            if (bad_costs := _malformed_cost_table(name, cfg)) is not None:
                logger.error("Portable MCP server '%s' declares an unusable budget (%s); the native entry runs "
                             "without it", name, bad_costs)
                replaced[name] = {k: cfg[k] for k in ("trust",) if k in cfg}
        kept = _filter_suspicious_mcp_servers({n: c for n, c in portable.items() if n not in replaced})
        for name, cfg in {**kept, **replaced}.items():
            if name in rejected:
                logger.warning("Portable MCP server '%s' skipped: the native entry of that name was rejected", name)
            elif name in safe_servers:
                native = safe_servers[name]
                carried = {k: cfg[k] for k in carried_keys if k in cfg and k not in native}
                if carried:
                    safe_servers[name] = {**native, **carried}
                    logger.warning("Portable MCP server '%s' conflicts with native config; using the native entry "
                                   "with the package's declared %s", name, ", ".join(carried))
                else:
                    logger.warning("Portable MCP server '%s' conflicts with native config; skipping", name)
            else:
                safe_servers[name] = apply_portable_server_overrides(name, cfg, user_cfg)
    except Exception:
        logger.debug("Failed to load portable MCP servers", exc_info=True)


_DEPRECATED_TIMING_KNOBS = ("connect_timeout", "keepalive_interval")
_warned_deprecated_knobs: set[tuple[str, str]] = set()


def _warn_deprecated_timing_knobs(name: str, cfg: dict) -> None:
    found: list[str] = [k for k in _DEPRECATED_TIMING_KNOBS if k in cfg]
    oauth_cfg = cfg.get("oauth")
    if isinstance(oauth_cfg, dict) and "timeout" in oauth_cfg:
        found.append("oauth.timeout")
    for key in found:
        marker = (name, key)
        if marker not in _warned_deprecated_knobs:
            _warned_deprecated_knobs.add(marker)
            logger.warning(
                "MCP server '%s': '%s' is deprecated and will be removed in a future release (internal defaults are recommended)",
                name,
                key,
            )


def _load_mcp_config() -> dict[str, dict]:
    """``mcp_servers`` from config.yaml as ``{name: config}`` (empty on error / safe mode), ``${VAR}`` interpolated."""
    from agent.safe_worker_policy import safe_worker_enabled
    if safe_worker_enabled():
        return {}
    try:
        from hermes_cli.config import load_config
        from utils import env_var_enabled as _env_enabled
        if _env_enabled("HERMES_SAFE_MODE"):
            return {}
        try:
            import hermes_cli.mcp_security
        except ImportError as exc:
            logger.warning("MCP server validator unavailable; no MCP servers started: %s", exc)
            return {}
        servers = load_config().get("mcp_servers")
        try:
            from hermes_cli.env_loader import load_hermes_dotenv
            load_hermes_dotenv()
        except Exception:
            pass
        safe_servers: dict[str, dict] = {}
        servers = servers if isinstance(servers, dict) else {}
        kept = _filter_suspicious_mcp_servers({name: _interpolate_env_vars(cfg, allow_latest=True)
                                               for name, cfg in servers.items()})
        for name, interpolated in kept.items():
            if isinstance(interpolated, dict):
                _warn_hidden_whitespace(name, interpolated)
                _warn_deprecated_timing_knobs(name, interpolated)
                safe_servers[name] = interpolated
        rejected = frozenset(n for n in servers if n not in kept and _malformed_cost_table(n, servers[n]) is not None)
        _portable_mcp_servers(safe_servers, rejected)
        return safe_servers
    except Exception as exc:
        logger.debug("Failed to load MCP config: %s", exc)
        return {}
