"""Use a pinned saved gateway for the default profile's device protocol only."""
from __future__ import annotations

import hashlib
import json
import re
from urllib.parse import urlsplit

import httpx

from agent.secret_scope import current_secret_scope_home, is_multiplex_active
from hermes_cli import gateway_connections as store
from hermes_cli import gateway_connections_reach as reach
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_constants import get_hermes_home, hermes_home_key, profile_layout_name
from hermes_scope import current_scope

_ROUTE_FIELDS = ("id", "kind", "url", "authMode", "org", "cloudAccountId", "cloudMachineId",
                 "host", "user", "port", "keyPath", "remoteHermesPath", "remoteProfile")
_JOB = r"worker/jobs/[a-f0-9]{32}"
_PATHS = {
    "GET": re.compile(_JOB),
    "POST": re.compile(rf"exchange|worker/capacity|{_JOB}(/(call|heartbeat|finish|stop))?"),
}
_PROTOCOL_HEADERS = {"content-type", "x-hermes-origin", "x-hermes-time", "x-hermes-signature"}


def _owns_registry() -> bool:
    # The saved gateway store is machine-wide; a named profile must not inherit its credentials.
    scope = current_scope()
    if scope is not None and (not scope.is_local or not scope.can_administer):
        return False
    home = get_hermes_home()
    if profile_layout_name(home) is not None or home.resolve() != store.store_path().parent:
        return False
    owner = current_secret_scope_home()
    if scope is None and not owner and is_multiplex_active():
        return False
    # A bound launch scope can keep the caller's home override and have unstamped secrets.
    if scope is not None and hermes_home_key(scope.agent) != hermes_home_key(home):
        return False
    return not owner or hermes_home_key(owner) == hermes_home_key(home)


def _eligible(entry: dict) -> bool:
    if entry["id"] == "local":
        return False
    if entry["kind"] == "ssh":
        return entry.get("remoteProfile", "default") == "default"
    if entry["kind"] not in ("remote", "cloud"):
        return False
    try:
        raw = entry["url"]
        parts = urlsplit(raw)
        url = httpx.URL(raw)
        local = url.scheme == "http" and url.host in ("127.0.0.1", "::1")
        return bool((url.scheme == "https" or local) and url.host and parts.username is None
                    and not url.userinfo and not url.query and not url.fragment
                    and re.fullmatch(r"(/[a-zA-Z0-9_~-][a-zA-Z0-9_.~-]*)*/?", parts.path))
    except (ValueError, httpx.InvalidURL):
        return False


def connections() -> list[dict]:
    try:
        if not _owns_registry():
            return []
        return [{"id": row["id"], "name": row["label"]} for row in store.read_registry()["connections"]
                if _eligible(row)]
    except (OSError, RuntimeError, ValueError):
        return []


def _route(connection_id: str) -> dict:
    row = store.find_connection(connection_id) if _owns_registry() else None
    if not row or not _eligible(row):
        raise ValueError("offline")
    return {key: row.get(key) for key in _ROUTE_FIELDS}


def _pin(route: dict) -> str:
    return hashlib.sha256(json.dumps(route, sort_keys=True).encode()).hexdigest()


def fingerprint(connection_id: str) -> str:
    try:
        return _pin(_route(connection_id))
    except (OSError, RuntimeError, ValueError):
        raise ValueError("offline") from None


def _target(connection_id: str, pin: str, background: bool) -> tuple[str, dict]:
    route = _route(connection_id)
    if _pin(route) != pin:
        raise ValueError("offline")
    base, credentials = reach.resolve_target(connection_id, background=background)
    # OAuth renewal and SSH bootstrap can outlive a registry edit or removal.
    if _route(connection_id) != route:
        raise ValueError("offline")
    if route["kind"] == "ssh":
        if not re.fullmatch(r"http://127\.0\.0\.1:[1-9][0-9]{0,4}", base):
            raise ValueError("offline")
    elif base != route["url"].rstrip("/"):
        raise ValueError("offline")
    if route["authMode"] == "oauth":
        if not re.fullmatch(r"Bearer \S+", credentials.get("Authorization", "")):
            raise ValueError("offline")
    elif not credentials.get(reach.SESSION_TOKEN_HEADER):
        raise ValueError("offline")
    return base, credentials


def send(client: httpx.Client, connection_id: str, fingerprint: str, method: str, path: str,
         body: bytes, headers: dict) -> httpx.Response:
    try:
        if not _PATHS[method].fullmatch(path) or (method == "GET" and body):
            raise ValueError("offline")
        if any(key.lower() not in _PROTOCOL_HEADERS for key in headers):
            raise ValueError("offline")
        base, credentials = _target(connection_id, fingerprint, path == "worker/capacity")
        auth = {k: v for k, v in credentials.items() if k.lower() not in _PROTOCOL_HEADERS}
        url = f"{base}/api/delegation/devices/{path}?profile=default"
        # Do not merge the client's cookies, default query parameters or authentication.
        request = httpx.Request(method, url, content=body, headers={**auth, **headers})
        response = client.send(request, auth=None, follow_redirects=False)
        if response.is_redirect or (response.is_error and "X-Hermes-Signature" not in response.headers):
            raise ValueError("offline")
        response.request = httpx.Request(method, url)
        return response
    except httpx.HTTPError:
        # Execution reconciles a possibly accepted write by job ID on transport failures.
        raise httpx.HTTPError("offline") from None
    except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- never expose resolver or credential errors
        raise ValueError("offline") from None
