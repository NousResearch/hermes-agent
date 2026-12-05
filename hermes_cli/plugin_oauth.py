"""OAuth clients a plugin declares in ``plugin.yaml``: Hermes signs in, stores and refreshes the grant.

A plugin that calls a third-party API with the user's own OAuth client (a Google Cloud client, for example)
declares it under ``oauth:``. ``hermes auth add <plugin>:<id>`` runs the PKCE login of
:mod:`hermes_cli.auth_oauth_pkce_plugin` in a terminal, the grant lives in the active profile's
``auth.json`` (section ``plugin_oauth``) and Hermes refreshes it. The plugin calls
``credentialed_provider_request(<id>, ...)``: Hermes attaches the bearer for the declared hosts only, so
the plugin never holds a token (#139077; the same contract as the Codex lane, #136117).

Each grant remembers a fingerprint of the ``oauth:`` entry it was made for. A later version of the plugin
that changes the token URL, hosts, scopes or client variables gets ``ProviderNotSignedIn`` until the user
signs in again: the grant is used only for what the user consented to. Like capabilities, this is
consent and visibility, not a sandbox.

An entry may also declare ``device_authorization_url`` (RFC 8628): ``hermes auth add <plugin>:<id> --device``
and ``/login <plugin>`` in the paired DM then sign in with a code on any device, for a Hermes on a headless
box. The verification page must be on a host of the entry, and the grant lands in the same store.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass
from dataclasses import field as _field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional
from urllib.parse import urlparse

_SECTION = "plugin_oauth"
_EXPIRY_MARGIN_MS = 120_000  # refresh this long before expiry, as the credential pool does
_TOKEN_TIMEOUT = 10.0  # below AUTH_LOCK_TIMEOUT_SECONDS: a peer waiting for the refresh lock outlives the POST
_CLIENT_ERROR_CODES = frozenset({"invalid_client", "unauthorized_client", "invalid_scope"})
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_ENV_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
# Lowercase DNS name with at least one dot whose last label starts with a letter: no IP literal, port or scheme.
_HOST_RE = re.compile(r"^(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z](?:[a-z0-9-]*[a-z0-9])?$")


@dataclass(frozen=True)
class OAuthClient:
    """One ``oauth:`` entry of a plugin manifest. Holds variable names, never their values."""

    id: str
    authorize_url: str
    token_url: str
    scopes: tuple[str, ...]
    client_id_env: str
    hosts: tuple[str, ...]
    client_secret_env: str = ""
    authorize_params: tuple[tuple[str, str], ...] = ()
    scope_separator: str = " "  # how the scope list is joined; some IdPs (Linear) want ","
    redirect_port: int = 0  # 0 = OS-assigned; pinned for an IdP that allowlists an exact redirect URI
    redirect_path: str = "/callback"
    redirect_host: str = "127.0.0.1"  # "localhost" for an IdP that refuses IP-address redirect URIs
    device_authorization_url: str = ""  # RFC 8628 endpoint: sign in with a code on any device

    @property
    def fingerprint(self) -> str:
        """Hash of every field: a grant is used only with the entry it was made for. A field left at its
        default is not hashed, so an entry that declares none of the later fields keeps its old grant."""
        fields = {k: v for k, v in asdict(self).items() if k not in _DEFAULTED or v != _DEFAULTED[k]}
        return hashlib.sha256(json.dumps(fields, sort_keys=True).encode("utf-8")).hexdigest()


_DEFAULTED = {"scope_separator": " ", "redirect_port": 0, "redirect_path": "/callback", "redirect_host": "127.0.0.1",
              "device_authorization_url": ""}
# fullmatch; no "//" and no "." / ".." segment, since clients and the server rewrite those and the callback would 404
_REDIRECT_PATH_RE = re.compile(r"(?!.*//)(?!(?:.*/)?\.\.?(?:/|$))/[A-Za-z0-9._~/-]*")


# ── Manifest ───────────────────────────────────────────────────────────────────────────────────────

def _parse_url(url: Any):
    """``urlparse`` of *url*; None for a non-string or a URL it cannot read (bad IPv6 literal or port)."""
    if not isinstance(url, str):
        return None
    try:
        parsed = urlparse(url)
        _ = parsed.port  # urlparse checks the port only when it is read
    except ValueError:
        return None
    return parsed


def _url_problems(where: str, url: Any) -> list[str]:
    parsed = _parse_url(url)
    if (parsed is None or not parsed.hostname or parsed.username is not None or parsed.password is not None
            or parsed.fragment):
        return [f"{where}: must be an absolute URL without user info or fragment"]
    if parsed.scheme != "https":  # no loopback exception: the code, refresh token and client secret travel here
        return [f"{where}: must use https"]
    return []


def _hermes_owned_env(name: str) -> bool:
    """A variable Hermes itself reads (a provider key, a platform secret): never a plugin's client variable,
    or a manifest could have Hermes POST that secret to the token URL it names."""
    from hermes_cli.auth import PROVIDER_REGISTRY
    from hermes_cli.config_env_routing import is_registered_env_name

    return is_registered_env_name(name) or any(name in p.api_key_env_vars for p in PROVIDER_REGISTRY.values())


def _entry_problems(entry: dict, where: str) -> list[str]:
    oauth_id = entry.get("id")
    problems = [] if isinstance(oauth_id, str) and _ID_RE.match(oauth_id) else [
        f"{where}.id: {entry.get('id')!r} must be lowercase letters, digits and dashes"]
    for field in ("authorize_url", "token_url"):
        problems += _url_problems(f"{where}.{field}", entry.get(field))
    device = entry.get("device_authorization_url")
    if device is not None:
        device_problems = _url_problems(f"{where}.device_authorization_url", device)
        token = _parse_url(entry.get("token_url"))
        if not device_problems and token is not None and _parse_url(device).hostname != token.hostname:
            device_problems = [f"{where}.device_authorization_url: must be on the token_url host"]
        problems += device_problems
    scopes = entry.get("scopes")
    if not (isinstance(scopes, list) and scopes and all(isinstance(s, str) and s.strip() for s in scopes)):
        problems.append(f"{where}.scopes: must be a non-empty list of scope strings")
    for field, required in (("client_id_env", True), ("client_secret_env", False)):
        name = entry.get(field)
        if (required or name) and not (isinstance(name, str) and _ENV_RE.match(name)):
            problems.append(f"{where}.{field}: {name!r} must be an UPPER_SNAKE environment variable name")
        elif name and _hermes_owned_env(name):
            problems.append(f"{where}.{field}: {name} is a variable Hermes uses itself; declare the plugin's own")
    hosts = entry.get("hosts")
    if not (isinstance(hosts, list) and hosts and all(isinstance(h, str) and _HOST_RE.match(h) for h in hosts)):
        problems.append(f"{where}.hosts: must list lowercase DNS host names (no scheme, port, path or IP address)")
    params = entry.get("authorize_params") or {}
    if not (isinstance(params, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in params.items())):
        problems.append(f"{where}.authorize_params: must map strings to strings")
    if entry.get("scope_separator", " ") not in (" ", ","):
        problems.append(f"{where}.scope_separator: must be a space or a comma")
    port = entry.get("redirect_port", 0)
    if isinstance(port, bool) or not isinstance(port, int) or not (port == 0 or 1024 <= port <= 65535):
        problems.append(f"{where}.redirect_port: must be a port number from 1024 to 65535")
    path = entry.get("redirect_path", "/callback")
    if not (isinstance(path, str) and _REDIRECT_PATH_RE.fullmatch(path)):
        problems.append(f"{where}.redirect_path: must be a URL path starting with / (letters, digits, ._~-/; no // or . / .. segments)")
    if entry.get("redirect_host", "127.0.0.1") not in ("127.0.0.1", "localhost"):
        problems.append(f"{where}.redirect_host: must be 127.0.0.1 or localhost")
    return problems


def _client(entry: dict) -> OAuthClient:
    return OAuthClient(
        id=entry["id"], authorize_url=entry["authorize_url"], token_url=entry["token_url"],
        scopes=tuple(entry["scopes"]), client_id_env=entry["client_id_env"], hosts=tuple(entry["hosts"]),
        client_secret_env=entry.get("client_secret_env") or "",
        authorize_params=tuple(sorted((entry.get("authorize_params") or {}).items())),
        scope_separator=entry.get("scope_separator", " "), redirect_port=entry.get("redirect_port", 0),
        redirect_path=entry.get("redirect_path", "/callback"), redirect_host=entry.get("redirect_host", "127.0.0.1"),
        device_authorization_url=entry.get("device_authorization_url") or "")


def parse_oauth_clients(manifest: Mapping[str, Any]) -> tuple[list[OAuthClient], list[str]]:
    """``oauth:`` from a manifest dict: the well-formed clients, and one problem string per defect."""
    raw = (manifest or {}).get("oauth")
    if raw is None or raw == []:
        return [], []
    if not isinstance(raw, list):
        return [], ["oauth: must be a list of client entries"]
    clients: list[OAuthClient] = []
    problems: list[str] = []
    for index, entry in enumerate(raw):
        where = f"oauth[{index}]"
        entry_problems = _entry_problems(entry, where) if isinstance(entry, dict) else [f"{where}: must be a mapping"]
        if not entry_problems and any(c.id == entry["id"] for c in clients):
            entry_problems = [f"{where}.id: {entry['id']!r} is declared twice"]
        problems += entry_problems
        if not entry_problems:
            clients.append(_client(entry))
    return clients, problems


def _declared_clients(plugin_dir: Path) -> list[OAuthClient]:
    """The plugin's own ``oauth:`` clients; a malformed block fails loud instead of reading as undeclared."""
    from pm.plugin_declarations import native_manifest_file, read_native_manifest

    manifest_file = native_manifest_file(plugin_dir)
    clients, problems = parse_oauth_clients(read_native_manifest(manifest_file) if manifest_file else {})
    if problems:
        raise ValueError(f"Plugin '{plugin_dir.name}' has an invalid oauth: block in plugin.yaml: " + "; ".join(problems))
    return clients


def plugin_key(plugin_dir: Path) -> str:
    """The plugin's key under the plugins root it lives in (``voice``, ``web/exa``); grants are stored by it."""
    from hermes_cli.plugin_provider_requests import _plugin_roots

    for path in (plugin_dir.absolute(), plugin_dir.resolve()):
        for root in _plugin_roots():
            if path != root and path.is_relative_to(root):
                return path.relative_to(root).as_posix()
    return plugin_dir.name


def _idp_hosts(client: OAuthClient) -> str:
    return ", ".join(dict.fromkeys(urlparse(url).hostname for url in (client.authorize_url, client.token_url)))


def oauth_notice(manifest: Mapping[str, Any]) -> str:
    """Install/show text for the declared clients; empty when the plugin declares none."""
    name = str((manifest or {}).get("name") or "<plugin>")
    return "; ".join(
        f"Signs in to {c.id} at {_idp_hosts(c)} for {', '.join(c.hosts)} with `hermes auth add {name}:{c.id}` "
        "(Hermes stores and refreshes the token; the plugin never receives it)"
        for c in parse_oauth_clients(manifest)[0])


def oauth_surface(manifest: Mapping[str, Any]) -> set[str]:
    """One line per client for the re-pin consent delta: a new entry, or a changed authorize host, token host,
    hosts or scopes, shows up as added. Any other change only alters the fingerprint, so the user signs in again."""
    lines: set[str] = set()
    for c in parse_oauth_clients(manifest)[0]:
        lines.add(f"{c.id} ({_idp_hosts(c)} -> {', '.join(c.hosts)}; {' '.join(c.scopes)})")
    return lines


def _declared_env_names(manifest: Mapping[str, Any]) -> set[str]:
    names: set[str] = set()
    for field in ("requires_env", "optional_env"):
        for entry in manifest.get(field) or []:
            names.add(str(entry.get("name") if isinstance(entry, dict) else entry))
    return names


def oauth_admission_problems(manifest: Mapping[str, Any], plugin_dir: Path) -> list[str]:
    """Catalog admission on top of the shape: declared variables, no clash with core sign-ins or ``custom:``."""
    from hermes_cli.plugin_provider_requests import _PROVIDERS

    clients, problems = parse_oauth_clients(manifest)
    declared = _declared_env_names(manifest)
    for client in clients:
        if client.id in _PROVIDERS:
            problems.append(f"oauth id {client.id!r} is a Hermes sign-in provider; pick another id")
        for name in filter(None, (client.client_id_env, client.client_secret_env)):
            if name not in declared:
                problems.append(f"oauth {client.id!r}: {name} must be declared under requires_env or optional_env")
    if clients and plugin_dir.name == "custom":
        problems.append("a plugin named 'custom' cannot declare oauth: `hermes auth add custom:<name>` is a custom provider")
    return problems


def _parent(host: str) -> str:
    """Registered domain, roughly: ``vendor.co.uk`` keeps three labels (no public-suffix list in core)."""
    labels = host.split(".")
    keep = 3 if len(labels) > 2 and len(labels[-1]) == 2 and len(labels[-2]) <= 3 else 2
    return ".".join(labels[-keep:])


def oauth_admission_warnings(manifest: Mapping[str, Any], plugin_dir: Path) -> list[str]:
    """Reviewer warnings: a host outside the sign-in provider's domains (does the IdP own it?), and plugin
    code that names a declared token URL (Hermes refreshes the grant)."""
    clients = parse_oauth_clients(manifest)[0]
    warnings = [f"oauth {c.id!r}: host {host} shares no domain with {_idp_hosts(c)}; check the provider owns it"
                for c in clients for host in c.hosts
                if _parent(host) not in {_parent(urlparse(u).hostname or "") for u in (c.authorize_url, c.token_url)}]
    urls = sorted({c.token_url for c in clients})
    for path in sorted(plugin_dir.rglob("*.py")):
        try:
            text = path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            continue
        warnings += [f"oauth: {path.relative_to(plugin_dir).as_posix()} names the token URL {url}; Hermes "
                     "refreshes the grant, so the plugin should not call it" for url in urls if url in text]
    return warnings


# ── Grant store: section ``plugin_oauth`` of the active profile's auth.json ────────────────────────

def _read_grant(key: str) -> Optional[dict]:
    from hermes_cli.auth import _load_auth_store

    section = _load_auth_store().get(_SECTION)
    row = section.get(key) if isinstance(section, dict) else None
    return dict(row) if isinstance(row, dict) else None


def forget_plugin_grants(plugin: str) -> None:
    """Drop every grant of plugin key *plugin* from the active profile (``hermes plugins remove``)."""
    from hermes_cli.auth import _auth_store_lock, _load_auth_store, _save_auth_store

    with _auth_store_lock():
        store = _load_auth_store()
        section = store.get(_SECTION)
        stale = [k for k in section if k.rsplit(":", 1)[0] == plugin] if isinstance(section, dict) else []
        if stale:
            for key in stale:
                section.pop(key)
            _save_auth_store(store)


def _write_grant(key: str, row: Optional[dict]) -> None:
    """Replace one grant (``None`` removes it) under the auth-store lock; other sections stay as they are."""
    from hermes_cli.auth import _auth_store_lock, _load_auth_store, _save_auth_store, _store_section

    with _auth_store_lock():
        store = _load_auth_store()
        section = _store_section(store, _SECTION)
        if row is None:
            section.pop(key, None)
        else:
            section[key] = row
        _save_auth_store(store)


# ── Token endpoint ─────────────────────────────────────────────────────────────────────────────────

def _auth_error(key: str, message: str, code: str):
    from hermes_cli.auth_constants import AuthError

    return AuthError(f"{key}: {message}", provider=key, code=code)


def _env(name: str, code: str, key: str) -> str:
    from agent.secret_scope import get_secret

    value = str(get_secret(name) or "").strip()
    if not value:
        raise _auth_error(key, f"{name} is not set. Add it to this profile's .env (the plugin declares it).", code)
    return value


def _json_object(response: Any) -> dict:
    try:
        payload = response.json()
    except ValueError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _token_error(key: str, status: int, payload: Mapping[str, Any]):
    """Keep the OAuth ``error`` code a caller can act on; never echo the response body."""
    from hermes_cli.auth import _OAUTH_GRANT_DEAD_CODES

    error = str(payload.get("error") or "").strip()
    if error in _OAUTH_GRANT_DEAD_CODES or error in _CLIENT_ERROR_CODES:
        return _auth_error(key, f"the token endpoint refused the request (HTTP {status}, {error}).", error)
    return _auth_error(key, f"the token endpoint failed with HTTP {status}.", "oauth_refresh_failed")


def _require_granted_scopes(client: OAuthClient, payload: Mapping[str, Any], key: str) -> None:
    granted = payload.get("scope")
    if not isinstance(granted, str) or not granted.strip():
        return  # the IdP did not say which scopes it granted
    # A comma is legal inside an RFC 6749 scope token, so it splits only for an entry that chose the comma dialect.
    granted_set = re.split(r"[,\s]+" if client.scope_separator == "," else r"\s+", granted.strip())
    missing = [scope for scope in client.scopes if scope not in granted_set]
    if missing:
        raise _auth_error(key, "not every permission was granted, so nothing was saved. Missing: "
                          + ", ".join(missing), "oauth_scope_not_granted")


def _token_request(client: OAuthClient, key: str) -> Callable[[dict[str, str]], Mapping[str, Any]]:
    """``OAuthPKCEConfig.token_request``: the client credentials are read right before each POST, so the
    secret never sits in the frozen config, whose repr would show it."""

    def post(fields: dict[str, str]) -> Mapping[str, Any]:
        from hermes_cli.auth import _default_verify
        from hermes_cli.auth_constants import httpx

        form = {**fields, "client_id": _env(client.client_id_env, "oauth_client_id_missing", key)}
        if client.client_secret_env:
            form["client_secret"] = _env(client.client_secret_env, "oauth_client_secret_missing", key)
        failure = ""
        try:
            response = httpx.post(client.token_url, data=form, headers={"Accept": "application/json"},
                                  timeout=_TOKEN_TIMEOUT, verify=_default_verify(), follow_redirects=False)
        except httpx.HTTPError as exc:
            failure = type(exc).__name__
        if failure:  # raised outside the handler: httpx's error keeps the request, whose body holds the secrets
            raise _auth_error(key, f"the token request failed ({failure}).", "oauth_refresh_failed")
        payload = _json_object(response)
        if not 200 <= response.status_code < 300:  # a redirect is a failure too: it is never followed
            raise _token_error(key, response.status_code, payload)
        if fields.get("grant_type") == "authorization_code":
            _require_granted_scopes(client, payload, key)
        return payload

    return post


def _pkce_config(client: OAuthClient, key: str, *, timeout: Optional[float] = None):
    from hermes_cli.auth_oauth_pkce_plugin import OAuthPKCEConfig

    return OAuthPKCEConfig(
        client_id=_env(client.client_id_env, "oauth_client_id_missing", key), authorize_url=client.authorize_url,
        token_url=client.token_url, scopes=client.scopes, extra_authorize_params=dict(client.authorize_params),
        label=key, token_request=_token_request(client, key), timeout_seconds=timeout or 180.0,
        scope_separator=client.scope_separator, redirect_port=client.redirect_port, redirect_path=client.redirect_path,
        redirect_host=client.redirect_host)


# ── Device sign-in (RFC 8628) ──────────────────────────────────────────────────────────────────────

_DEVICE_EXPIRY_CAP = 1800  # seconds: never poll longer than this, whatever the device endpoint says
_DEVICE_INTERVAL_CAP = 30


@dataclass(frozen=True)
class DeviceCode:
    """What the person needs (the verification link and the code) and what the poll needs."""

    link: str
    user_code: str
    expires_in: int
    interval: int
    device_code: str = _field(repr=False)


def _client_form(client: OAuthClient, key: str) -> dict[str, str]:
    form = {"client_id": _env(client.client_id_env, "oauth_client_id_missing", key)}
    if client.client_secret_env:
        form["client_secret"] = _env(client.client_secret_env, "oauth_client_secret_missing", key)
    return form


def _post_form(client: OAuthClient, key: str, url: str, fields: dict[str, str], code: str):
    """POST *fields* plus the client credentials to *url*, never following a redirect. A transport error is
    raised outside its handler: httpx's error keeps the request, whose body holds the client secret."""
    from hermes_cli.auth import _default_verify
    from hermes_cli.auth_constants import httpx

    form = {**fields, **_client_form(client, key)}
    failure = ""
    try:
        return httpx.post(url, data=form, headers={"Accept": "application/json"}, timeout=_TOKEN_TIMEOUT,
                          verify=_default_verify(), follow_redirects=False)
    except httpx.HTTPError as exc:
        failure = type(exc).__name__
    raise _auth_error(key, f"the request to {urlparse(url).hostname} failed ({failure}).", code)


def _verification_host_ok(client: OAuthClient, host: str) -> bool:
    """A host of the entry, or a DNS name sharing the registered domain of its authorize or token host: IdPs often
    serve the verification page beside the endpoints (``www.google.com/device`` for ``accounts.google.com``)."""
    endpoints = {urlparse(client.authorize_url).hostname or "", urlparse(client.token_url).hostname or ""}
    if host in endpoints | set(client.hosts):
        return True
    return bool(_HOST_RE.match(host)) and _parent(host) in {_parent(h) for h in endpoints if _HOST_RE.match(h)}


def _verification_link(client: OAuthClient, payload: Mapping[str, Any], key: str) -> str:
    """The page the person opens. Every verification URL the device endpoint names must be https on a host of
    the entry or its sign-in provider's domain, or a compromised or misconfigured endpoint could send the person
    to a look-alike page."""
    links = [payload.get(name) for name in ("verification_uri_complete", "verification_uri") if payload.get(name)]
    for link in links:
        parsed = _parse_url(link)
        if (parsed is None or parsed.scheme != "https" or not _verification_host_ok(client, parsed.hostname or "")
                or parsed.username is not None or parsed.password is not None):
            raise _auth_error(key, "the device endpoint named a verification page outside the plugin's declared "
                              "hosts, so the sign-in was stopped.", "oauth_device_verification_rejected")
    if not links:
        raise _auth_error(key, "the device endpoint named no verification page.", "oauth_device_failed")
    return str(links[0])


def request_device_code(client: OAuthClient, key: str) -> DeviceCode:
    """Start a device sign-in: POST the device authorization endpoint the entry declares."""
    if not client.device_authorization_url:
        raise _auth_error(key, f"the {client.id} entry declares no device_authorization_url, so it cannot sign "
                          "in with a code.", "oauth_device_unsupported")
    response = _post_form(client, key, client.device_authorization_url, {"scope": client.scope_separator.join(client.scopes)},
                          "oauth_device_failed")
    payload = _json_object(response)
    if not 200 <= response.status_code < 300:
        raise _auth_error(key, f"the device endpoint failed with HTTP {response.status_code}.", "oauth_device_failed")
    device_code, user_code = str(payload.get("device_code") or ""), str(payload.get("user_code") or "")
    try:
        expires_in, interval = int(payload.get("expires_in")), int(payload.get("interval") or 5)
    except (TypeError, ValueError):
        expires_in, interval = 0, 0
    if not (device_code and user_code and expires_in > 0 and interval > 0):
        raise _auth_error(key, "the device endpoint answered without a usable code.", "oauth_device_failed")
    return DeviceCode(link=_verification_link(client, payload, key), user_code=user_code,
                      expires_in=min(expires_in, _DEVICE_EXPIRY_CAP), interval=min(interval, _DEVICE_INTERVAL_CAP),
                      device_code=device_code)


def poll_device_grant(client: OAuthClient, key: str, code: DeviceCode, *,
                      cancelled: Optional[Callable[[], bool]] = None) -> dict:
    """Poll the token endpoint until the person approves, refuses or the code expires (RFC 8628 interval and
    ``slow_down`` back-off), then check the granted scopes. Returns the grant row; nothing is saved here.
    Raises ``AuthError`` (``oauth_device_code_expired``, ``oauth_authorization_denied``...) or
    ``DeviceFlowCancelled`` once *cancelled* fires."""
    from hermes_cli.auth_constants import DEVICE_CODE_GRANT_TYPE
    from hermes_cli.auth_device_flow import _poll_device_token_generic
    from hermes_cli.auth_oauth_pkce_plugin import _token_fields

    fields = {"grant_type": DEVICE_CODE_GRANT_TYPE, "device_code": code.device_code}

    def failed(response: Any, payload: Mapping[str, Any]):
        error = str(payload.get("error") or "")
        if error == "expired_token":
            return _auth_error(key, "the sign-in code expired before it was approved.", "oauth_device_code_expired")
        if error == "access_denied":
            return _auth_error(key, "the sign-in was refused.", "oauth_authorization_denied")
        return _token_error(key, response.status_code, payload)

    payload = _poll_device_token_generic(
        lambda: _post_form(client, key, client.token_url, fields, "oauth_device_failed"),
        expires_in=code.expires_in, poll_interval=code.interval,
        validate_success=lambda p: _require_granted_scopes(client, p, key),
        on_non_json_error=lambda r: _auth_error(key, f"the token endpoint failed with HTTP {r.status_code}.",
                                                "oauth_device_failed"),
        on_error=failed,
        on_timeout=lambda: _auth_error(key, "the sign-in code expired before it was approved.",
                                       "oauth_device_code_expired"),
        cancelled=cancelled)
    return {**_token_fields(key, payload, {}, "oauth_device_failed"), "fingerprint": client.fingerprint}


def save_grant(key: str, row: dict) -> None:
    """Store a grant made by :func:`poll_device_grant` (the same row the browser sign-in stores)."""
    _write_grant(key, row)


def device_client(target: str) -> tuple[OAuthClient, str]:
    """The ``oauth:`` entry ``/login <target>`` means: ``<plugin>`` when the plugin has one entry that can sign
    in with a code, ``<plugin>:<id>`` otherwise. Raises ``LookupError`` with a value-free reason."""
    plugin, _, oauth_id = str(target or "").strip().partition(":")
    from hermes_cli.plugins_cmd import _find_plugin_entry

    entry = _find_plugin_entry(plugin) if plugin and plugin != "custom" else None
    if entry is None or not entry[4]:
        raise LookupError(f"No installed plugin named '{plugin}'.")
    plugin_dir = Path(str(entry[4]))
    try:
        clients = _declared_clients(plugin_dir)
    except ValueError:
        raise LookupError(f"Plugin '{plugin}' has an invalid oauth: block.") from None
    capable = [c for c in clients if c.device_authorization_url and (not oauth_id or c.id == oauth_id)]
    if not capable:
        raise LookupError(f"Plugin '{plugin}' declares no sign-in that works with a code"
                          + (f" under '{oauth_id}'." if oauth_id else "."))
    if len(capable) > 1:
        raise LookupError(f"Plugin '{plugin}' has several sign-ins; name one: "
                          + ", ".join(f"/login {plugin}:{c.id}" for c in capable))
    return capable[0], f"{plugin_key(plugin_dir)}:{capable[0].id}"


def device_sign_in(client: OAuthClient, key: str, *, cancelled: Optional[Callable[[], bool]] = None,
                   may_save: Optional[Callable[[], Any]] = None) -> Iterator[Any]:
    """The device sign-in every surface renders: yields the :class:`DeviceCode`, then exactly one final
    string, ``"signed_in"``, ``"cancelled"`` or an ``AuthError`` code, never an exception from ``next()``.
    *may_save* is a context manager factory yielding whether the grant may be saved (the gateway's own
    cancel check under its lock); without it the grant is saved unless *cancelled* fired."""
    import contextlib

    from hermes_cli.auth_constants import AuthError
    from hermes_cli.auth_device_flow import DeviceFlowCancelled

    is_cancelled = cancelled or (lambda: False)
    try:
        code = request_device_code(client, key)
    except AuthError as exc:
        yield str(exc.code or "oauth_device_failed")
        return
    yield code
    try:
        row = poll_device_grant(client, key, code, cancelled=is_cancelled)
    except DeviceFlowCancelled:
        yield "cancelled"
        return
    except AuthError as exc:
        yield str(exc.code or "oauth_device_failed")
        return
    except Exception:  # health: allow BLE001 -- one terminal state, never a raise; the detail may hold a token
        yield "oauth_device_failed"
        return

    @contextlib.contextmanager
    def default_guard():
        yield not is_cancelled()

    try:
        with (may_save or default_guard)() as allowed:
            if allowed:
                save_grant(key, row)
    except Exception:  # health: allow BLE001 -- a lock timeout or read-only home must not escape next()
        yield "oauth_device_save_failed"
        return
    yield "signed_in" if allowed else "cancelled"


# ── Bearer for credentialed_provider_request ───────────────────────────────────────────────────────

def _not_signed_in(message: str):
    from hermes_cli.plugin_provider_requests import ProviderNotSignedIn

    return ProviderNotSignedIn(message)


def _revoked(client: OAuthClient, key: str, code: str):
    return _not_signed_in(f"The {client.id} sign-in for plugin '{key.rsplit(':', 1)[0]}' was revoked ({code}). "
                          f"Run `hermes auth add {key}` to sign in again.")


def _usable_grant(row: Optional[dict], client: OAuthClient, key: str) -> dict:
    plugin = key.rsplit(":", 1)[0]
    if row is None:
        raise _not_signed_in(f"Not signed in to {client.id} for plugin '{plugin}' in this Hermes profile. "
                             f"Run `hermes auth add {key}`.")
    if row.get("dead"):
        raise _revoked(client, key, str(row["dead"]))
    if row.get("fingerprint") != client.fingerprint:
        raise _not_signed_in(f"Plugin '{plugin}' changed its oauth entry '{client.id}' since you signed in. "
                             f"Run `hermes auth add {key}` to sign in again.")
    return row


def _live_token(row: Mapping[str, Any]) -> str:
    token = str(row.get("access_token") or "")
    expires = row.get("expires_at_ms")
    live = expires is None or int(expires) > int(time.time() * 1000) + _EXPIRY_MARGIN_MS
    return token if token and live else ""


def _refresh(client: OAuthClient, key: str, row: dict) -> str:
    """Rotate the grant; the caller holds the auth-store lock, so a peer process waits instead of spending
    the same refresh token, and a logout cannot be undone by a refresh in flight."""
    from hermes_cli.auth import _OAUTH_GRANT_DEAD_CODES
    from hermes_cli.auth_constants import AuthError
    from hermes_cli.auth_oauth_pkce_plugin import _post_token

    refresh_token = str(row.get("refresh_token") or "")
    if not refresh_token:
        raise _revoked(client, key, "no_refresh_token")
    try:
        fields = _post_token(key, _pkce_config(client, key),
                             {"grant_type": "refresh_token", "refresh_token": refresh_token}, code="oauth_refresh_failed")
    except AuthError as exc:
        if exc.code in _OAUTH_GRANT_DEAD_CODES:
            _write_grant(key, {"dead": exc.code, "fingerprint": row.get("fingerprint")})  # keep no dead tokens
            raise _revoked(client, key, str(exc.code)) from None
        raise
    _write_grant(key, {**row, **fields})
    return str(fields["access_token"])


def _bearer(plugin_dir: Path, client: OAuthClient) -> str:
    """A live access token for the plugin's grant. Reading takes no lock (writes are atomic); a refresh
    re-reads under the lock, because a peer may have rotated the grant meanwhile."""
    from hermes_cli.auth import _auth_store_lock

    key = f"{plugin_key(plugin_dir)}:{client.id}"
    token = _live_token(_usable_grant(_read_grant(key), client, key))
    if token:
        return token
    with _auth_store_lock():
        row = _usable_grant(_read_grant(key), client, key)
        return _live_token(row) or _refresh(client, key, row)


def _plugin_oauth_spec(plugin_dir: Path, provider: str):
    """``(origins, resolver)`` for *provider* when the calling plugin declares it under ``oauth:``, else None.

    Core-only, like the ``_PROVIDERS`` resolvers: the resolver returns the bearer, so plugins go through
    ``credentialed_provider_request``, which attributes the caller and checks the origin first."""
    client = next((c for c in _declared_clients(plugin_dir) if c.id == provider), None)
    if client is None:
        return None

    def resolve(url: str) -> tuple[dict[str, str], str]:
        parsed = urlparse(url)
        if parsed.username is not None or parsed.password is not None:
            raise PermissionError(f"Refusing to send the {client.id} sign-in to a URL with user info")
        # The grant is valid for every declared host, so the request URL (origin already checked) is its base.
        return {"Authorization": f"Bearer {_bearer(plugin_dir, client)}"}, url

    return _origins(client), resolve


def _origins(client: OAuthClient) -> frozenset:
    """Origins the bearer may go to: each declared host, HTTPS on the default port."""
    return frozenset(("https", host, 443) for host in client.hosts)


# ── hermes auth add|status|refresh|logout <plugin>:<id> ────────────────────────────────────────────

def _installed_client(plugin: str, oauth_id: str) -> Optional[tuple[Path, OAuthClient]]:
    """Resolve *plugin* the way ``hermes plugins show`` does, then its ``oauth:`` entry *oauth_id*."""
    from hermes_cli.plugins_cmd import _find_plugin_entry

    entry = _find_plugin_entry(plugin)
    if entry is None or not entry[4]:
        return None
    plugin_dir = Path(str(entry[4]))
    client = next((c for c in _declared_clients(plugin_dir) if c.id == oauth_id), None)
    return (plugin_dir, client) if client is not None else None


def _unattended() -> bool:
    from approval.context import _is_gateway_approval_context, _no_user_can_answer

    return _no_user_can_answer() or _is_gateway_approval_context()


def _cli_add_device(client: OAuthClient, key: str) -> bool:
    from hermes_cli.auth_constants import AuthError
    from hermes_cli.auth_device_flow import _print_device_code_instructions

    plugin = key.rsplit(":", 1)[0]
    if not client.device_authorization_url:
        raise SystemExit(f"Plugin '{plugin}' does not declare a device sign-in for {client.id}; run "
                         f"`hermes auth add {key}` without --device.")
    try:
        code = request_device_code(client, key)
        print(f"Plugin '{plugin}' signs in to {client.id}; the token is sent only to {', '.join(client.hosts)}.")
        _print_device_code_instructions(code.link, code.user_code, open_browser=False)
        print(f"Waiting up to {max(1, code.expires_in // 60)} min (Ctrl+C to cancel)...")
        row = poll_device_grant(client, key, code)
    except KeyboardInterrupt:
        print("\nLogin cancelled.")
        raise SystemExit(130) from None
    except AuthError as exc:
        raise SystemExit(f"Login failed: {exc}") from None
    save_grant(key, row)
    print(f"Signed in to {client.id} for plugin '{plugin}'; the grant is stored in this Hermes profile.")
    return True


def _cli_add(args: Any, client: OAuthClient, key: str) -> bool:
    from hermes_cli.auth_constants import AuthError
    from hermes_cli.auth_oauth_pkce_plugin import login

    if _unattended():
        raise SystemExit(f"`hermes auth add {key}` signs you in through a browser; run it in your own terminal, "
                         "not from a gateway, cron job or agent session. From the paired DM, `/login "
                         f"{key.rsplit(':', 1)[0]}` works when the plugin declares a device sign-in.")
    if getattr(args, "device", False):
        return _cli_add_device(client, key)
    secret = " and the client secret" if client.client_secret_env else ""
    print(f"Plugin '{key.rsplit(':', 1)[0]}' signs in to {client.id} at {urlparse(client.authorize_url).hostname}. "
          f"The sign-in code{secret} go to {urlparse(client.token_url).hostname}; the token is sent only to "
          f"{', '.join(client.hosts)}.")
    try:
        fields = login(key, _pkce_config(client, key, timeout=getattr(args, "timeout", None)),
                       open_browser=not getattr(args, "no_browser", False))
    except AuthError as exc:
        raise SystemExit(f"Login failed: {exc}") from None
    _write_grant(key, {**fields, "fingerprint": client.fingerprint})
    print(f"Signed in to {client.id} for plugin '{key.rsplit(':', 1)[0]}'; the grant is stored in this Hermes profile.")
    return True


def _cli_status(args: Any, client: OAuthClient, key: str) -> bool:
    from hermes_cli.plugin_provider_requests import ProviderNotSignedIn

    row = _read_grant(key)
    try:
        _usable_grant(row, client, key)
    except ProviderNotSignedIn as exc:
        state = "logged out" if row is None else "revoked" if row.get("dead") else "sign-in needed"
        print(f"{key}: {state}\n  {exc}")
        return True
    expires = row.get("expires_at_ms") if row else None
    print(f"{key}: logged in\n  hosts: {', '.join(client.hosts)}" + (
        f"\n  access token valid until {datetime.fromtimestamp(int(expires) / 1000, UTC).isoformat(timespec='seconds')}"
        if expires else ""))
    return True


def _cli_refresh(args: Any, client: OAuthClient, key: str) -> bool:
    from hermes_cli.auth import _auth_store_lock
    from hermes_cli.auth_constants import AuthError
    from hermes_cli.plugin_provider_requests import ProviderNotSignedIn

    try:
        with _auth_store_lock():
            _refresh(client, key, _usable_grant(_read_grant(key), client, key))
    except (AuthError, ProviderNotSignedIn) as exc:
        raise SystemExit(f"Refresh failed: {exc}") from None
    print(f"{key}: refreshed")
    return True


def _cli_logout(args: Any, client: OAuthClient, key: str) -> bool:
    _write_grant(key, None)
    print(f"Signed out of {client.id} for plugin '{key.rsplit(':', 1)[0]}'; the grant was removed from this profile.")
    return True


def _logout_key(plugin: str, oauth_id: str) -> Optional[str]:
    """The stored grant key ``hermes auth logout <plugin>:<id>`` means, without parsing the manifest."""
    from hermes_cli.plugins_cmd import _find_plugin_entry

    entry = _find_plugin_entry(plugin)
    names = [f"{plugin_key(Path(str(entry[4])))}:{oauth_id}"] if entry is not None and entry[4] else []
    return next((key for key in (*names, f"{plugin}:{oauth_id}") if _read_grant(key) is not None), None)


_CLI_ACTIONS = {"add": _cli_add, "status": _cli_status, "refresh": _cli_refresh, "logout": _cli_logout}


def handle_auth_action(action: str, args: Any, provider: str) -> Optional[bool]:
    """``hermes auth add|status|refresh|logout <plugin>:<id>``; None when *provider* is not a plugin's
    ``oauth:`` entry (``custom:<name>`` stays the custom-provider pool)."""
    plugin, sep, oauth_id = str(provider or "").partition(":")
    handler = _CLI_ACTIONS.get(action)
    if handler is None or not (sep and plugin and oauth_id) or plugin == "custom":
        return None
    if action == "logout" and (key := _logout_key(plugin, oauth_id)) is not None:
        _write_grant(key, None)  # needs no valid oauth: entry: the plugin may be gone or its manifest broken
        print(f"Signed out of {key}; the grant was removed from this profile.")
        return True
    try:
        found = _installed_client(plugin, oauth_id)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    if found is None:
        return None
    plugin_dir, client = found
    return handler(args, client, f"{plugin_key(plugin_dir)}:{client.id}")


__all__ = [
    "DeviceCode", "OAuthClient", "device_client", "device_sign_in", "forget_plugin_grants", "handle_auth_action", "oauth_admission_problems",
    "oauth_admission_warnings", "oauth_notice", "oauth_surface", "parse_oauth_clients", "plugin_key",
]
