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
from typing import TYPE_CHECKING, Any, Callable, Iterator, Literal, Mapping, Optional, TypeVar
from urllib.parse import urlparse

if TYPE_CHECKING:
    from hermes_cli.auth_constants import AuthError
    from hermes_cli.plugin_provider_requests import _Signer
    from hermes_sdk import OAuthResponse, OAuthStatus
    from hermes_sdk.services import OAuthState

# Where a grant lives in auth.json: ``plugin_oauth`` (default), or ``providers.<plugin name>``, the record a
# plugin that moved out of core (or kept its own login before) already holds, so the login survives an
# upgrade and a rollback to the earlier version.
StoreKind = Literal["plugin", "provider"]
_T = TypeVar("_T")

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
    store: StoreKind = "plugin"
    device_authorization_url: str = ""  # RFC 8628 endpoint: sign in with a code on any device

    @property
    def fingerprint(self) -> str:
        """Hash of every field: a grant is used only with the entry it was made for. A field left at its
        default is not hashed, so an entry that declares none of the later fields keeps its old grant."""
        fields = {k: v for k, v in asdict(self).items() if k not in _DEFAULTED or v != _DEFAULTED[k]}
        return hashlib.sha256(json.dumps(fields, sort_keys=True).encode("utf-8")).hexdigest()


_DEFAULTED = {"scope_separator": " ", "redirect_port": 0, "redirect_path": "/callback", "redirect_host": "127.0.0.1",
              "store": "plugin", "device_authorization_url": ""}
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
    if entry.get("store", "plugin") not in ("plugin", "provider"):
        problems.append(f"{where}.store: must be plugin or provider")
    return problems


def _client(entry: dict) -> OAuthClient:
    return OAuthClient(
        id=entry["id"], authorize_url=entry["authorize_url"], token_url=entry["token_url"],
        scopes=tuple(entry["scopes"]), client_id_env=entry["client_id_env"], hosts=tuple(entry["hosts"]),
        client_secret_env=entry.get("client_secret_env") or "",
        authorize_params=tuple(sorted((entry.get("authorize_params") or {}).items())),
        scope_separator=entry.get("scope_separator", " "), redirect_port=entry.get("redirect_port", 0),
        redirect_path=entry.get("redirect_path", "/callback"), redirect_host=entry.get("redirect_host", "127.0.0.1"),
        store=entry.get("store", "plugin"),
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
        if not isinstance(entry, dict):
            problems.append(f"{where}: must be a mapping")
            continue
        entry_problems = _entry_problems(entry, where)
        if entry_problems:
            problems.extend(entry_problems)
            continue
        client = _client(entry)
        if any(c.id == client.id for c in clients):
            problems.append(f"{where}.id: {client.id!r} is declared twice")
        else:
            clients.append(client)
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
    return ", ".join(dict.fromkeys(urlparse(url).hostname or "" for url in (client.authorize_url, client.token_url)))


def oauth_notice(manifest: Mapping[str, Any]) -> str:
    """Install/show text for the declared clients; empty when the plugin declares none."""
    name = str((manifest or {}).get("name") or "<plugin>")
    return "; ".join(
        f"Signs in to {c.id} at {_idp_hosts(c)} for {', '.join(c.hosts)} with `hermes auth add {name}:{c.id}` "
        "(Hermes stores and refreshes the token; the plugin never receives it)"
        for c in parse_oauth_clients(manifest)[0])


def oauth_surface(manifest: Mapping[str, Any]) -> set[str]:
    """One line per client for the re-pin consent delta: a new entry, or a changed authorize host, token host,
    hosts, scopes or store, shows up as added. Any other change only alters the fingerprint, so the user signs in again."""
    lines: set[str] = set()
    for c in parse_oauth_clients(manifest)[0]:
        lines.add(f"{c.id} ({_idp_hosts(c)} -> {', '.join(c.hosts)}; {' '.join(c.scopes)}; store={c.store})")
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
        if client.store == "provider" and (problem := _provider_store_problem(client.id, plugin_key(plugin_dir), plugin_dir)):
            problems.append(problem)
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


# ── Grant store: the active profile's auth.json ────────────────────────────────────────────────────

@dataclass(frozen=True)
class _Slot:
    """Where one grant lives: ``plugin_oauth[key]``, or the flat record ``providers[<id>]`` for an entry with
    ``store: provider``. Rows are read and written in the ``plugin_oauth`` shape either way."""

    client: OAuthClient
    key: str  # "<plugin key>:<id>": the name `hermes auth` takes and messages show

    @property
    def provider(self) -> str:
        return self.client.id if self.client.store == "provider" else ""


def _is_core_provider(oauth_id: str) -> bool:
    import providers
    from hermes_cli.auth import BUILTIN_PROVIDER_IDS
    from hermes_cli.plugin_provider_requests import _PROVIDERS

    providers.list_providers()  # finish discovery, so the registry below is complete
    return oauth_id in BUILTIN_PROVIDER_IDS or oauth_id in _PROVIDERS or oauth_id in providers._REGISTRY


def _ships_provider(plugin_dir: Path, provider: str) -> bool:
    """True when *provider* is registered by a model-provider package inside *plugin_dir*."""
    import providers

    layer = providers._home_layer()
    package = layer.packages.get(layer.owner.get(provider, ""))
    return package is not None and package.resolve().is_relative_to(plugin_dir.resolve())


def _provider_store_problem(oauth_id: str, plugin: str, plugin_dir: Path | None = None) -> str:
    """Why plugin key *plugin* may not keep *oauth_id*'s grant in ``providers.<oauth_id>``; empty when it may.
    That record is the plugin's own earlier login, never one Hermes or another plugin signs in to itself."""
    from hermes_cli.auth import PROVIDER_REGISTRY

    if oauth_id != plugin:
        return f"oauth {oauth_id!r}: store: provider needs the id to be the plugin's own name ({plugin!r})"
    if _is_core_provider(oauth_id) or (
            oauth_id in PROVIDER_REGISTRY and not (plugin_dir and _ships_provider(plugin_dir, oauth_id))):
        return f"oauth {oauth_id!r}: store: provider cannot use the record of a Hermes provider"
    return ""


def _slot_for(plugin_dir: Path, client: OAuthClient) -> _Slot:
    key = plugin_key(plugin_dir)
    if client.store == "provider" and (problem := _provider_store_problem(client.id, key, plugin_dir)):
        raise PermissionError(problem)
    return _Slot(client, f"{key}:{client.id}")


def _read_grant(key: str) -> Optional[dict]:
    from hermes_cli.auth import _load_auth_store

    section = _load_auth_store().get(_SECTION)
    row = section.get(key) if isinstance(section, dict) else None
    return dict(row) if isinstance(row, dict) else None


def _provider_row(state: Mapping[str, Any]) -> dict:
    """A flat provider record as a grant row. A record without ``expires_at`` reads as expired, as the
    provider's own readers treat it; one quarantined by :func:`hermes_cli.auth._quarantine_flat_oauth_state`
    reads as revoked."""
    from hermes_cli.auth import _parse_iso_timestamp

    expires = _parse_iso_timestamp(state.get("expires_at"))
    row = {"access_token": state.get("access_token"), "refresh_token": state.get("refresh_token"),
           "expires_at_ms": int(expires * 1000) if expires is not None else 0,
           "fingerprint": state.get("fingerprint"), "client_id": state.get("client_id"),
           "accounts_base_url": state.get("accounts_base_url"), "api_base_url": state.get("api_base_url")}
    error = state.get("last_auth_error")
    if isinstance(error, dict) and not (row["access_token"] or row["refresh_token"]):
        row["dead"] = str(error.get("code") or "revoked")
    return row


def _read(slot: _Slot) -> Optional[dict]:
    """The grant in this profile only: a provider record is never read from another profile's store."""
    if not slot.provider:
        return _read_grant(slot.key)
    from hermes_cli.auth import _load_auth_store, _provider_state_in

    state = _provider_state_in(_load_auth_store(), slot.provider)
    return None if state is None else _provider_row(state)


def _is_plugin_provider_grant(state: Any, plugin: str) -> bool:
    """True when ``providers[plugin]`` holds a flat grant written by ``plugin_oauth``, the only writer of a
    fingerprint there."""
    return (isinstance(state, Mapping) and not _is_core_provider(plugin)
            and isinstance(state.get("fingerprint"), str) and bool(state["fingerprint"]))


def _drop_owned_provider_grant(store: dict[str, Any], plugin: str) -> bool:
    """Remove ``providers[plugin]`` when it holds a grant written by ``plugin_oauth`` (never ``credential_pool``)."""
    providers = store.get("providers")
    if not isinstance(providers, dict) or not _is_plugin_provider_grant(providers.get(plugin), plugin):
        return False
    del providers[plugin]
    if store.get("active_provider") == plugin:
        store["active_provider"] = None
    return True


def _remove_owned_provider_grant(plugin: str) -> bool:
    from hermes_cli.auth import _auth_store_lock, _load_auth_store, _save_auth_store

    with _auth_store_lock():
        store = _load_auth_store()
        if not _drop_owned_provider_grant(store, plugin):
            return False
        _save_auth_store(store)
        return True


def forget_plugin_grants(plugin: str) -> None:
    """Drop every grant of plugin key *plugin* from the active profile (``hermes plugins remove``)."""
    from hermes_cli.auth import _auth_store_lock, _load_auth_store, _save_auth_store

    with _auth_store_lock():
        store = _load_auth_store()
        changed = False
        section = store.get(_SECTION)
        if isinstance(section, dict):
            stale = [k for k in section if k.rsplit(":", 1)[0] == plugin]
            for key in stale:
                section.pop(key)
                changed = True
        if _drop_owned_provider_grant(store, plugin):
            changed = True
        if changed:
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


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, UTC).isoformat()


def _provider_state(slot: _Slot, previous: Mapping[str, Any], fields: Mapping[str, Any]) -> dict:
    """*fields* as the flat provider record, which earlier versions of the plugin read and refresh."""
    now = time.time()
    expires = int(fields["expires_at_ms"]) / 1000 if fields.get("expires_at_ms") else None
    state = {k: v for k, v in previous.items() if k != "last_auth_error"}
    state.update({
        "access_token": fields["access_token"], "refresh_token": fields.get("refresh_token"),
        "token_type": "Bearer", "auth_type": "oauth_pkce", "obtained_at": _iso(now),
        "expires_at": _iso(expires) if expires else None, "expires_in": max(0, int(expires - now)) if expires else 0,
        "client_id": _env(slot.client.client_id_env, "oauth_client_id_missing", slot.key),
        "fingerprint": slot.client.fingerprint})
    return state


def _save(slot: _Slot, fields: Mapping[str, Any], *, replace: bool = False) -> None:
    """Store token *fields* with the entry's fingerprint under the auth-store lock. A sign-in replaces the
    grant; a refresh keeps the rest of it (a provider record keeps fields only earlier versions read)."""
    from hermes_cli.auth import (
        _auth_store_lock, _load_auth_store, _provider_state_in, _save_auth_store, _store_provider_state,
        _store_section)

    with _auth_store_lock():
        store = _load_auth_store()
        if slot.provider:
            previous = {} if replace else _provider_state_in(store, slot.provider) or {}
            _store_provider_state(store, slot.provider, _provider_state(slot, previous, fields), set_active=False)
        else:
            section = _store_section(store, _SECTION)
            previous = {} if replace else dict(section.get(slot.key) or {})
            section[slot.key] = {**previous, **fields, "fingerprint": slot.client.fingerprint}
        _save_auth_store(store)


def _quarantine(slot: _Slot, exc: AuthError) -> None:
    """Keep no dead tokens, so later calls fail fast without the network; the fingerprint stays."""
    from hermes_cli.auth import (
        _auth_store_lock, _load_auth_store, _provider_state_in, _quarantine_flat_oauth_state, _save_auth_store,
        _store_provider_state, _store_section)

    with _auth_store_lock():
        store = _load_auth_store()
        if slot.provider:
            state = _provider_state_in(store, slot.provider) or {}
            if state.get("fingerprint") is None and _adoptable(slot, _provider_row(state)):
                state["fingerprint"] = slot.client.fingerprint
            _quarantine_flat_oauth_state(state, slot.provider, exc)
            _store_provider_state(store, slot.provider, state, set_active=False)
        else:
            section = _store_section(store, _SECTION)
            section[slot.key] = {"dead": exc.code, "fingerprint": (section.get(slot.key) or {}).get("fingerprint")}
        _save_auth_store(store)


def _remove(slot: _Slot) -> bool:
    """Sign out: True when a grant was removed. Only removes a provider record owned by this plugin."""
    if slot.provider:
        from hermes_cli.auth import _auth_store_lock, _load_auth_store, _provider_state_in, _save_auth_store

        with _auth_store_lock():
            store = _load_auth_store()
            state = _provider_state_in(store, slot.provider)
            if state is None:
                return False
            if not (_is_plugin_provider_grant(state, slot.provider) or _adoptable(slot, _provider_row(state))):
                return False
            providers = store.get("providers")
            if not isinstance(providers, dict) or slot.provider not in providers:
                return False
            del providers[slot.provider]
            if store.get("active_provider") == slot.provider:
                store["active_provider"] = None
            _save_auth_store(store)
            return True
    from hermes_cli.auth import _auth_store_lock

    with _auth_store_lock():
        if _read_grant(slot.key) is None:
            return False
        _write_grant(slot.key, None)
        return True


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


def request_device_code(slot: _Slot) -> DeviceCode:
    """Start a device sign-in: POST the device authorization endpoint the entry declares."""
    client, key = slot.client, slot.key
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


def poll_device_grant(slot: _Slot, code: DeviceCode, *, cancelled: Optional[Callable[[], bool]] = None) -> dict:
    """Poll the token endpoint until the person approves, refuses or the code expires (RFC 8628 interval and
    ``slow_down`` back-off), then check the granted scopes. Returns the token fields; nothing is saved here.
    Raises ``AuthError`` (``oauth_device_code_expired``, ``oauth_authorization_denied``...) or
    ``DeviceFlowCancelled`` once *cancelled* fires."""
    from hermes_cli.auth_constants import DEVICE_CODE_GRANT_TYPE
    from hermes_cli.auth_device_flow import _poll_device_token_generic
    from hermes_cli.auth_oauth_pkce_plugin import _token_fields

    client, key = slot.client, slot.key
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
    return _token_fields(key, payload, {}, "oauth_device_failed")


def device_slot(target: str) -> _Slot:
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
    try:
        return _slot_for(plugin_dir, capable[0])
    except PermissionError as exc:
        raise LookupError(str(exc)) from None


def device_sign_in(slot: _Slot, *, cancelled: Optional[Callable[[], bool]] = None,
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
        code = request_device_code(slot)
    except AuthError as exc:
        yield str(exc.code or "oauth_device_failed")
        return
    yield code
    try:
        fields = poll_device_grant(slot, code, cancelled=is_cancelled)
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
                _save(slot, fields, replace=True)
    except Exception:  # health: allow BLE001 -- a lock timeout or read-only home must not escape next()
        yield "oauth_device_save_failed"
        return
    yield "signed_in" if allowed else "cancelled"


# ── Bearer for signed requests ─────────────────────────────────────────────────────────────────────

def _not_signed_in(message: str):
    from hermes_cli.plugin_provider_requests import ProviderNotSignedIn

    return ProviderNotSignedIn(message)


def _revoked(client: OAuthClient, key: str, code: str):
    return _not_signed_in(f"The {client.id} sign-in for plugin '{key.rsplit(':', 1)[0]}' was revoked ({code}). "
                          f"Run `hermes auth add {key}` to sign in again.")


def _adoptable(slot: _Slot, row: Mapping[str, Any]) -> bool:
    """An old grant is usable only for the same client, issuer and API origin."""
    from agent.secret_scope import get_secret
    from hermes_cli.urllib_security import url_origin

    client = slot.client
    client_id = row.get("client_id")
    if not slot.provider or row.get("fingerprint") is not None or not client_id:
        return False
    if client_id != str(get_secret(client.client_id_env) or "").strip():
        return False
    issuer = url_origin(str(row.get("accounts_base_url") or ""))
    api = url_origin(str(row.get("api_base_url") or ""))
    return (issuer == url_origin(client.authorize_url) == url_origin(client.token_url)
            and _origins(client) == {api})


def _state_of(slot: _Slot, row: Optional[Mapping[str, Any]]) -> OAuthState:
    if row is None:
        return "signed_out"
    if row.get("dead"):
        return "revoked"
    if row.get("fingerprint") != slot.client.fingerprint and not _adoptable(slot, row):
        return "sign_in_needed"
    return "signed_in"


def _usable_grant(row: Optional[dict], slot: _Slot) -> dict:
    client, key = slot.client, slot.key
    plugin = key.rsplit(":", 1)[0]
    state = _state_of(slot, row)
    if row is not None and state == "signed_in":
        return row
    if state == "revoked":
        raise _revoked(client, key, str((row or {}).get("dead")))
    if state == "sign_in_needed":
        raise _not_signed_in(f"Plugin '{plugin}' changed its oauth entry '{client.id}' since you signed in. "
                             f"Run `hermes auth add {key}` to sign in again.")
    raise _not_signed_in(f"Not signed in to {client.id} for plugin '{plugin}' in this Hermes profile. "
                         f"Run `hermes auth add {key}`.")


def _live_token(row: Mapping[str, Any]) -> str:
    token = str(row.get("access_token") or "")
    expires = row.get("expires_at_ms")
    live = expires is None or int(expires) > int(time.time() * 1000) + _EXPIRY_MARGIN_MS
    return token if token and live else ""


def _refresh(slot: _Slot, row: dict) -> str:
    """Rotate the grant; the caller holds the auth-store lock, so a peer process waits instead of spending
    the same refresh token, and a logout cannot be undone by a refresh in flight."""
    from hermes_cli.auth import _OAUTH_GRANT_DEAD_CODES
    from hermes_cli.auth_constants import AuthError
    from hermes_cli.auth_oauth_pkce_plugin import _post_token

    client, key = slot.client, slot.key
    refresh_token = str(row.get("refresh_token") or "")
    if not refresh_token:
        raise _revoked(client, key, "no_refresh_token")
    try:
        fields = _post_token(key, _pkce_config(client, key),
                             {"grant_type": "refresh_token", "refresh_token": refresh_token}, code="oauth_refresh_failed")
    except AuthError as exc:
        if exc.code in _OAUTH_GRANT_DEAD_CODES:
            _quarantine(slot, exc)
            raise _revoked(client, key, str(exc.code)) from None
        raise
    _save(slot, fields)
    return str(fields["access_token"])


def _bearer(slot: _Slot, rejected: str = "") -> str:
    """A live access token. Reading takes no lock (writes are atomic); a refresh re-reads under the lock,
    because a peer may have rotated the grant meanwhile. *rejected* is a token the API answered 401: it is
    refreshed only while it is still the stored one, so a late 401 never spends a newer grant."""
    from hermes_cli.auth import _auth_store_lock

    token = _live_token(_usable_grant(_read(slot), slot))
    if token and token != rejected:
        return token
    with _auth_store_lock():
        row = _usable_grant(_read(slot), slot)
        token = _live_token(row)
        return token if token and token != rejected else _refresh(slot, row)


def _signer(slot: _Slot) -> _Signer:
    from hermes_cli.plugin_provider_requests import _Signer

    def resolve(url: str, rejected: str = "") -> tuple[dict[str, str], str]:
        parsed = urlparse(url)
        if parsed.username is not None or parsed.password is not None:
            raise PermissionError(f"Refusing to send the {slot.client.id} sign-in to a URL with user info")
        # The grant is valid for every declared host, so the request URL (origin already checked) is its base.
        return {"Authorization": f"Bearer {_bearer(slot, rejected)}"}, url

    return _Signer(_origins(slot.client), resolve, resolve)


def _plugin_oauth_spec(plugin_dir: Path, provider: str) -> Optional[_Signer]:
    """How to sign requests for *provider* when the calling plugin declares it under ``oauth:``, else None.

    Core-only, like the ``_PROVIDERS`` resolvers: the resolver returns the bearer, so plugins go through
    ``credentialed_provider_request`` or ``ctx.oauth``, which attribute the caller and check the origin first."""
    client = next((c for c in _declared_clients(plugin_dir) if c.id == provider), None)
    if client is None:
        return None
    signer = _signer(_slot_for(plugin_dir, client))
    # The legacy transport returns a 401 to its caller, who owns any retry.
    from hermes_cli.plugin_provider_requests import _Signer

    return _Signer(signer.origins, signer.resolve)


def _origins(client: OAuthClient) -> frozenset:
    """Origins the bearer may go to: each declared host, HTTPS on the default port."""
    return frozenset(("https", host, 443) for host in client.hosts)


# ── Sign-in, shared by `hermes auth add` and ``ctx.oauth`` ─────────────────────────────────────────

def _unattended() -> bool:
    from approval.context import _is_gateway_approval_context, _no_user_can_answer

    return _no_user_can_answer() or _is_gateway_approval_context()


def _sign_in(slot: _Slot, *, open_browser: bool, timeout: Optional[float]) -> None:
    """Run the browser login in this terminal; the new grant replaces the stored one."""
    from hermes_cli.auth_oauth_pkce_plugin import login

    client, key = slot.client, slot.key
    if _unattended():
        raise PermissionError(f"`hermes auth add {key}` signs you in through a browser; run it in your own "
                              "terminal, not from a gateway, cron job or agent session.")
    secret = " and the client secret" if client.client_secret_env else ""
    print(f"Plugin '{key.rsplit(':', 1)[0]}' signs in to {client.id} at {urlparse(client.authorize_url).hostname}. "
          f"The sign-in code{secret} go to {urlparse(client.token_url).hostname}; the token is sent only to "
          f"{', '.join(client.hosts)}.")
    fields = login(key, _pkce_config(client, key, timeout=timeout), open_browser=open_browser)
    _save(slot, fields, replace=True)


# ── ctx.oauth ──────────────────────────────────────────────────────────────────────────────────────

def _status(slot: _Slot) -> OAuthStatus:
    from hermes_sdk import OAuthStatus

    row = _read(slot)
    state = _state_of(slot, row)
    expires = (row or {}).get("expires_at_ms") if state == "signed_in" else None
    return OAuthStatus(slot.client.id, state, int(expires) / 1000 if expires else None)


class PluginOAuth:
    """``ctx.oauth``: the sign-ins a plugin declares under ``oauth:``, run by Hermes in the plugin's own
    profile. Under ``plugins.isolation: host`` it runs in the Hermes process. Nothing it returns or raises
    holds a token: a status, a response with the attached bearer redacted, or ``hermes_sdk.OAuthError``."""

    def __init__(self, plugin_dir: Optional[Path], home: Callable[[], Path]) -> None:
        self._plugin_dir, self._home = plugin_dir, home

    def declares(self, client: str) -> bool:
        """Whether this plugin's ``oauth:`` block names *client*; a malformed block raises ``ValueError``."""
        return self._plugin_dir is not None and any(c.id == client for c in _declared_clients(self._plugin_dir))

    def status(self, client: str) -> OAuthStatus:
        return self._run(client, _status)

    def request(self, client: str, method: str, url: str, *, json: Any = None, content: Optional[bytes] = None,
                headers: Optional[Mapping[str, str]] = None, timeout: float = 30.0) -> OAuthResponse:
        from hermes_cli.plugin_provider_requests import _send_signed
        from hermes_sdk import OAuthResponse

        def send(slot: _Slot) -> OAuthResponse:
            answer = _send_signed(slot.key, _signer(slot), method, url, json=json, content=content, headers=headers,
                                  timeout=timeout)
            return OAuthResponse(answer.status, answer.headers, answer.body)

        return self._run(client, send)

    def sign_in(self, client: str, *, open_browser: bool = True, timeout: Optional[float] = None) -> OAuthStatus:
        def run(slot: _Slot) -> OAuthStatus:
            _sign_in(slot, open_browser=open_browser, timeout=timeout)
            return _status(slot)

        return self._run(client, run)

    def sign_out(self, client: str) -> bool:
        return self._run(client, _remove)

    def _slot(self, oauth_id: str) -> _Slot:
        found = None if self._plugin_dir is None else next(
            (c for c in _declared_clients(self._plugin_dir) if c.id == oauth_id), None)
        if self._plugin_dir is None or found is None:
            raise PermissionError(f"This plugin does not declare {oauth_id!r} under oauth: in plugin.yaml")
        return _slot_for(self._plugin_dir, found)

    def _run(self, oauth_id: str, action: Callable[[_Slot], _T]) -> _T:
        """*action* in the plugin's profile. Failures are rebuilt outside the handler: the frames and
        httpx objects of the original reach the tokens and the client secret."""
        import httpx

        from agent.secret_scope import UnscopedSecretError
        from hermes_cli.auth_constants import AuthError
        from hermes_cli.plugin_provider_requests import ProviderNotSignedIn
        from hermes_cli.plugins_loader import _plugin_home_scope
        from hermes_sdk import OAuthError

        failure: OAuthError
        with _plugin_home_scope(self._home()):
            try:
                return action(self._slot(oauth_id))
            except ProviderNotSignedIn as exc:
                failure = OAuthError(str(exc), "sign_in_required")
            except (PermissionError, ValueError, UnscopedSecretError) as exc:
                failure = OAuthError(str(exc), "refused")
            except (AuthError, OSError, httpx.HTTPError) as exc:
                failure = OAuthError(str(exc), "failed")
        raise failure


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


def _cli_add_device(slot: _Slot) -> bool:
    from hermes_cli.auth_constants import AuthError
    from hermes_cli.auth_device_flow import _print_device_code_instructions

    client, key = slot.client, slot.key
    plugin = key.rsplit(":", 1)[0]
    if _unattended():
        raise SystemExit(f"`hermes auth add {key} --device` shows a sign-in code; run it in your own terminal, not "
                         f"from a gateway, cron job or agent session. From the paired DM, use `/login {plugin}`.")
    if not client.device_authorization_url:
        raise SystemExit(f"Plugin '{plugin}' does not declare a device sign-in for {client.id}; run "
                         f"`hermes auth add {key}` without --device.")
    try:
        code = request_device_code(slot)
        print(f"Plugin '{plugin}' signs in to {client.id}; the token is sent only to {', '.join(client.hosts)}.")
        _print_device_code_instructions(code.link, code.user_code, open_browser=False)
        print(f"Waiting up to {max(1, code.expires_in // 60)} min (Ctrl+C to cancel)...")
        fields = poll_device_grant(slot, code)
    except KeyboardInterrupt:
        print("\nLogin cancelled.")
        raise SystemExit(130) from None
    except AuthError as exc:
        raise SystemExit(f"Login failed: {exc}") from None
    _save(slot, fields, replace=True)
    print(f"Signed in to {client.id} for plugin '{plugin}'; the grant is stored in this Hermes profile.")
    return True


def _cli_add(args: Any, slot: _Slot) -> bool:
    from hermes_cli.auth_constants import AuthError

    if getattr(args, "device", False):
        return _cli_add_device(slot)
    try:
        _sign_in(slot, open_browser=not getattr(args, "no_browser", False), timeout=getattr(args, "timeout", None))
    except PermissionError as exc:
        raise SystemExit(str(exc)) from None
    except AuthError as exc:
        raise SystemExit(f"Login failed: {exc}") from None
    print(f"Signed in to {slot.client.id} for plugin '{slot.key.rsplit(':', 1)[0]}'; "
          "the grant is stored in this Hermes profile.")
    return True


def _cli_status(args: Any, slot: _Slot) -> bool:
    from hermes_cli.plugin_provider_requests import ProviderNotSignedIn

    row = _read(slot)
    try:
        _usable_grant(row, slot)
    except ProviderNotSignedIn as exc:
        state = {"signed_out": "logged out", "revoked": "revoked"}.get(_state_of(slot, row), "sign-in needed")
        print(f"{slot.key}: {state}\n  {exc}")
        return True
    expires = row.get("expires_at_ms") if row else None
    print(f"{slot.key}: logged in\n  hosts: {', '.join(slot.client.hosts)}" + (
        f"\n  access token valid until {datetime.fromtimestamp(int(expires) / 1000, UTC).isoformat(timespec='seconds')}"
        if expires else ""))
    return True


def _cli_refresh(args: Any, slot: _Slot) -> bool:
    from hermes_cli.auth import _auth_store_lock
    from hermes_cli.auth_constants import AuthError
    from hermes_cli.plugin_provider_requests import ProviderNotSignedIn

    try:
        with _auth_store_lock():
            _refresh(slot, _usable_grant(_read(slot), slot))
    except (AuthError, ProviderNotSignedIn) as exc:
        raise SystemExit(f"Refresh failed: {exc}") from None
    print(f"{slot.key}: refreshed")
    return True


def _cli_logout(args: Any, slot: _Slot) -> bool:
    plugin = slot.key.rsplit(":", 1)[0]
    if _remove(slot):
        print(f"Signed out of {slot.client.id} for plugin '{plugin}'; "
              "the grant was removed from this profile.")
    elif slot.provider and _read(slot) is not None:
        print(f"Kept existing provider record '{slot.provider}' for plugin '{plugin}'; "
              "it was not written by this plugin.")
    else:
        print(f"No stored grant for {slot.client.id} (plugin '{plugin}'); nothing to remove.")
    return True


def _logout_key(plugin: str, oauth_id: str) -> Optional[str]:
    """The stored grant key ``hermes auth logout <plugin>:<id>`` means, without parsing the manifest."""
    from hermes_cli.plugins_cmd import _find_plugin_entry

    entry = _find_plugin_entry(plugin)
    names = [f"{plugin_key(Path(str(entry[4])))}:{oauth_id}"] if entry is not None and entry[4] else []
    return next((key for key in (*names, f"{plugin}:{oauth_id}") if _read_grant(key) is not None), None)


_CLI_ACTIONS = {"add": _cli_add, "status": _cli_status, "refresh": _cli_refresh, "logout": _cli_logout}


def _logout_owned_provider(plugin: str, oauth_id: str) -> bool:
    """Remove an owned ``store: provider`` grant even if the plugin was removed or its manifest is broken."""
    if plugin != oauth_id:
        from hermes_cli.plugins_cmd import _find_plugin_entry

        entry = _find_plugin_entry(plugin)
        if entry is None or not entry[4] or plugin_key(Path(str(entry[4]))) != oauth_id:
            return False
    return _remove_owned_provider_grant(oauth_id)


def handle_auth_action(action: str, args: Any, provider: str) -> Optional[bool]:
    """``hermes auth add|status|refresh|logout <plugin>:<id>``; None when *provider* is not a plugin's
    ``oauth:`` entry (``custom:<name>`` stays the custom-provider pool)."""
    plugin, sep, oauth_id = str(provider or "").partition(":")
    handler = _CLI_ACTIONS.get(action)
    if handler is None or not (sep and plugin and oauth_id) or plugin == "custom":
        return None
    if action == "logout":
        if (key := _logout_key(plugin, oauth_id)) is not None:
            _write_grant(key, None)  # needs no valid oauth: entry: the plugin may be gone or its manifest broken
            print(f"Signed out of {key}; the grant was removed from this profile.")
            return True
        if _logout_owned_provider(plugin, oauth_id):
            print(f"Signed out of {oauth_id}:{oauth_id}; the grant was removed from this profile.")
            return True
    try:
        found = _installed_client(plugin, oauth_id)
        slot = None if found is None else _slot_for(*found)
    except (ValueError, PermissionError) as exc:
        raise SystemExit(str(exc)) from None
    return None if slot is None else handler(args, slot)


__all__ = [
    "DeviceCode", "OAuthClient", "PluginOAuth", "device_sign_in", "device_slot", "forget_plugin_grants", "handle_auth_action",
    "oauth_admission_problems",
    "oauth_admission_warnings", "oauth_notice", "oauth_surface", "parse_oauth_clients", "plugin_key",
]
