"""Credential selection for an explicit custom endpoint.

The route that names a URL owns its credential, in this order: the main key when the URL shares the
main endpoint's origin (so it also wins over an entry owning another path on that host), then the key
of the ``providers.<id>`` entry owning the exact URL, then the host-gated ambient ``OPENAI_API_KEY``
(#91308), which therefore never reaches a third-party endpoint that declares its own key (#145452).
"""

from __future__ import annotations

import contextlib
import hashlib
import ipaddress
import logging
from typing import Any, Callable, Optional

from agent.credential_pool import custom_provider_pool_key_candidates, load_pool
from agent.credential_pool_plugin import runtime_row
from agent.custom_entry_pool import entry_scoped_pool
from hermes_constants import hermes_home_key
from utils import base_url_hostname

logger = logging.getLogger(__name__)

# Per-process dedup for named custom provider placeholder-key logs; keyed by
# (profile home, provider label, base URL, declared_key_source).
_LOGGED_PLACEHOLDER_CUSTOM_KEY_KEYS: set[tuple[str, str, str, bool]] = set()

# Explicit local/private ranges where an auth-free OpenAI-compatible server (Ollama, llama.cpp,
# vLLM, Halogen, Tailscale LAN) is expected by design. Explicit networks avoid stdlib
# ``ip.is_private`` quirks (e.g. cloud-metadata 169.254.0.0/16 or TEST-NET blocks).
_AUTH_FREE_LOCAL_NETWORKS = tuple(ipaddress.ip_network(n) for n in (
    "127.0.0.0/8",
    "10.0.0.0/8",
    "172.16.0.0/12",
    "192.168.0.0/16",
    "100.64.0.0/10",
    "::1/128",
    "fc00::/7",
))


def _is_auth_free_local_base_url(base_url: str) -> bool:
    """True when *base_url* targets a loopback, RFC 1918/4193/6598 private, or ``.local`` host."""
    host = base_url_hostname(base_url)
    if not host:
        return False
    if host == "localhost" or host.endswith(".localhost") or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host.partition("%")[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return any(ip in net for net in _AUTH_FREE_LOCAL_NETWORKS)


def log_named_custom_placeholder_key(
    custom_entry: dict[str, Any],
    provider: str,
    custom_base: str,
    *,
    log: logging.Logger = logger,
) -> None:
    """Log placeholder ``no-key-required`` usage once per profile/provider/endpoint.

    Auth-free local/private endpoints with no declared external key source log at ``DEBUG``;
    routable endpoints and entries whose declared ``key_env`` / ``key_cmd`` resolved empty
    keep ``WARNING`` so genuine misconfigurations surface without flooding logs on repeat calls.
    """
    provider_label = custom_entry.get("name") or provider
    declared_key_source = any(
        str(custom_entry.get(k) or "").strip() != ""
        for k in ("key_env", "api_key_env", "key_cmd")
    )
    dedup_key = (hermes_home_key(), str(provider_label), custom_base, declared_key_source)
    if dedup_key in _LOGGED_PLACEHOLDER_CUSTOM_KEY_KEYS:
        return
    _LOGGED_PLACEHOLDER_CUSTOM_KEY_KEYS.add(dedup_key)
    log_fn = (
        log.debug
        if (_is_auth_free_local_base_url(custom_base) and not declared_key_source)
        else log.warning
    )
    log_fn(
        "resolve_provider_client: named custom provider %r has no resolvable "
        "api_key — request will be sent with placeholder no-key-required "
        "and will 401 on auth-required endpoints",
        provider_label,
    )


def _normalize_api_key(raw: Any) -> str | Callable[[], str]:
    """A key_cmd/Entra callable passes through uncalled; strings are stripped; anything else is ''."""
    if callable(raw) and not isinstance(raw, str):
        return raw
    return raw.strip() if isinstance(raw, str) else ""


def declared_custom_key_for_base_url(base_url: str, provider: str) -> Any:
    """The credential declared by the ``providers:`` entry owning *base_url*, else ``""``.

    A bare ``custom`` route can name a URL that a config-declared provider owns; that entry's own
    key_env/api_key/key_cmd must beat the ambient ``OPENAI_API_KEY`` fallback. A local server
    entry that declares no credential stays keyless (its placeholder is never a borrowed key).
    """
    try:
        from agent.auxiliary_client import _named_custom_api_key
        from agent.custom_entry_pool import custom_entry_for_endpoint, entry_declares_credential
    except ImportError:
        logger.debug("Declared custom credential imports unavailable", exc_info=True)
        return ""
    try:
        found = custom_entry_for_endpoint(base_url, provider)
        if not found:
            return ""
        name, entry = found
        if not entry_declares_credential(entry):
            return ""
        key = _named_custom_api_key(entry, provider or name, base_url)
        return "" if key == "no-key-required" else key
    except Exception:
        logger.debug("Declared custom credential lookup failed for %s", base_url, exc_info=True)
        return ""


def declared_custom_credential_identity(base_url: str, provider: str) -> str:
    """Client-cache identity of the credential the entry owning *base_url* declares, else ``""``.

    Built from the entry's pointers (inline api_key, the key_env value, ``cmd:<key_cmd>``) and a digest
    of the stored pool rows that could serve it, without minting a key_cmd token, seeding the pool or
    selecting from it, so a cache lookup never runs a helper or advances pool rotation; a rotated
    key_env value or an added/removed pool row (which the build takes first) still changes it.
    """
    from agent.auxiliary_client import _scoped_key_env
    from agent.custom_entry_pool import custom_entry_for_endpoint, entry_declares_credential

    found = custom_entry_for_endpoint(base_url, provider)
    if not found or not entry_declares_credential(found[1]):
        return ""
    entry = found[1]
    key_env = str(entry.get("key_env") or entry.get("api_key_env") or "").strip()
    return "\0".join((str(entry.get("api_key") or "").strip(), _scoped_key_env(key_env) if key_env else "",
                      f"cmd:{str(entry.get('key_cmd') or '').strip()}",
                      _stored_pool_digest(base_url, entry.get("provider_key") or entry.get("name") or found[0])))


def _stored_pool_digest(base_url: str, pool_name: str) -> str:
    """Digest of the persisted pool rows under the entry's pool keys (raw auth.json read), else ``""``."""
    from hermes_cli.auth import read_credential_pool
    rows = sorted((str(row.get("id") or ""), str(row.get("access_token") or ""))
                  for key in custom_provider_pool_key_candidates(base_url, pool_name)
                  for row in read_credential_pool(key) if isinstance(row, dict))
    return hashlib.sha256(repr(rows).encode()).hexdigest()[:16] if rows else ""


def entry_pool_key(entry: dict[str, Any], provider: str, base_url: str, model: Optional[str] = None,
                   main_key: Any = None) -> str:
    """The key a side task takes from the custom entry's credential pool, else ``""``: the main turn's row
    (``main_key``) while it is still in rotation, else the pool's ``select``. Under ``round_robin`` or ``random``
    a fresh ``select`` names another row than the main turn's, so one conversation would bill two keys and the
    side task would move the main turn's rotation."""
    with contextlib.suppress(Exception):
        for pool_key in custom_provider_pool_key_candidates(base_url, entry.get("provider_key") or entry.get("name") or provider):
            try:
                pool = entry_scoped_pool(load_pool(pool_key), pool_key, entry, base_url)
                row = (runtime_row(pool, main_key) or pool.select(model=model)) if pool is not None and pool.has_credentials() else None
            except Exception:  # one unreadable pool must not hide the next candidate's
                logger.debug("Custom pool %s unreadable", pool_key, exc_info=True)
                continue
            if key := str(getattr(row, "runtime_api_key", None) or getattr(row, "access_token", "") or "").strip():
                return key
    return ""


def fast_catalog_provider(runtime: dict[str, Any], main_provider: str) -> str:
    """Provider whose catalog supplies the fast model: a ``custom`` runtime resolved from a
    ``providers.<id>`` entry that owns its URL reads that entry's catalog with its own key (#145452)."""
    requested = str(runtime.get("requested_provider") or "").strip()
    if main_provider != "custom" or not requested or requested == "custom":
        return main_provider
    from agent.custom_entry_pool import custom_entry_for_endpoint, named_custom_entry
    from hermes_cli.auth import is_known_auth_provider
    found = named_custom_entry(requested)
    owns = found is not None and custom_entry_for_endpoint(str(runtime.get("base_url") or ""), requested) == found
    # The entry's ``providers:`` key (``custom:<name>`` spellings included), never a built-in's: a
    # registry name would read that provider's catalog and send its fast model to this entry's URL.
    key = str(found[1].get("provider_key") or "") if owns else ""
    return key if key and not is_known_auth_provider(key) else main_provider
