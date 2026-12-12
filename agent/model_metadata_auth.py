"""Request auth for a metadata probe (``/models``, the local server fingerprint, Ollama ``/api/show``).

A probe authenticates the way the configured route authenticates that exact URL: the caller's
credential when it supplied one (a failed token source stays keyless, never borrowing a saved
account), else the key the runtime sends there (``model.base_url``'s credential, then the pool or
own key of the ``providers:`` entry owning the URL; a ``key_cmd`` token is never minted for a probe,
and no saved key goes beside a live credential source or an Entra ID main endpoint),
plus the headers configured for it (``model.default_headers`` on the main endpoint, the owning
entry's ``extra_headers``). A caller that drops the key (pricing in ``hermes insights``, a restored
session) then no longer sends a keyless probe that a gated endpoint answers with 401 (#75479,
#158099, #148852), and nothing configured for one URL reaches another. SECURITY: values are
credentials; never log them.
"""

from __future__ import annotations

import logging
import sys
import time
from typing import Any

from agent.cache_bounds import evict_oldest
from agent.command_token_source import materialize_probe_api_key
from agent.credential_persistence import fingerprint_secret_value
from agent.model_metadata_memo_keys import endpoint_memo_key
from hermes_cli.config import get_config_path, load_config
from hermes_cli.config_backend import ConfigBackendUnavailable, config_cache_version_or_none
from hermes_cli.config_providers import get_custom_provider_extra_headers
from hermes_cli.route_identity import normalize_route_base_url
from hermes_cli.runtime_provider_custom import _is_model_base_url, _named_entry_probe_key, _owning_entry, _rp, main_endpoint_probe_selection
from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)

# A probe burst (fingerprint, /models, /api/show) and a pricing loop over many sessions reuse one
# lookup instead of reloading config and the credential pool per request; a config edit re-resolves.
_TTL_SECONDS = 60.0
_MAX_ENDPOINTS = 64
# (home, url) -> (monotonic stamp, config version, key, headers)
_resolved: dict[tuple[str, str], tuple[float, Any, str, dict[str, str]]] = {}


def _configured_key(model_cfg: dict[str, Any], base_url: str) -> str:
    own = main_endpoint_probe_selection(model_cfg, base_url)
    if own is not None:  # "" = the runtime sends no saved key here (keyless row, key_cmd or Entra ID source)
        return own
    rp = _rp()
    entry = _owning_entry(rp, base_url)
    return (_named_entry_probe_key(rp, entry, base_url) or "") if entry else ""


def _configured_headers(cfg: dict[str, Any], model_cfg: dict[str, Any], base_url: str) -> dict[str, str]:
    headers: dict[str, str] = {}
    if _is_model_base_url(model_cfg, base_url):
        for name in ("default_headers", "extra_headers"):
            block = model_cfg.get(name)
            if isinstance(block, dict):
                headers.update({str(k): str(v) for k, v in block.items() if v is not None})
    headers.update(get_custom_provider_extra_headers(base_url, config=cfg))
    return headers


def _resolve(base_url: str) -> tuple[str, dict[str, str]]:
    slot, now = (str(get_hermes_home()), base_url.strip().rstrip("/")), time.monotonic()
    try:  # a remote config backend's version read can raise its outage (a SystemExit) too
        version = config_cache_version_or_none(get_config_path())
        hit = _resolved.get(slot)
        if hit is not None and hit[1] == version and now - hit[0] < _TTL_SECONDS:
            return hit[2], hit[3]
        cfg = load_config()
        raw = cfg.get("model")
        model_cfg: dict[str, Any] = raw if isinstance(raw, dict) else {}
        key, headers = _configured_key(model_cfg, slot[1]).strip(), _configured_headers(cfg, model_cfg, slot[1])
    except (Exception, ConfigBackendUnavailable):  # the backend's outage is a SystemExit
        logger.debug("Probe credential lookup failed; probing %s without configured auth", slot[1], exc_info=True)
        return "", {}
    evict_oldest(_resolved, slot, lambda value: value[0], _MAX_ENDPOINTS)
    _resolved[slot] = (now, version, key, headers)
    return key, headers


def _same_endpoint(a: str, b: str) -> bool:
    # Canonicalize scheme/host case and default ports (matching httpx/OpenAI.base_url), strip
    # query/fragment (auxiliary_client moves Azure ?api-version=... into default_query), and allow
    # an anthropic_messages runtime that dropped the trailing /v1 its config URL carries.
    def _norm(u: str) -> str:
        stripped = u.strip().split("#", 1)[0].split("?", 1)[0]
        return normalize_route_base_url(stripped).rstrip("/").removesuffix("/v1")

    return _norm(a) == _norm(b)


def _live_credential_source_serves(base_url: str) -> bool:
    """True when this context's live main runtime authenticates *base_url* with a credential source
    (``key_cmd``, Entra ID): it owns that endpoint, so no saved key goes beside it. Read per call,
    never cached: the runtime is context-local while :data:`_resolved` is process-wide."""
    mod = sys.modules.get("agent.auxiliary_client")
    if mod is None:
        return False
    try:
        runtime_main_value = mod._runtime_main_value
        if not callable(runtime_main_value("api_key")):
            return False
        live_url = str(runtime_main_value("base_url") or "")
    except Exception:
        logger.debug("Live runtime lookup failed; probing %s without a saved key", base_url, exc_info=True)
        return True
    return not live_url or _same_endpoint(live_url, base_url)


def _bound_probe_profile(api_key: object):
    if not isinstance(api_key, str) or not api_key:
        return None
    from agent.process_bootstrap import bound_oauth_profile
    from providers import get_provider_profile, list_providers

    aux = sys.modules.get("agent.auxiliary_client")
    if aux is not None and aux._runtime_main_value("auth_mode") == "oauth":
        if api_key == aux._runtime_main_value("api_key"):
            profile = get_provider_profile(aux._runtime_main_value("provider"))
            if profile and profile.oauth_base_url:
                return profile
    return next((profile for profile in list_providers()
                 if profile.oauth_base_url and bound_oauth_profile(profile.name, api_key)), None)


def models_probe_identity(base_url: str, api_key: object):
    if not api_key and not _live_credential_source_serves(base_url):
        managed = _configured_oauth_probe(base_url)
        if managed is not None:
            return managed
    key = probe_api_key(api_key, base_url)
    profile = _bound_probe_profile(key)
    return (profile.oauth_base_url, key, profile) if profile else (base_url, key, None)


def _configured_oauth_probe(base_url: str):
    from agent.credential_pool import load_pool
    from hermes_cli.config import load_config_readonly
    from hermes_cli.runtime_provider import oauth_credential_pool
    from providers import get_provider_profile

    cfg = load_config_readonly().get("model")
    if not isinstance(cfg, dict) or cfg.get("auth_mode") != "oauth":
        return None
    provider = cfg.get("provider")
    profile = get_provider_profile(provider) if isinstance(provider, str) else None
    if profile is None or profile.oauth_base_url != base_url:
        return None
    aux = sys.modules.get("agent.auxiliary_client")
    pinned = aux._runtime_main_value("credential_id") if (
        aux and aux._runtime_main_value("provider") == profile.name and aux._runtime_main_value("auth_mode") == "oauth"
    ) else ""
    pool = oauth_credential_pool(load_pool(profile.name), "oauth", credential_id=pinned)
    row = pool.choose() if pool is not None else None
    return base_url, row.access_token if row is not None else "", profile


def probe_api_key(api_key: object, base_url: str) -> object:
    """*api_key* when the caller supplied a credential (a token source included), else the configured
    one, unless a live credential source serves *base_url* (then none: a probe never mints a token)."""
    if api_key or not base_url or _live_credential_source_serves(base_url):
        return api_key
    return _resolve(base_url)[0]


def probe_headers(api_key: object, base_url: str, *, models_oauth=None) -> dict[str, str]:
    """Headers for a metadata probe of *base_url*: the bearer of :func:`probe_api_key` plus configured headers."""
    token = materialize_probe_api_key(api_key if models_oauth is not None else probe_api_key(api_key, base_url))
    headers = _resolve(base_url)[1] if base_url else {}
    if models_oauth is not None:
        excluded = {"authorization", *(name.lower() for name in models_oauth.oauth_stripped_headers)}
        return {**({"Authorization": f"Bearer {token}"} if token else {}),
                **{k: v for k, v in headers.items() if k.lower() not in excluded}}
    if _bound_probe_profile(token) is not None:
        return {}
    return {**({"Authorization": f"Bearer {token}"} if token else {}), **headers}


def probe_memo_key(normalized: str, api_key: object) -> tuple[str, str]:
    """``endpoint_memo_key`` for the auth a probe of *normalized* sends; configured headers get their own slot."""
    url, slot = endpoint_memo_key(normalized, api_key)
    headers = _resolve(normalized)[1] if normalized else {}
    return (url, f"{slot}|h:{fingerprint_secret_value(repr(sorted(headers.items())))}") if headers else (url, slot)
