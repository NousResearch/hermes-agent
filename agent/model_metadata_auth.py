"""Request auth for a metadata probe (``/models``, the local server fingerprint, Ollama ``/api/show``).

A probe authenticates the way the configured route authenticates that exact URL: the caller's
credential when it supplied one (a failed token source stays keyless, never borrowing a saved
account), else the key the runtime sends there (``model.base_url``'s credential, then the pool or
own key of the ``providers:`` entry owning the URL; a ``key_cmd`` token is never minted for a probe),
plus the headers configured for it (``model.default_headers`` on the main endpoint, the owning
entry's ``extra_headers``). A caller that drops the key (pricing in ``hermes insights``, a restored
session) then no longer sends a keyless probe that a gated endpoint answers with 401 (#75479,
#158099, #148852), and nothing configured for one URL reaches another. SECURITY: values are
credentials; never log them.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from agent.cache_bounds import evict_oldest
from agent.command_token_source import materialize_probe_api_key
from agent.credential_persistence import fingerprint_secret_value
from agent.model_metadata_memo_keys import endpoint_memo_key
from hermes_cli.config import get_config_path, load_config
from hermes_cli.config_backend import ConfigBackendUnavailable, config_cache_version_or_none
from hermes_cli.config_providers import get_custom_provider_extra_headers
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
    if own is not None:  # "" = the runtime sends no saved key here (keyless row, key_cmd source)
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


def probe_api_key(api_key: object, base_url: str) -> object:
    """*api_key* when the caller supplied a credential (a token source included), else the configured one."""
    if api_key or not base_url:
        return api_key
    return _resolve(base_url)[0]


def probe_headers(api_key: object, base_url: str) -> dict[str, str]:
    """Headers for a metadata probe of *base_url*: the bearer of :func:`probe_api_key` plus configured headers."""
    token = materialize_probe_api_key(probe_api_key(api_key, base_url))
    headers = _resolve(base_url)[1] if base_url else {}
    return {**({"Authorization": f"Bearer {token}"} if token else {}), **headers}


def probe_memo_key(normalized: str, api_key: object) -> tuple[str, str]:
    """``endpoint_memo_key`` for the auth a probe of *normalized* sends; configured headers get their own slot."""
    url, slot = endpoint_memo_key(normalized, api_key)
    headers = _resolve(normalized)[1] if normalized else {}
    return (url, f"{slot}|h:{fingerprint_secret_value(repr(sorted(headers.items())))}") if headers else (url, slot)
