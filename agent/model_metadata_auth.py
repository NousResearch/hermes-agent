"""Request headers for a metadata probe (``/models``, the local server fingerprint, Ollama ``/api/show``).

A probe authenticates the way the configured route authenticates that exact URL: the caller's key,
else the key the runtime sends to it (``model.base_url``'s credential, then the ``providers:`` entry
owning the URL), plus the headers configured for it (``model.default_headers`` on the main endpoint,
the owning entry's ``extra_headers``). A caller that drops the key (pricing in ``hermes insights``, a
restored session) then no longer sends a keyless probe that a gated endpoint answers with 401
(#75479, #158099, #148852), and nothing configured for one URL reaches another. SECURITY: values
are credentials; never log them.
"""

from __future__ import annotations

import logging
import time
from typing import Any

logger = logging.getLogger(__name__)

# A probe burst (fingerprint, /models, /api/show) and a pricing loop over many sessions reuse one
# lookup instead of reloading config and the credential pool per request; a config edit re-resolves.
_TTL_SECONDS = 60.0
_resolved: dict[tuple[str, str, Any], tuple[float, str, dict[str, str]]] = {}


def _configured_key(model_cfg: dict[str, Any], base_url: str) -> str:
    from agent.auxiliary_custom_credentials import declared_custom_key_for_base_url
    from hermes_cli.runtime_provider_custom import main_endpoint_probe_selection

    own = main_endpoint_probe_selection(model_cfg, base_url)
    if own is not None:  # "" = the runtime sends no saved key here (keyless row, key_cmd source)
        return own
    declared = declared_custom_key_for_base_url(base_url, "")
    return declared if isinstance(declared, str) else ""  # never mint a key_cmd token for a probe


def _configured_headers(cfg: dict[str, Any], model_cfg: dict[str, Any], base_url: str) -> dict[str, str]:
    from hermes_cli.config_providers import get_custom_provider_extra_headers
    from hermes_cli.runtime_provider_custom import _is_model_base_url

    headers: dict[str, str] = {}
    if _is_model_base_url(model_cfg, base_url):
        for name in ("default_headers", "extra_headers"):
            block = model_cfg.get(name)
            if isinstance(block, dict):
                headers.update({str(k): str(v) for k, v in block.items() if v is not None})
    headers.update(get_custom_provider_extra_headers(base_url, config=cfg))
    return headers


def _resolve(base_url: str) -> tuple[str, dict[str, str]]:
    from hermes_cli.config import load_config
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from hermes_constants import get_hermes_home

    from hermes_cli.config import get_config_path
    from hermes_cli.config_backend import config_cache_version_or_none

    slot = (str(get_hermes_home()), base_url.strip().rstrip("/"), config_cache_version_or_none(get_config_path()))
    hit = _resolved.get(slot)
    if hit is not None and time.monotonic() - hit[0] < _TTL_SECONDS:
        return hit[1], hit[2]
    try:
        cfg = load_config()
        raw = cfg.get("model")
        model_cfg: dict[str, Any] = raw if isinstance(raw, dict) else {}
        key, headers = _configured_key(model_cfg, slot[1]), _configured_headers(cfg, model_cfg, slot[1])
    except (Exception, ConfigBackendUnavailable):  # the backend's outage is a SystemExit
        logger.debug("Probe credential lookup failed; probing %s without configured auth", slot[1], exc_info=True)
        return "", {}
    _resolved[slot] = (time.monotonic(), key, headers)
    return key, headers


def probe_headers(api_key: object, base_url: str) -> dict[str, str]:
    """Headers for a metadata probe of *base_url*; *api_key* (str or token callable) wins when set."""
    from agent.command_token_source import materialize_probe_api_key

    token = materialize_probe_api_key(api_key)
    key, headers = _resolve(base_url) if base_url else ("", {})
    token = token or key.strip()
    return {**({"Authorization": f"Bearer {token}"} if token else {}), **headers}
