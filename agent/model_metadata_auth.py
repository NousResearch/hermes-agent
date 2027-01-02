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
from dataclasses import dataclass
from typing import Any, Optional

from agent.cache_bounds import evict_oldest
from agent.command_token_source import materialize_probe_api_key
from agent.credential_persistence import fingerprint_secret_value
from agent.model_metadata_memo_keys import endpoint_memo_key
from hermes_cli.config import get_config_path, load_config
from hermes_cli.config_backend import ConfigBackendUnavailable, config_cache_version_or_none, config_published_version_or_none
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
    except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- probes are best-effort; tracebacks can contain credentials
        logger.debug("Probe credential lookup failed; probing without configured auth")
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
    except Exception:  # health: allow BLE001 -- any lookup failure must stay keyless; tracebacks can contain secrets
        logger.debug("Live runtime lookup failed; probing without a saved key")
        return True
    return not live_url or _same_endpoint(live_url, base_url)


def probe_api_key(api_key: object, base_url: str) -> object:
    """*api_key* when the caller supplied a credential (a token source included), else the configured
    one, unless a live credential source serves *base_url* (then none: a probe never mints a token)."""
    if api_key or not base_url or _live_credential_source_serves(base_url):
        return api_key
    return _resolve(base_url)[0]


@dataclass(frozen=True, repr=False)
class ProbeAuth:
    """Complete selection from one config entry, including an explicit keyless choice."""

    api_key: str
    headers: dict[str, str]


def probe_headers(api_key: object, base_url: str) -> dict[str, str]:
    """Headers for a metadata probe of *base_url*: the bearer of :func:`probe_api_key` plus configured headers."""
    if isinstance(api_key, ProbeAuth):
        token, headers = api_key.api_key, api_key.headers
    else:
        token = materialize_probe_api_key(probe_api_key(api_key, base_url))
        headers = _resolve(base_url)[1] if base_url else {}
    return {**({"Authorization": f"Bearer {token}"} if token else {}), **headers}


def probe_memo_key(normalized: str, api_key: object) -> tuple[str, str]:
    """``endpoint_memo_key`` for the auth a probe of *normalized* sends; configured headers get their own slot.

    A local client's ``no-key-required`` placeholder is the keyless identity, so it maps to the empty slot
    exactly as ``""`` does: the two must share one probe memo and one disk row, or each re-probes (and can
    never invalidate) the other's entry (#181569).
    """
    headers = _resolve(normalized)[1] if normalized else {}
    return _memo_key_with_headers(normalized, api_key, headers)


def _memo_key_with_headers(normalized: str, api_key: object, headers: dict[str, str]) -> tuple[str, str]:
    if api_key == "no-key-required":
        api_key = ""
    url, slot = endpoint_memo_key(normalized, api_key)
    return (url, f"{slot}|h:{fingerprint_secret_value(repr(sorted(headers.items())))}") if headers else (url, slot)


def resolved_probe_memo_key(normalized: str, *, allow_expired: bool = False) -> Optional[tuple[str, str]]:
    """The ``(url, auth slot)`` a foreground probe of *normalized* would memo under, from the
    in-memory resolution memo ONLY — no config load, just the backend's published-version seam
    (:func:`config_published_version_or_none`): bounded stat plus its conditional digest on the
    file backend, and a cold remote raises, which retires the prior account's slot too (the queued
    warm boots and re-resolves off-thread). ``None`` while unresolved — unresolved is not keyless,
    so the caller reads nothing and queues the warm — and while the config has rotated since this
    resolution: a rotated config never answers from the prior credential slot, even inside the
    TTL. With *allow_expired*, the last positively resolved account's slot answers past the TTL
    while its catalog memo is itself fresh (the caller's TTL check governs), so an ordinary
    age-out never masks a still-fresh same-account answer. The keyless slot answers only when
    resolution positively says the route carries no key, or a live credential source owns the
    endpoint and probes keyless beside any saved key (:func:`probe_api_key`'s account)."""
    hit = _resolved.get((str(get_hermes_home()), normalized.strip().rstrip("/")))
    if hit is None:
        return None
    try:  # rotation seam: retire the slot when the config moved since this resolution; an
        # unknown version (a cold remote state, an unseamed backend) retires it too — the queued
        # warm boots and re-resolves off-thread
        rotated = config_published_version_or_none(get_config_path()) != hit[1]
    except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- an unreadable version must retire the prior slot, not raise into a menu
        rotated = True
    if rotated or (time.monotonic() - hit[0] >= _TTL_SECONDS and not allow_expired):
        return None
    slot = "" if _live_credential_source_serves(normalized) else (hit[2] or "")
    return _memo_key_with_headers(normalized, slot, hit[3])


def local_probe_memo_key(kind: str, model: str, base_url: str, api_key: object = "") -> tuple[str, str, str, str]:
    """In-process local-probe memo key: the probe it repeats plus the identity it authenticates as.

    A local probe answers according to the credential *and* the headers configured for that endpoint,
    so a second profile pointing at the same URL must not be served the first one's window without a
    request. The keyless identity keeps the empty slot, shared exactly as before (#181569).
    """
    return kind, model, *probe_memo_key(base_url.rstrip("/"), api_key)
