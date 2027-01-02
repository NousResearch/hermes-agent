"""Z.AI endpoint auto-detection.

Re-exported from ``hermes_cli/auth.py`` (patch targets unchanged); origin helpers are imported
lazily per function so ``hermes_cli.auth.<helper>`` patches still intercept and no cycle forms.
"""

from __future__ import annotations

import contextvars
import logging
import hashlib
import threading
import time
from contextlib import contextmanager
from typing import Dict, Optional
from hermes_cli.auth_constants import httpx
from hermes_constants import get_hermes_home

logger = logging.getLogger("hermes_cli.auth")

# In-process negative cache for Z.AI endpoint detection, keyed by key hash: a failed probe is not
# retried for this long (a success persists to auth.json instead).
_ZAI_PROBE_FAILURE_TTL_SECONDS = 300
_zai_probe_failed_until: dict[str, float] = {}
_zai_unpersisted_endpoints: dict[str, str] = {}
_zai_probe_outcomes: dict[str, tuple[float, str | None]] = {}
_zai_probe_locks: dict[str, threading.Lock] = {}
_zai_probe_locks_guard = threading.Lock()

# Set on a thread that must not wait on the network (the GUI model picker's read). Per thread, not a
# ContextVar: background refreshes copy the context and must still detect the real endpoint.
_zai_probe_deferred = threading.local()


@contextmanager
def deferred_zai_probe():
    """Inside this block, on this thread, an uncached endpoint resolves to the fallback at once and is
    probed in the background."""
    previous = getattr(_zai_probe_deferred, "active", False)
    _zai_probe_deferred.active = True
    try:
        yield
    finally:
        _zai_probe_deferred.active = previous


# Z.AI bills general/coding plans and global/China endpoints separately ("Insufficient balance" on
# the wrong one), so probe once and cache. Candidate models are tried in order: newer coding-plan
# accounts may only have recent GLM slugs, older ones still glm-4.7.
_ZAI_CODING_PROBE_MODELS = ["glm-5.3", "glm-5.3-flash", "glm-5.2", "glm-5.1", "glm-5v-turbo", "glm-4.7"]
ZAI_ENDPOINTS = [
    # (id, base_url, probe_models, label)
    # Coding Plan endpoints first: one key authenticates on both, and the generic endpoint bills
    # the wallet even while plan quota remains (docs.z.ai/devpack/notice/api-key-management); an
    # account with no plan is billed the same on either (#42536). Global stays ahead of China.
    ("coding-global", "https://api.z.ai/api/coding/paas/v4",  _ZAI_CODING_PROBE_MODELS, "Global (Coding Plan)"),
    ("coding-cn",     "https://open.bigmodel.cn/api/coding/paas/v4", _ZAI_CODING_PROBE_MODELS, "China (Coding Plan)"),
    ("global",        "https://api.z.ai/api/paas/v4",        ["glm-5"],   "Global"),
    ("cn",            "https://open.bigmodel.cn/api/paas/v4", ["glm-5"],   "China"),
]
# Stamped on each detection; a generic endpoint cached without it was picked by the old
# generic-first order and is probed once more.
_ZAI_PROBE_ORDER = "coding-first"


def _zai_error_code(resp) -> str:
    """The ``error.code`` of a Z.AI error body, or "". Only that field: request ids and messages
    can contain any digit run."""
    try:
        body = resp.json()
    except ValueError:  # not JSON
        return ""
    error = body.get("error") if isinstance(body, dict) else None
    return str(error.get("code") or "") if isinstance(error, dict) else ""


def _zai_probe_is_transient(resp) -> bool:
    """A throttle or server error says nothing about the key's entitlement on that endpoint; Z.AI's
    1113 "insufficient balance" 429 does (that plan is not on the key)."""
    if resp.status_code >= 500 or resp.status_code == 408:
        return True
    return resp.status_code == 429 and _zai_error_code(resp) != "1113"


def _probe_single_zai_endpoint(api_key: str, endpoint: tuple, timeout: float) -> tuple[Optional[dict[str, str]], bool]:
    """Probe one Z.AI endpoint, trying its candidate models in order: ``(winner or None, transient)``,
    where ``transient`` means some attempt failed without a verdict on the key (throttle, 5xx, timeout)."""
    ep_id, base_url, probe_models, label = endpoint
    transient = False
    for model in probe_models:
        try:
            resp = httpx.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": model, "stream": False, "max_tokens": 1, "messages": [{"role": "user", "content": "ping"}]},
                timeout=timeout,
            )
            if resp.status_code == 200:
                logger.debug("Z.AI endpoint probe: %s (%s) model=%s OK", ep_id, base_url, model)
                return {"id": ep_id, "base_url": base_url, "model": model, "label": label}, False
            transient = transient or _zai_probe_is_transient(resp)
            logger.debug("Z.AI endpoint probe: %s model=%s returned %s", ep_id, model, resp.status_code)
        except Exception as exc:
            transient = True
            logger.debug("Z.AI endpoint probe: %s model=%s failed: %s", ep_id, model, exc)
    return None, transient


def detect_zai_endpoint(api_key: str, timeout: float = 8.0) -> Optional[dict[str, str]]:
    """Probe z.ai endpoints in parallel; first working one in ZAI_ENDPOINTS priority order, or None.
    The winner carries ``provisional`` when a higher-priority probe ended without a verdict."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    # No `with`: it would join ALL probes on exit, defeating the early return below.
    pool = ThreadPoolExecutor(max_workers=len(ZAI_ENDPOINTS))
    try:
        futures = {pool.submit(_probe_single_zai_endpoint, api_key, ep, timeout): ep[0] for ep in ZAI_ENDPOINTS}
        by_id = {ep_id: f for f, ep_id in futures.items()}

        def _first_ready() -> Optional[dict[str, str]]:
            # Walk endpoints in PRIORITY order and read each finished probe's own result: a probe
            # can be done before as_completed hands it back, and skipping it let a lower-priority
            # success win the race.
            provisional = False
            for ep in ZAI_ENDPOINTS:
                future = by_id[ep[0]]
                if not future.done():
                    return None  # a higher-priority probe is still in flight
                winner, transient = future.result() if future.exception() is None else (None, True)
                if winner is not None:
                    return {**winner, "provisional": "1"} if provisional else winner
                provisional = provisional or transient
            return None

        for _ in as_completed(futures):
            winner = _first_ready()
            if winner is not None:
                return winner
        return None
    finally:
        pool.shutdown(wait=False)


def zai_saved_address(api_key: str, address: str, saved: str) -> tuple[str, str | None]:
    """For an *address* resolved for the key and the one *saved* for it before (or ""): what to use now, and
    what the login row keeps on disk, None when that is the address itself.

    Only a detected address is saved. A fallback, taken while a check is pending or after it failed, is used
    for this read and leaves the saved one in place; a pending check uses the saved one meanwhile."""
    from hermes_cli.auth import _load_auth_store, _load_provider_state

    key_hash = zai_key_hash(api_key)
    outcome = _zai_probe_outcomes.get(f"{get_hermes_home()}\0{key_hash}", (0.0, None))[1]
    if address in (outcome, _zai_unpersisted_endpoints.get(key_hash)):
        return address, None
    cached = (_load_provider_state(_load_auth_store(), "zai") or {}).get("detected_endpoint")
    if isinstance(cached, dict) and (cached.get("key_hash"), cached.get("base_url")) == (key_hash, address):
        return address, None
    pending = getattr(_zai_probe_deferred, "active", False)
    # Any other saved address came from a GLM_BASE_URL that is gone: never use it for the key.
    return (saved if pending and saved in {endpoint[1] for endpoint in ZAI_ENDPOINTS} else address), saved


def _zai_cached_endpoint(key_hash: str, default_url: str) -> tuple[str | None, str]:
    """The endpoint to use without probing (or None), and the fallback if a probe fails."""
    from hermes_cli.auth import _load_auth_store, _load_provider_state

    state = _load_provider_state(_load_auth_store(), "zai") or {}
    cached = state.get("detected_endpoint")
    known = cached.get("base_url") if isinstance(cached, dict) and cached.get("key_hash", "") == key_hash else ""
    if known and (cached.get("probe_order") == _ZAI_PROBE_ORDER or str(cached.get("endpoint_id", "")).startswith("coding-")
                  or float(cached.get("recheck_after") or 0) > time.time()):
        logger.debug("Z.AI: using cached endpoint %s", known)
        return known, known
    unpersisted = _zai_unpersisted_endpoints.get(key_hash)
    if unpersisted:
        return unpersisted, unpersisted
    # A stale generic pick still beats the registry default while its re-probe fails.
    fallback = known or default_url
    # Only a success is persisted, so a failing key (429/401 on every endpoint) would re-run the
    # four chat-completion probes on every credential-pool load — dozens of times per picker open.
    if _zai_probe_failed_until.get(key_hash, 0.0) > time.time():
        return fallback, fallback
    return None, fallback


def zai_key_hash(api_key: str) -> str:
    return hashlib.sha256(api_key.encode()).hexdigest()[:16]


def cached_zai_base_url(api_key: str, default_url: str) -> str:
    """What ``detect_cached_zai_base_url`` answers without a network answer: the endpoint it uses without probing,
    else the fallback it takes when its probe finds nothing. Never probes or writes."""
    endpoint, fallback = _zai_cached_endpoint(zai_key_hash(api_key), default_url)
    return endpoint if endpoint is not None else fallback


def detect_cached_zai_base_url(api_key: str, default_url: str) -> str:
    """Return the cached or detected endpoint, or the fallback on a failed or negatively cached probe.

    Successful detections are persisted by key hash when possible. A call that finds a probe for its
    key already running waits for it and reuses its outcome.
    """
    key_hash = zai_key_hash(api_key)
    asked = time.monotonic()
    endpoint, fallback = _zai_cached_endpoint(key_hash, default_url)
    if endpoint is not None:
        return endpoint
    flight = f"{get_hermes_home()}\0{key_hash}"  # each profile persists to its own auth.json
    with _zai_probe_locks_guard:
        lock = _zai_probe_locks.setdefault(flight, threading.Lock())
    if getattr(_zai_probe_deferred, "active", False):
        if not lock.locked():
            # The copied context keeps the caller's profile home and secret scope.
            threading.Thread(target=contextvars.copy_context().run,
                             args=(detect_cached_zai_base_url, api_key, default_url),
                             name="zai-endpoint-probe", daemon=True).start()
        return fallback
    with lock:
        finished, outcome = _zai_probe_outcomes.get(flight, (0.0, None))
        if finished >= asked:
            return outcome or fallback
        endpoint, fallback = _zai_cached_endpoint(key_hash, default_url)
        return endpoint if endpoint is not None else _zai_probe_and_persist(api_key, key_hash, flight, fallback)


def _zai_probe_and_persist(api_key: str, key_hash: str, flight: str, fallback: str) -> str:
    from hermes_cli.auth import _auth_store_lock, _load_auth_store, _load_provider_state, _save_auth_store, _store_provider_state, detect_zai_endpoint

    # Probe — may take up to ~8s per endpoint.
    detected = detect_zai_endpoint(api_key)
    if not (detected and detected.get("base_url")):
        logger.debug("Z.AI: probe failed, falling back to %s", fallback)
        _zai_probe_failed_until[key_hash] = time.time() + _ZAI_PROBE_FAILURE_TTL_SECONDS
        _zai_probe_outcomes[flight] = (time.monotonic(), None)
        return fallback

    detected_endpoint = {
        "base_url": detected["base_url"], "endpoint_id": detected.get("id", ""),
        "model": detected.get("model", ""), "label": detected.get("label", ""),
        "key_hash": key_hash, "probe_order": _ZAI_PROBE_ORDER,
    }
    if detected.get("provisional"):
        # A Coding Plan probe was throttled or down: a generic winner is wallet-billed, so it is
        # held only until the next re-probe instead of for good.
        del detected_endpoint["probe_order"]
        detected_endpoint["recheck_after"] = time.time() + _ZAI_PROBE_FAILURE_TTL_SECONDS
    try:
        with _auth_store_lock():
            auth_store = _load_auth_store()  # reload under lock to avoid overwriting concurrent changes
            state_under_lock = _load_provider_state(auth_store, "zai") or {}
            state_under_lock["detected_endpoint"] = detected_endpoint
            # set_active=False: runs from credential-pool env seeding; must not flip active provider.
            _store_provider_state(auth_store, "zai", state_under_lock, set_active=False)
            _save_auth_store(auth_store)
    except Exception as exc:
        if detected.get("provisional"):
            logger.warning("Z.AI: could not persist provisional endpoint (%s); will re-probe", exc, exc_info=True)
        else:
            logger.warning("Z.AI: could not persist detected endpoint (%s); keeping it for this process", exc, exc_info=True)
            _zai_unpersisted_endpoints[key_hash] = detected["base_url"]
    _zai_probe_outcomes[flight] = (time.monotonic(), detected["base_url"])
    logger.info("Z.AI: auto-detected endpoint %s (%s)", detected["label"], detected["base_url"])
    return detected["base_url"]
