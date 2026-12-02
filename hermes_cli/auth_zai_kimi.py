"""Z.AI endpoint detection, and the pool rows whose endpoint follows from their key (Kimi Code, Z.AI).

The rule: a request never waits on endpoint detection.

- **Requests** use the row's current URL, or the key's cached verdict when there is one
  (``detect_cached_zai_base_url``). When a detection is due, the request starts it in the
  background and goes on.
- **Detection** is a background job per key hash. It is single-flight in this process
  (``_zai_jobs``) and best-effort across processes (``detecting_until`` in the cache). It probes
  with main's per-model timeout and no request-scoped budget, then saves its verdict to the key's
  cache entry. The next pick or pool load moves the row there.
- **Pool load and every surface that only reports** (readiness, doctor, ``auth list``) read the
  cache. Seeding and row repair run inside ``cached_endpoints_only()``.
- **Verdict lifecycle** (``_settled_entry``):
  - A detection's pick replaces the cached verdict only when it ranks higher, or when it is
    definitive (every endpoint ranked above it gave a definite no). A hiccup never moves a key down.
  - A Coding Plan verdict whose higher endpoints all gave a definite no is final. Only a real
    request failing on it with an auth or plan error re-detects it (``report_key_routed_failure``).
  - A generic verdict, or a Coding Plan verdict with an inconclusive higher endpoint, is rechecked
    in the background. The recheck probes only the endpoints ranked above the verdict.
  - "Nothing answered" is ``failed_until``.
  - Every wait is ``recheck_window``: 300 s, doubling while detections end where they started, up
    to 1 h, and back to 300 s on any change.

Re-exported from ``hermes_cli/auth.py`` (patch targets unchanged); origin helpers are imported
lazily per function so ``hermes_cli.auth.<helper>`` patches still intercept and no cycle forms.
"""

from __future__ import annotations

import contextlib
import contextvars
import enum
import hashlib
import logging
import threading
import time
from typing import Callable, Iterator, Optional
from hermes_cli.auth_constants import httpx
from hermes_constants import hermes_home_key

logger = logging.getLogger("hermes_cli.auth")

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
_ZAI_RANK = {base_url: rank for rank, (_id, base_url, _models, _label) in enumerate(ZAI_ENDPOINTS)}
_ZAI_CODING_URLS = frozenset(ep[1] for ep in ZAI_ENDPOINTS if ep[0].startswith("coding-"))
# Stamped on each detection (older readers treat an unstamped generic pick as stale).
_ZAI_PROBE_ORDER = "coding-first"
# Each probe's timeout (main's). Nothing on the request path waits on it.
_ZAI_PROBE_TIMEOUT_SECONDS = 8.0
# Longest one detection can run: every candidate model of an endpoint timing out in turn. Another
# process seeing ``detecting_until`` holds off this long.
_ZAI_DETECTION_MAX_SECONDS = len(_ZAI_CODING_PROBE_MODELS) * _ZAI_PROBE_TIMEOUT_SECONDS + 2
_ZAI_RECHECK_MIN_SECONDS = 300
_ZAI_RECHECK_MAX_SECONDS = 3600

# Single flight: this process's detection job per (profile home, key hash).
_zai_jobs: dict[tuple[str, str], threading.Thread] = {}
_zai_jobs_guard = threading.Lock()
# The backoff this process last set per (profile home, key hash): if auth.json cannot be written,
# the next request still starts no new detection before it.
_zai_next_job_at: dict[tuple[str, str], float] = {}
# A verdict this process could not save (read-only HERMES_HOME, auth-store lock timeout), per
# (profile home, key hash): requests use it instead of the registry default.
_zai_unsaved: dict[tuple[str, str], dict] = {}
# False inside ``cached_endpoints_only()``.
_zai_detection_allowed: contextvars.ContextVar[bool] = contextvars.ContextVar("zai_detection_allowed", default=True)


class _Mode(enum.Enum):
    FULL = "full"        # every endpoint: no verdict yet, or a request failed on the verdict
    UPGRADE = "upgrade"  # only the endpoints ranked above the verdict


@contextlib.contextmanager
def cached_endpoints_only() -> Iterator[None]:
    """Inside this block, Z.AI keys resolve from cached verdicts only, and no detection starts."""
    token = _zai_detection_allowed.set(False)
    try:
        yield
    finally:
        _zai_detection_allowed.reset(token)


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
    where ``transient`` means some attempt failed without a verdict on the key (throttle, 5xx, timeout).
    One at a time: a probe that answers 200 is billed, so an endpoint bills at most one."""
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
        except httpx.HTTPError as exc:  # timeout, refused, reset: no verdict on the key
            transient = True
            logger.debug("Z.AI endpoint probe: %s model=%s failed: %s", ep_id, model, exc)
        except Exception as exc:  # health: allow BLE001 -- one model's unreadable reply must not discard the next model's answer
            transient = True
            logger.warning("Z.AI endpoint probe: %s model=%s: unreadable reply (%s)", ep_id, model, exc, exc_info=True)
    return None, transient


def _probe_zai_endpoints(api_key: str, endpoints: list, timeout: float,
                         on_interim: Optional[Callable[[dict[str, str]], None]] = None) -> tuple[Optional[dict[str, str]], bool]:
    """Probe *endpoints* in parallel: ``(winner, inconclusive)``. The winner is the first endpoint, in
    the given (priority) order, that answered 200; *inconclusive* means an endpoint ranked above it
    (above none, when nothing answered) ended without a verdict. While a higher-ranked probe is still
    in flight, ``on_interim`` gets each better endpoint that has answered."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    if not endpoints:
        return None, False
    # No `with`: it would join ALL probes on exit, defeating the early return below.
    pool = ThreadPoolExecutor(max_workers=len(endpoints))
    try:
        futures = [pool.submit(_probe_single_zai_endpoint, api_key, ep, timeout) for ep in endpoints]

        def _first_ready() -> Optional[tuple[Optional[dict[str, str]], bool]]:
            # Walk endpoints in PRIORITY order and read each finished probe's own result: a probe
            # can be done before as_completed hands it back, and skipping it let a lower-priority
            # success win the race.
            inconclusive = False
            for future in futures:
                if not future.done():
                    return None  # a higher-priority probe is still in flight
                winner, transient = future.result() if future.exception() is None else (None, True)
                if winner is not None:
                    return winner, inconclusive
                inconclusive = inconclusive or transient
            return None, inconclusive

        def _best_answered() -> Optional[dict[str, str]]:
            done = (f.result()[0] for f in futures if f.done() and f.exception() is None)
            return next((winner for winner in done if winner is not None), None)

        ready: Optional[tuple[Optional[dict[str, str]], bool]] = None
        interim: Optional[dict[str, str]] = None
        for _ in as_completed(futures):
            ready = _first_ready()
            if ready is not None:
                break
            best = _best_answered()
            if on_interim is not None and best is not None and best is not interim:
                interim = best
                on_interim(best)
        return ready or (None, True)  # after the last probe, _first_ready always answers
    finally:
        pool.shutdown(wait=False)


def detect_zai_endpoint(api_key: str, timeout: float = _ZAI_PROBE_TIMEOUT_SECONDS) -> Optional[dict[str, str]]:
    """Probe z.ai endpoints in parallel; first working one in ZAI_ENDPOINTS priority order, or None.
    The winner carries ``provisional`` when a higher-priority probe ended without a verdict."""
    winner, inconclusive = _probe_zai_endpoints(api_key, ZAI_ENDPOINTS, timeout)
    return {**winner, "provisional": "1"} if winner is not None and inconclusive else winner


def _zai_key_hash(api_key: str) -> str:
    return hashlib.sha256(api_key.encode()).hexdigest()[:16]


def _zai_detections(state: dict) -> dict:
    """Z.AI detection entries by key hash. Each key has its own slot: a single shared slot made a
    multi-key pool's keys evict each other and re-probe on every resolve. ``detected_endpoint`` is
    the single slot older installs wrote; it is read as its key's entry. The file is user-editable,
    so a malformed entry is read as absent."""
    per_key = state.get("detected_endpoints")
    detections = {h: e for h, e in per_key.items() if isinstance(h, str) and isinstance(e, dict)} if isinstance(per_key, dict) else {}
    legacy = state.get("detected_endpoint")
    if isinstance(legacy, dict) and isinstance(legacy.get("key_hash"), str) and legacy["key_hash"]:
        detections.setdefault(legacy["key_hash"], legacy)
    return detections


def _zai_entry(key_hash: str) -> dict:
    """This key's cache entry (or the verdict this process could not save); ``base_url`` only when
    it is a usable string."""
    from hermes_cli.auth import _load_auth_store, _load_provider_state
    entry = dict(_zai_detections(_load_provider_state(_load_auth_store(), "zai") or {}).get(key_hash) or {})
    if not (isinstance(entry.get("base_url"), str) and entry["base_url"]):
        entry.pop("base_url", None)
        entry = dict(_zai_unsaved.get((hermes_home_key(), key_hash)) or entry)
    return entry


def _zai_timestamp(value) -> float:
    """A cached timestamp or window; a malformed one is read as unset."""
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0


def _save_zai_detection(key_hash: str, update: Callable[[dict], dict]) -> bool:
    """Replace this key's detection entry with ``update(current_entry)`` under the auth-store lock;
    False when the write failed (logged)."""
    from hermes_cli.auth import _auth_store_lock, _load_auth_store, _load_provider_state, _save_auth_store, _store_provider_state
    try:
        with _auth_store_lock():
            auth_store = _load_auth_store()  # reload under lock to avoid overwriting concurrent changes
            state = _load_provider_state(auth_store, "zai") or {}
            detections = _zai_detections(state)
            state["detected_endpoints"] = {**detections, key_hash: update(dict(detections.get(key_hash) or {}))}
            state.pop("detected_endpoint", None)  # migrated into detected_endpoints above
            # set_active=False: a background job; it must not flip the active provider.
            _store_provider_state(auth_store, "zai", state, set_active=False)
            _save_auth_store(auth_store)
        return True
    except Exception as exc:  # health: allow BLE001 -- the cache is an optimisation; resolution goes on
        logger.warning("Z.AI: could not save endpoint detection (%s); keeping it for this process", exc, exc_info=True)
        return False


def _verdict_rank(entry: dict) -> Optional[int]:
    """Priority rank of the entry's verdict, None without one. A hand-edited URL outside
    ZAI_ENDPOINTS ranks below every endpoint."""
    url = entry.get("base_url")
    return None if not url else _ZAI_RANK.get(url.rstrip("/"), len(ZAI_ENDPOINTS))


def _scheduled_mode(entry: dict, default_url: str, now: float) -> Optional[_Mode]:
    """The detection a request should start for this key now, or None."""
    if _zai_timestamp(entry.get("detecting_until")) > now:
        return None  # another process is detecting it
    if "base_url" not in entry:
        if not entry and default_url.rstrip("/") in _ZAI_CODING_URLS:
            return None  # a row stored at a Coding Plan endpoint, never detected: that URL is its verdict
        return _Mode.FULL if _zai_timestamp(entry.get("failed_until")) <= now else None
    if "recheck_after" in entry:
        return _Mode.UPGRADE if _zai_timestamp(entry["recheck_after"]) <= now else None
    # No schedule (written by an older version): a Coding Plan pick is final, a generic one is rechecked.
    return None if entry["base_url"].rstrip("/") in _ZAI_CODING_URLS else _Mode.UPGRADE


def _settled_entry(previous: dict, winner: Optional[dict], inconclusive: bool, mode: _Mode,
                   key_hash: str, now: float, baseline: Optional[dict] = None) -> dict:
    """The key's cache entry after a detection in *mode* found *winner* (see the module docstring).
    The backoff doubles when the verdict is the one *baseline* (default *previous*) held."""
    prev_rank = _verdict_rank(previous)
    definitive = mode is _Mode.FULL and not inconclusive
    verdict = {k: previous[k] for k in ("base_url", "endpoint_id", "model", "label", "probe_order") if k in previous}
    if winner is not None and (prev_rank is None or _verdict_rank(winner) < prev_rank or definitive):
        verdict = {"base_url": winner["base_url"], "endpoint_id": winner["id"], "model": winner["model"],
                   "label": winner["label"], "probe_order": _ZAI_PROBE_ORDER}
    elif winner is None and definitive:
        verdict = {}  # every endpoint refused the key
    final = bool(verdict) and verdict["base_url"].rstrip("/") in _ZAI_CODING_URLS and not inconclusive
    baseline = previous if baseline is None else baseline
    unchanged = verdict.get("base_url") == baseline.get("base_url")
    window = _zai_timestamp(baseline.get("recheck_window")) * 2 if unchanged else 0.0
    window = min(max(window, _ZAI_RECHECK_MIN_SECONDS), _ZAI_RECHECK_MAX_SECONDS)
    entry = {**verdict, "key_hash": key_hash, "checked_at": now, "recheck_window": window}
    if not verdict:
        entry["failed_until"] = now + window
    elif not final:
        entry["recheck_after"] = now + window
    return entry


def _run_zai_detection(api_key: str, key_hash: str, mode: _Mode) -> None:
    """The background job: probe, then save the verdict to the key's cache entry."""
    previous = _zai_entry(key_hash)
    rank = _verdict_rank(previous)
    endpoints = ZAI_ENDPOINTS if mode is _Mode.FULL or rank is None else ZAI_ENDPOINTS[:rank]
    detecting_until = time.time() + _ZAI_DETECTION_MAX_SECONDS
    _save_zai_detection(key_hash, lambda e: {**e, "key_hash": key_hash, "detecting_until": detecting_until})
    saved: list[dict] = []

    def _settle(current: dict, winner: Optional[dict], inconclusive: bool, settle_mode: _Mode) -> dict:
        current.pop("detecting_until", None)
        if not (isinstance(current.get("base_url"), str) and current["base_url"]):
            current.pop("base_url", None)
        saved.append(_settled_entry(current, winner, inconclusive, settle_mode, key_hash, time.time(), previous))
        return saved[-1]

    def _use_interim(winner: dict) -> None:
        # A Coding Plan endpoint that answered is used at once, while a higher one is still probed.
        if winner["base_url"] in _ZAI_CODING_URLS:
            _save_zai_detection(key_hash, lambda e: {**_settle(e, winner, True, _Mode.UPGRADE),
                                                     "detecting_until": detecting_until})

    try:
        winner, inconclusive = _probe_zai_endpoints(api_key, endpoints, _ZAI_PROBE_TIMEOUT_SECONDS, _use_interim)
    except Exception as exc:  # health: allow BLE001 -- a background job: the verdict stays as it was
        logger.warning("Z.AI: endpoint detection failed (%s)", exc, exc_info=True)
        winner, inconclusive = None, True
    written = _save_zai_detection(key_hash, lambda e: _settle(e, winner, inconclusive, mode))
    entry = saved[-1] if saved else _settled_entry(previous, winner, inconclusive, mode, key_hash, time.time())
    slot = (hermes_home_key(), key_hash)
    _zai_next_job_at[slot] = entry["checked_at"] + entry["recheck_window"]
    if written:
        _zai_unsaved.pop(slot, None)
    else:
        _zai_unsaved[slot] = entry
    if entry.get("base_url") != previous.get("base_url"):
        logger.info("Z.AI: key endpoint is now %s (%s)", entry.get("label") or "none", entry.get("base_url") or "-")


def _start_zai_detection(api_key: str, key_hash: str, mode: _Mode) -> Optional[threading.Thread]:
    """Start this key's detection job unless one is running or this process's backoff holds."""
    from agent.memory_provider import spawn_context_thread
    slot = (hermes_home_key(), key_hash)
    with _zai_jobs_guard:
        job = _zai_jobs.get(slot)
        if (job is not None and job.is_alive()) or _zai_next_job_at.get(slot, 0.0) > time.time():
            return None
        # A daemon: process exit never waits on it; a job cut short leaves ``detecting_until`` to lapse.
        job = _zai_jobs[slot] = spawn_context_thread(_run_zai_detection, name="zai-endpoint-detection",
                                                     args=(api_key, key_hash, mode))
        job.start()
        return job


def detect_cached_zai_base_url(api_key: str, default_url: str) -> str:
    """The endpoint a request with *api_key* uses now: the key's cached verdict, else *default_url*.

    It never waits. When a detection is due (see ``_scheduled_mode``) it starts one in the background,
    except inside ``cached_endpoints_only()``.
    """
    key_hash = _zai_key_hash(api_key)
    entry = _zai_entry(key_hash)
    if _zai_detection_allowed.get():
        mode = _scheduled_mode(entry, default_url, time.time())
        if mode is not None:
            _start_zai_detection(api_key, key_hash, mode)
    return entry.get("base_url") or default_url


def wait_for_zai_detection(api_key: str) -> None:
    """Block until this key's running detection (if any) has saved its verdict. Only for commands
    that add a key and report where it goes, never for a request."""
    job = _zai_jobs.get((hermes_home_key(), _zai_key_hash(api_key)))
    if job is not None:
        job.join(_ZAI_DETECTION_MAX_SECONDS)


def _is_plan_error(status_code: Optional[int], error_context: Optional[dict]) -> bool:
    """An auth or plan rejection: the key is not entitled on that endpoint (not a throttle)."""
    reason = str((error_context or {}).get("reason") or "")
    return status_code in (401, 403) or (status_code in (402, 429) and reason == "1113")


# Providers whose pool rows' endpoint follows from the key.
KEY_ROUTED_PROVIDERS = frozenset({"kimi-coding", "kimi-coding-cn", "zai"})


def configured_model_base_url(provider: str, load_config: Callable[[], Optional[dict]]) -> str:
    """``model.base_url`` when ``model.provider`` is *provider* and it is not the registry default,
    else "". Runtime sends a row still at the registry default to that URL (a proxy), so key routing
    must leave such rows at the default; a saved registry default is no proxy (the model picker
    writes Moonshot's URL) and must not pin an ``sk-kimi-`` key there."""
    from hermes_cli.auth import PROVIDER_REGISTRY
    from hermes_cli.runtime_provider import _config_base_url_for_provider
    model_cfg = (load_config() or {}).get("model")
    configured = _config_base_url_for_provider(model_cfg, provider) if isinstance(model_cfg, dict) else ""
    pconfig = PROVIDER_REGISTRY.get(provider)
    return "" if pconfig and configured == pconfig.inference_base_url.rstrip("/") else configured


def _key_base_url(provider: str, api_key: str, default: str, env_url: str) -> str:
    """The bundled profile's endpoint for *api_key* (a Z.AI key: its cached verdict, see above)."""
    from hermes_cli.auth_declared_providers import resolve_provider_base_url
    return resolve_provider_base_url(provider, api_key, default, env_url, bundled_only=True)


def env_key_base_url(provider: str, api_key: str, pconfig, env_url: str, load_config: Callable[[], Optional[dict]]) -> str:
    """The base URL an env-seeded row of *provider* gets. Seeding runs inside every pool load, so it
    reads cached verdicts only. A Kimi env row (either region) left at the default is what an explicit
    ``model.base_url`` proxies, so it is not routed by key while one is configured."""
    if provider not in KEY_ROUTED_PROVIDERS or (provider != "zai" and configured_model_base_url(provider, load_config)):
        return env_url or pconfig.inference_base_url
    with cached_endpoints_only():
        return _key_base_url(provider, api_key, pconfig.inference_base_url, env_url)


def added_key_base_url(provider: str, api_key: str, default: str, env_url: str) -> str:
    """The base URL ``hermes auth add`` stores a new key with. Adding a key is no request: it waits
    for a Z.AI key's detection so the row is saved at its verdict. Other providers keep *default*."""
    if provider not in KEY_ROUTED_PROVIDERS:
        return default
    url = _key_base_url(provider, api_key, default, env_url)
    if provider != "zai" or env_url:
        return url
    wait_for_zai_detection(api_key)
    with cached_endpoints_only():
        return _key_base_url(provider, api_key, default, env_url)


def _key_routed_rows(provider: str, entries: list, load_config: Callable[[], Optional[dict]]) -> list:
    """Rows of *entries* whose stored URL is only a snapshot of key routing.

    Kimi rows written before key routing existed, or by ``hermes auth add``, keep Moonshot's URL
    forever, and ``sk-kimi-`` keys 401 there (#5908). A Z.AI row at any Z.AI endpoint follows its
    key's verdict. Any other stored URL is the user's choice and stays, and so does the default
    while ``model.base_url`` routes it.
    """
    from hermes_cli.auth import PROVIDER_REGISTRY
    pconfig = PROVIDER_REGISTRY.get(provider)
    if pconfig is None or provider not in KEY_ROUTED_PROVIDERS:
        return []
    routed = {"", pconfig.inference_base_url.rstrip("/")} | (set(_ZAI_RANK) if provider == "zai" else set())
    rows = [e for e in entries if e.access_token and str(e.base_url or "").rstrip("/") in routed]
    return [] if not rows or configured_model_base_url(provider, load_config) else rows


def _routed_base_url(provider: str, entry) -> Optional[str]:
    """*entry*'s key-routed URL, or None when its stored URL stands."""
    from hermes_cli.auth import PROVIDER_REGISTRY, provider_env_base_url
    pconfig = PROVIDER_REGISTRY[provider]
    stored = entry.base_url or pconfig.inference_base_url
    url = _key_base_url(provider, entry.access_token, stored, provider_env_base_url(pconfig))
    return url if url.rstrip("/") != stored.rstrip("/") else None


def repair_key_routed_pool_base_urls(provider: str, entries: list, load_config: Callable[[], Optional[dict]]) -> None:
    """Move key-routed pool rows to their key's endpoint on load, from cached verdicts only. A row
    that moves drops its error state: it was earned on the old endpoint."""
    from agent.credential_pool import _CLEAR_STATUS
    with cached_endpoints_only():
        for entry in _key_routed_rows(provider, entries, load_config):
            url = _routed_base_url(provider, entry)
            if url:
                entry.base_url = url
                for field, value in _CLEAR_STATUS.items():
                    setattr(entry, field, value)


def key_routed_base_url(provider: str, entry, load_config: Callable[[], Optional[dict]]) -> Optional[str]:
    """The URL a request with pool row *entry* goes to when that is not its stored one, else None.
    A Z.AI key whose detection is due starts it in the background; the request does not wait."""
    rows = _key_routed_rows(provider, [entry], load_config)
    return _routed_base_url(provider, entry) if rows else None


def report_key_routed_failure(provider: str, entry, status_code: Optional[int], error_context: Optional[dict],
                              load_config: Callable[[], Optional[dict]]) -> None:
    """A request on pool row *entry* failed. An auth or plan error on a Z.AI row at its key's verdict
    (or with no verdict yet) re-detects that key in the background, at most once per recheck window."""
    if provider != "zai" or not _is_plan_error(status_code, error_context):
        return
    if not _key_routed_rows(provider, [entry], load_config):
        return
    key_hash, now = _zai_key_hash(entry.access_token), time.time()
    cached = _zai_entry(key_hash)
    verdict = cached.get("base_url", "").rstrip("/")
    if verdict and verdict != str(entry.base_url or "").rstrip("/"):
        return  # it failed on another URL; the row moves to the verdict on its next pick
    if _zai_timestamp(cached.get("detecting_until")) > now:
        return
    if _zai_timestamp(cached.get("checked_at")) + _zai_timestamp(cached.get("recheck_window")) > now:
        return
    _start_zai_detection(entry.access_token, key_hash, _Mode.FULL)
