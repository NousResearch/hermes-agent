"""Z.AI endpoint detection, and the pool rows whose endpoint follows from their key (Kimi Code, Z.AI).

The rule: only a key's first request waits on endpoint detection, and for at most 8 s.

- **Requests** use the key's cached verdict, else the row's current URL
  (``detect_cached_zai_base_url``). When a detection is due, the request starts it in the
  background. A key with no verdict yet: the first request (and any concurrent with it) waits up to
  ``_ZAI_FIRST_VERDICT_WAIT_SECONDS`` for the verdict or an interim Coding Plan pick, so a fresh key
  starts on its endpoint. It waits the same way on another process's detection (a fresh
  ``detecting_until``), reading the verdict from auth.json, and takes the detection over if that
  hold lapses without one. That window is spent once per key per process; every later request,
  recheck and re-detection runs in the background only. A thread running an asyncio loop (the
  gateway's, ACP's) never waits: it starts the detection and uses the current URL.
- **Detection** is a background job per (profile, key hash). It is single-flight in this process
  (``_zai_jobs``) and best-effort across processes (``detecting_until`` in the cache, renewed while
  the job runs, so a killed process's hold lapses within ``_ZAI_DETECTING_HOLD_SECONDS``). It probes
  with main's per-model timeout, saves each verdict to auth.json before it wakes the waiters, and
  the next pick or pool load moves the row there. The exit hook takes at most
  ``_ZAI_EXIT_WAIT_SECONDS`` in all, auth.json lock waits included: a job with no verdict yet probes
  on until ``_ZAI_EXIT_SAVE_SECONDS`` before the end and then saves ``failed_until`` (with backoff)
  if nothing answered; any other job stops at once and drops its hold.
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

import asyncio
import contextlib
import contextvars
import enum
import functools
import hashlib
import atexit
import logging
import queue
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
# Each probe's timeout (main's).
_ZAI_PROBE_TIMEOUT_SECONDS = 8.0
# Longest one detection can run: every candidate model of an endpoint timing out in turn.
_ZAI_DETECTION_MAX_SECONDS = len(_ZAI_CODING_PROBE_MODELS) * _ZAI_PROBE_TIMEOUT_SECONDS + 2
# The one wait a key's first request may spend on its detection.
_ZAI_FIRST_VERDICT_WAIT_SECONDS = 8.0
# Another process holds off this long after a running job last renewed ``detecting_until``.
_ZAI_DETECTING_HOLD_SECONDS = 15.0
# The exit hook's whole budget: a job with no verdict yet may still run to save one.
_ZAI_EXIT_WAIT_SECONDS = 5.0
# Of that budget, the end kept for the stopped job's save (auth.json's lock waits at least 1 s).
_ZAI_EXIT_SAVE_SECONDS = 1.0
# How often a waiting job checks for exit and renews its hold.
_ZAI_POLL_SECONDS = 0.1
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
# The end of each (profile home, key hash)'s first-verdict wait (``time.time()``).
_zai_first_wait_until: dict[tuple[str, str], float] = {}
# Notified after every verdict a job saves (or keeps in-process), and when it ends.
_zai_landed = threading.Condition()
# Set by the exit hook: the ``time.monotonic()`` at which it returns.
_zai_exit_by: list[float] = []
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


class _DetectionStopped(Exception):
    """The process is exiting: the job stops before its probes end."""


def _first_ready(outcomes: list) -> Optional[tuple[Optional[dict[str, str]], bool]]:
    """``(winner, inconclusive)`` once every endpoint ranked above the best answer has ended, else
    None. Walks endpoints in PRIORITY order: completion order never lets a lower one win."""
    inconclusive = False
    for outcome in outcomes:
        if outcome is None:
            return None  # a higher-priority probe is still in flight
        winner, transient = outcome
        if winner is not None:
            return winner, inconclusive
        inconclusive = inconclusive or transient
    return None, inconclusive


def _probe_zai_endpoints(api_key: str, endpoints: list, timeout: float,
                         on_interim: Optional[Callable[[dict[str, str]], None]] = None,
                         keep_going: Optional[Callable[[], bool]] = None) -> tuple[Optional[dict[str, str]], bool]:
    """Probe *endpoints* in parallel: ``(winner, inconclusive)``. The winner is the first endpoint, in
    the given (priority) order, that answered 200; *inconclusive* means an endpoint ranked above it
    (above none, when nothing answered) ended without a verdict. While a higher-ranked probe is still
    in flight, ``on_interim`` gets each better endpoint that has answered. ``keep_going`` is asked
    while no answer arrives; False raises ``_DetectionStopped``."""
    if not endpoints:
        return None, False
    outcomes: list = [None] * len(endpoints)
    answers: queue.SimpleQueue = queue.SimpleQueue()

    def _probe(index: int, endpoint: tuple) -> None:
        try:
            outcome = _probe_single_zai_endpoint(api_key, endpoint, timeout)
        except Exception as exc:  # health: allow BLE001 -- one endpoint's failure is no verdict on the others
            logger.warning("Z.AI endpoint probe: %s failed (%s)", endpoint[0], exc, exc_info=True)
            outcome = (None, True)
        answers.put((index, outcome))

    from agent.memory_provider import spawn_context_thread
    for index, endpoint in enumerate(endpoints):
        # Daemons, not an executor: interpreter exit would join an executor's workers (a blackholed
        # endpoint held exit for its whole model walk).
        spawn_context_thread(_probe, name="zai-endpoint-probe", args=(index, endpoint)).start()
    interim: Optional[dict[str, str]] = None
    while True:
        try:
            index, outcomes[index] = answers.get(timeout=_ZAI_POLL_SECONDS)
        except queue.Empty:
            if keep_going is not None and not keep_going():
                raise _DetectionStopped() from None
            continue
        ready = _first_ready(outcomes)
        if ready is not None:
            return ready
        best = next((o[0] for o in outcomes if o is not None and o[0] is not None), None)
        if on_interim is not None and best is not None and best is not interim:
            interim = best
            on_interim(best)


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
    """This key's cache entry, or the verdict this process could not save when the file has none or
    an older one; ``base_url`` only when it is a usable string."""
    from hermes_cli.auth import _load_auth_store, _load_provider_state
    entry = dict(_zai_detections(_load_provider_state(_load_auth_store(), "zai") or {}).get(key_hash) or {})
    if not (isinstance(entry.get("base_url"), str) and entry["base_url"]):
        entry.pop("base_url", None)
    unsaved = _zai_unsaved.get((hermes_home_key(), key_hash))
    if unsaved and ("base_url" not in entry or _zai_timestamp(unsaved.get("checked_at")) > _zai_timestamp(entry.get("checked_at"))):
        return dict(unsaved)
    return entry


def _zai_timestamp(value) -> float:
    """A cached timestamp or window; a malformed one is read as unset."""
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0


def _save_zai_detection(key_hash: str, update: Callable[[dict], dict]) -> bool:
    """Replace this key's detection entry with ``update(current_entry)`` under the auth-store lock;
    False when the write failed (logged)."""
    from hermes_cli.auth import _auth_store_lock, _load_auth_store, _load_provider_state, _save_auth_store, _store_provider_state
    lock_timeout = (max(0.0, _zai_exit_by[0] - time.monotonic()),) if _zai_exit_by else ()  # exiting: the hook's end
    try:
        with _auth_store_lock(*lock_timeout):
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
        logger.warning("Z.AI: could not save endpoint detection (%s); keeping it for this process", exc,
                       exc_info=not isinstance(exc, OSError))  # a lock timeout or read-only file: one line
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


def _without_hold(entry: dict) -> dict:
    return {k: v for k, v in entry.items() if k != "detecting_until"}


class _DetectionJob:
    """One background detection of a key: probe, then save each verdict (interim and final) to the
    key's cache entry, keeping it in-process when auth.json cannot be written, and wake the waiters."""

    def __init__(self, api_key: str, key_hash: str, mode: _Mode):
        self.api_key, self.key_hash, self.mode = api_key, key_hash, mode
        self.slot = (hermes_home_key(), key_hash)
        self.previous = _zai_entry(key_hash)
        self.has_verdict = "base_url" in self.previous
        self.hold_until = 0.0

    def _renew_hold(self) -> None:
        self.hold_until = time.time() + _ZAI_DETECTING_HOLD_SECONDS
        _save_zai_detection(self.key_hash, lambda e: {**e, "key_hash": self.key_hash, "detecting_until": self.hold_until})

    def _keep_going(self) -> bool:
        if _zai_exit_by and (self.has_verdict or time.monotonic() >= _zai_exit_by[0] - _ZAI_EXIT_SAVE_SECONDS):
            return False
        if self.hold_until - time.time() < _ZAI_DETECTING_HOLD_SECONDS / 3:
            self._renew_hold()
        return True

    def _publish(self, winner: Optional[dict], inconclusive: bool, mode: _Mode, still_detecting: bool) -> dict:
        settled: list[dict] = []

        def _update(current: dict) -> dict:
            current = _without_hold(current)
            if not (isinstance(current.get("base_url"), str) and current["base_url"]):
                current.pop("base_url", None)
            settled.append(_settled_entry(current, winner, inconclusive, mode, self.key_hash, time.time(), self.previous))
            return {**settled[-1], "detecting_until": self.hold_until} if still_detecting else settled[-1]

        written = _save_zai_detection(self.key_hash, _update)
        entry = settled[-1] if settled else _settled_entry(
            _without_hold(self.previous), winner, inconclusive, mode, self.key_hash, time.time())
        if written:
            _zai_unsaved.pop(self.slot, None)
        else:
            _zai_unsaved[self.slot] = entry
        self.has_verdict = self.has_verdict or "base_url" in entry
        with _zai_landed:
            _zai_landed.notify_all()
        return entry

    def _use_interim(self, winner: dict) -> None:
        # A Coding Plan endpoint that answered is used at once, while a higher one is still probed.
        if winner["base_url"] in _ZAI_CODING_URLS:
            self._publish(winner, True, _Mode.UPGRADE, still_detecting=True)

    def run(self) -> None:
        rank = _verdict_rank(self.previous)
        endpoints = ZAI_ENDPOINTS if self.mode is _Mode.FULL or rank is None else ZAI_ENDPOINTS[:rank]
        self._renew_hold()
        try:
            winner, inconclusive = _probe_zai_endpoints(
                self.api_key, endpoints, _ZAI_PROBE_TIMEOUT_SECONDS, self._use_interim, self._keep_going)
        except _DetectionStopped:  # exiting
            if self.has_verdict:  # keep what was saved, and let the next process recheck
                _save_zai_detection(self.key_hash, _without_hold)
                return
            winner, inconclusive = None, True  # nothing answered in time: the next process backs off
        except Exception as exc:  # health: allow BLE001 -- a background job: the verdict stays as it was
            logger.warning("Z.AI: endpoint detection failed (%s)", exc, exc_info=True)
            winner, inconclusive = None, True
        entry = self._publish(winner, inconclusive, self.mode, still_detecting=False)
        _zai_next_job_at[self.slot] = entry["checked_at"] + entry["recheck_window"]
        if entry.get("base_url") != self.previous.get("base_url"):
            logger.info("Z.AI: key endpoint is now %s (%s)", entry.get("label") or "none", entry.get("base_url") or "-")


def _run_zai_detection(api_key: str, key_hash: str, mode: _Mode) -> None:
    """The background job's body (see ``_DetectionJob``); it always wakes the waiters when it ends."""
    try:
        _DetectionJob(api_key, key_hash, mode).run()
    finally:
        with _zai_landed:
            _zai_landed.notify_all()


def _finish_detections_at_exit() -> None:
    """Within ``_ZAI_EXIT_WAIT_SECONDS`` in all, a job with no verdict yet saves one or ``failed_until``;
    every other job stops at once and drops its ``detecting_until``, so the next process detects again
    rather than waiting it out."""
    _zai_exit_by.append(time.monotonic() + _ZAI_EXIT_WAIT_SECONDS)
    for job in list(_zai_jobs.values()):
        job.join(max(0.0, _zai_exit_by[0] - time.monotonic()))


@functools.cache
def _register_exit_hook() -> None:
    atexit.register(_finish_detections_at_exit)


def _start_zai_detection(api_key: str, key_hash: str, mode: _Mode) -> Optional[threading.Thread]:
    """Start this key's detection job unless one is running or this process's backoff holds."""
    from agent.memory_provider import spawn_context_thread
    slot = (hermes_home_key(), key_hash)
    with _zai_jobs_guard:
        job = _zai_jobs.get(slot)
        if (job is not None and job.is_alive()) or _zai_next_job_at.get(slot, 0.0) > time.time():
            return None
        _register_exit_hook()
        # A daemon, bounded at exit by ``_finish_detections_at_exit``.
        job = _zai_jobs[slot] = spawn_context_thread(_run_zai_detection, name="zai-endpoint-detection",
                                                     args=(api_key, key_hash, mode))
        job.start()
        return job


def _detecting(slot: tuple[str, str], entry: dict) -> bool:
    """A detection of the key is running: this process's job, or another process's fresh hold."""
    job = _zai_jobs.get(slot)
    return (job is not None and job.is_alive()) or _zai_timestamp(entry.get("detecting_until")) > time.time()


def _on_event_loop() -> bool:
    """The calling thread runs an asyncio loop (gateway, ACP): a wait here would stall every task on it."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _await_first_verdict(api_key: str, key_hash: str, default_url: str) -> dict:
    """The key's entry once a running detection (see ``_detecting``) has a verdict, waiting at most
    until the end of the one first-verdict window this process gives the key (opened by its first
    waiter). Another process's verdict is read from auth.json; when its hold lapses without one (the
    process died), this process starts the detection that is due and waits on that."""
    slot, deadline = (hermes_home_key(), key_hash), None
    give_up = time.monotonic() + _ZAI_FIRST_VERDICT_WAIT_SECONDS  # a wall clock set back cannot stretch it
    with _zai_landed:  # held from each read to the next wait: a job cannot end in between unseen
        entry = _zai_entry(key_hash)
        while "base_url" not in entry:
            if not _detecting(slot, entry):
                mode = _scheduled_mode(entry, default_url, time.time())
                if mode is None or _start_zai_detection(api_key, key_hash, mode) is None:
                    break
            if deadline is None:
                with _zai_jobs_guard:
                    deadline = _zai_first_wait_until.setdefault(slot, time.time() + _ZAI_FIRST_VERDICT_WAIT_SECONDS)
            left = min(deadline - time.time(), give_up - time.monotonic())
            if left <= 0:
                break
            _zai_landed.wait(min(left, 0.25))  # bounded: another process's save wakes no one here
            entry = _zai_entry(key_hash)
    return entry


def detect_cached_zai_base_url(api_key: str, default_url: str) -> str:
    """The endpoint a request with *api_key* uses now: the key's cached verdict, else *default_url*.

    When a detection is due (see ``_scheduled_mode``) it starts one in the background, except inside
    ``cached_endpoints_only()``. Only while the key has no verdict and no ``failed_until``, and never
    on a thread running an asyncio loop, does the request wait for the running detection, within the
    key's one first-verdict window.
    """
    key_hash = _zai_key_hash(api_key)
    entry = _zai_entry(key_hash)
    if _zai_detection_allowed.get():
        now = time.time()
        mode = _scheduled_mode(entry, default_url, now)
        if mode is not None:
            _start_zai_detection(api_key, key_hash, mode)
        if "base_url" not in entry and _zai_timestamp(entry.get("failed_until")) <= now and not _on_event_loop():
            entry = _await_first_verdict(api_key, key_hash, default_url)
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
    A Z.AI key whose detection is due starts it in the background (see ``detect_cached_zai_base_url``)."""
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
