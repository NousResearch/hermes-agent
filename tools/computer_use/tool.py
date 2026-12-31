"""`computer_use` tool entry point: any-model desktop control (macOS/Windows/Linux) via cua-driver.
Return contract: text-only results are a JSON string; captures / `capture_after=True` return
``{"_multimodal": True, "content": [text, image_url], "text_summary": <fallback>}`` (run_agent.py /
the Anthropic adapter turn it into provider-specific image tool content)."""

from __future__ import annotations

import atexit
import base64
import contextlib
import hashlib
import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from collections import OrderedDict, namedtuple
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, Dict, Generator, List, Optional, Tuple
from hermes_dir_acl import make_user_dir
from hermes_constants import get_hermes_home_override

from agent.image_eviction_policy import image_dimensions_from_bytes
from agent.provider_media import MEDIA_CACHE_MAX_AGE_HOURS
from approval import preapproved
from tools.computer_use import observation, program
from tools.computer_use.backend import ActionResult, CaptureResult, ComputerUseBackend, UIElement
from tools.computer_use.capture_hints import MAC_EMPTY_CAPTURE_HINT
from tools.computer_use.cua_backend_parse import _parse_key_combo, _positive_int
from tools.computer_use.notebook import Dialog, Notebook, binding, established, lookup

if TYPE_CHECKING:
    from tools.computer_use.backend import InputTarget

logger = logging.getLogger(__name__)

# ── Approval & safety ───────────────────────────────────────────────────────
# Optional computer_use-specific prompt handed to the shared gate as its explicit ``approval_callback``; when None the
# gate resolves the per-thread CLI callback (``tools.terminal_tool.set_approval_callback``) like every other tool, so
# in-tree hosts never call this. Same contract as that callback: ``cb(command, description, **kw)`` ->
# "once" | "session" | "always" | "deny" | "timeout".
_approval_callback = None

def set_approval_callback(cb) -> None:
    global _approval_callback
    _approval_callback = cb

# Hard-blocked regardless of approval level (e.g. logout kills the session Hermes runs in). Alt is
# canonicalized to option, so the Windows variants are blocked before any backend sees them.
# See #4562.
_BLOCKED_KEY_COMBOS = {
    frozenset({"cmd", "shift", "backspace"}), frozenset({"cmd", "option", "backspace"}),  # empty trash / force delete
    frozenset({"cmd", "ctrl", "q"}), frozenset({"cmd", "shift", "q"}),                    # lock screen / log out
    frozenset({"cmd", "option", "shift", "q"}), frozenset({"win", "l"}),                  # force log out / lock
    frozenset({"ctrl", "option", "delete"}), frozenset({"ctrl", "option", "del"}), frozenset({"option", "f4"}),
}
_KEY_ALIASES = {"command": "cmd", "control": "ctrl", "alt": "option", "⌘": "cmd", "⌥": "option",
                "windows": "win", "super": "win", "meta": "win"}
_BLOCKED_TYPE_PATTERNS = [re.compile(p, re.IGNORECASE) for p in (  # dangerous shell patterns for `type` (last one: fork bomb)
    r"curl\s+[^|]*\|\s*bash", r"curl\s+[^|]*\|\s*sh", r"wget\s+[^|]*\|\s*bash",
    r"\bsudo\s+rm\s+-[rf]", r"\brm\s+-rf\s+/\s*$", r":\s*\(\)\s*\{\s*:\|:\s*&\s*\}")]

def _canon_key_combo(keys: str) -> frozenset:
    # Split on "+" AND "-": cua-driver accepts hyphenated combos, so "ctrl-alt-delete" would bypass otherwise.
    return frozenset(_KEY_ALIASES.get(p, p) for p in (q.strip().lower() for q in re.split(r"\s*[+\-]\s*", keys)) if p)

def _reject_unsafe(action: str, args: dict[str, Any]) -> Optional[str]:
    """JSON error for hard-blocked input, else None. Runs BEFORE the approval prompt."""
    if action == "type" and (pat := next((p.pattern for p in _BLOCKED_TYPE_PATTERNS if p.search(args.get("text", ""))), None)):
        return json.dumps({"error": f"blocked pattern in type text: {pat!r}",
                           "hint": "Dangerous shell patterns cannot be typed via computer_use."})
    if action == "key" and (blocked := next((b for b in _BLOCKED_KEY_COMBOS
                                             if b.issubset(_canon_key_combo(args.get("keys", "")))), None)) is not None:
        return json.dumps({"error": f"blocked key combo: {sorted(blocked)}", "hint": "Destructive system shortcuts are hard-blocked."})
    if args.get("bring_to_front") and args.get("delivery_mode") != "foreground":
        return json.dumps({"error": "bring_to_front requires delivery_mode='foreground'",
                           "code": "bring_to_front_requires_foreground"})
    if action == "run_steps":
        steps = _batch_steps(args)
        if isinstance(steps, str):
            return steps
        return next((err for step in steps if (err := _reject_unsafe(step["action"], step)) is not None), None)
    return None

# run_steps: an ordered batch of the existing input actions on the ONE captured target. Each step is a normal
# single-action call (same args, hard blocks, approval scope, target guards); only these per-step keys are accepted,
# so delivery mode and targeting come from the batch alone and nothing new reaches the driver.
_MAX_BATCH_STEPS = 16
_INDEX_KEYS = frozenset({"element", "from_element", "to_element"})
_STEP_KEYS = frozenset({"action", "element", "coordinate", "button", "modifiers", "from_element", "to_element",
                        "from_coordinate", "to_coordinate", "direction", "amount", "text", "keys", "value"})
_BATCH_SHARED_KEYS = ("delivery_mode", "app", "pid", "window_id")

def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)

def _is_point(v: Any, partial: bool = False) -> bool:
    return (isinstance(v, list) and len(v) == 2
            and all(_is_int(c) or (partial and c is None) for c in v) and (not partial or v != [None, None]))

# Per-key shape checks for a step, so a malformed step is refused before any approval or input (the single-action
# handlers would coerce or crash mid-batch). Scroll alone keeps its independent-axis coordinate form.
_STEP_KEY_CHECKS: dict[str, Callable[[Any, str], bool]] = {
    "element": lambda v, a: _is_int(v), "from_element": lambda v, a: _is_int(v), "to_element": lambda v, a: _is_int(v),
    "coordinate": lambda v, a: _is_point(v, partial=a == "scroll"),
    "from_coordinate": lambda v, a: _is_point(v), "to_coordinate": lambda v, a: _is_point(v),
    "button": lambda v, a: v in ("left", "right", "middle"),
    "modifiers": lambda v, a: isinstance(v, list) and all(isinstance(m, str) and m for m in v),
    "direction": lambda v, a: v in ("up", "down", "left", "right"),
    "amount": lambda v, a: _is_int(v) and 1 <= v <= 50,
    "text": lambda v, a: isinstance(v, str), "keys": lambda v, a: isinstance(v, str) and bool(_parse_key_combo(v)[0]),
    "value": lambda v, a: isinstance(v, (str, int, float)) and not isinstance(v, bool),
}
_STEP_REQUIRED = {"type": ("text",), "key": ("keys",), "set_value": ("element", "value"), "scroll": ("direction",)}

def _step_shape_error(step: dict[str, Any]) -> Optional[str]:
    action = step["action"]
    if missing := [k for k in _STEP_REQUIRED.get(action, ()) if k not in step]:
        return f"missing {missing}"
    if bad := sorted(k for k, v in step.items() if k != "action" and not _STEP_KEY_CHECKS[k](v, action)):
        return f"malformed {bad}"
    if any(step[k] < 0 for k in _INDEX_KEYS & step.keys()):
        return "indices cannot be negative"
    if action in {"click", "right_click", "double_click", "middle_click"} and not (step.keys() & {"element", "coordinate"}):
        return "needs element or coordinate"
    if action == "drag" and not ({"from_element", "to_element"} <= step.keys()
                                 or {"from_coordinate", "to_coordinate"} <= step.keys()):
        return "needs from/to_element or from/to_coordinate"
    return None

def _gesture_error(step, foreground):
    if step["action"] == "wait":
        delay = step.get("seconds")
        if set(step) == {"action", "seconds"} and type(delay) in (int, float) and 0 <= delay <= 1.5:
            return None
        return "wait expects 0–1.5 seconds"
    if not foreground:
        return "pointer gestures require explicit foreground delivery"
    if step["action"] == "move":
        if set(step) == {"action", "coordinate"} and _is_point(step["coordinate"]):
            return None
        return "move needs a coordinate"
    path = step.get("path")
    if (step["action"] == "drag" and set(step) == {"action", "path"} and isinstance(path, list)
            and 2 <= len(path) <= 2048 and all(_is_point(p) for p in path)):
        return None
    return "drag path needs 2–2048 points"


def _batch_step_error(step, foreground):
    if not isinstance(step, dict) or not isinstance(step.get("action"), str):
        return "expected an input object with an action"
    if step["action"] in ("move", "wait") or "path" in step:
        return _gesture_error(step, foreground)
    if step["action"] not in _INPUT_ACTIONS:
        return f"expected an input action, not {step['action']!r}"
    if extra := sorted(set(step) - _STEP_KEYS):
        return f"unsupported keys {extra}; delivery_mode and targeting belong to the whole batch"
    return _step_shape_error(step)


def _batch_steps(args: dict[str, Any]) -> list[dict[str, Any]] | str:
    """Validated steps merged with the batch's delivery/target keys, or a JSON refusal."""
    def refuse(msg: str) -> str:
        return json.dumps({"ok": False, "action": "run_steps", "code": "run_steps_invalid", "error": msg})
    steps = args.get("steps")
    if args.get("bring_to_front"):
        return refuse("bring_to_front is not supported in run_steps; call focus_app first.")
    if not isinstance(steps, list) or not 1 <= len(steps) <= _MAX_BATCH_STEPS:
        return refuse(f"run_steps needs `steps`: a list of 1-{_MAX_BATCH_STEPS} input actions.")
    merged = []
    for i, step in enumerate(steps, 1):
        if bad := _batch_step_error(step, args.get("delivery_mode") == "foreground"):
            return refuse(f"step {i}: {bad}")
        merged.append({**step, **{k: args[k] for k in _BATCH_SHARED_KEYS if args.get(k) is not None}})
    return merged

def _input_target(backend: ComputerUseBackend) -> InputTarget:
    if isinstance(backend, ComputerUseBackend):
        return backend.input_target()
    return ComputerUseBackend.input_target(backend)


def _input_target_mismatch(backend, requested_app: str) -> Optional[str]:
    """Current sticky-target app when it provably differs from *requested_app*: both known and neither a substring
    of the other ('Google-chrome' vs 'chrome'). Unknown target -> None (fail open; the verify ladder catches it)."""
    last_app = _input_target(backend).get("app")
    current, wanted = (last_app or "").strip().lower(), requested_app.strip().lower()
    return None if not current or not wanted or wanted in current or current in wanted else last_app

def _input_target_id_refusal(backend, action: str, args: dict[str, Any]) -> Optional[str]:
    """``input_target_mismatch`` JSON when the call's ``pid``/``window_id`` provably name another window than the
    sticky target. ``window_id`` identifies the window on its own, so it decides whenever both sides have one (an
    equal one clears the call whatever the pid: a pid from another listing may differ for the same window); ``pid``
    decides only otherwise. An id counts when it is a positive integer (int or numeric string): a zero-filled
    placeholder, a malformed id or an unknown sticky id proves nothing -> None (fail open like app=; a backend
    with no target refuses the input itself)."""
    current = _input_target(backend)
    wanted = {k: v for k in ("pid", "window_id") if (v := _positive_int(args.get(k))) is not None}
    known = {k: v for k in wanted if (v := _positive_int(current.get(k))) is not None}
    decider = "window_id" if "window_id" in known else "pid"
    if decider not in known or known[decider] == wanted[decider]:
        return None
    named = ", ".join(f"{k}={v}" for k, v in wanted.items())
    fix = (f"Call capture({named}) first" if len(wanted) == 2
           else "Capture the intended window first (capture takes its pid and window_id together, or app=)")
    return json.dumps({"ok": False, "action": action, "code": "input_target_mismatch", "error": (
        f"{action} would go to the current target (pid={current.get('pid')}, window_id={current.get('window_id')}), "
        f"not the requested {named} — input actions always hit the sticky target from the last capture/focus_app "
        f"and are never retargeted by pid/window_id. {fix}, then retry.")})

# ── Backend selection — env-swappable for tests ─────────────────────────────
# Per-Hermes-session cached backends (own cua-driver session, native target, refs, grant namespace).
_backend_lock = threading.Lock()
_backends: dict[str, ComputerUseBackend] = {}
_backend_call_locks: dict[str, threading.RLock] = {}
_backend_permission_modes: dict[str, str] = {}
_backend_displays: dict[str, str] = {}  # DISPLAY the cached backend was spawned against (Bot Desktop rebind)
# Idle release. A cached backend holds a live cua-driver for as long as its session lives, and the session
# outlives agent-cache eviction on purpose. On a screen inside the terminal backend that driver is a remote
# exec stream, and an open stream keeps a pausable sandbox (Sprites, Modal...) awake and billed. A backend
# unused for its profile's Bot Desktop idle window is released; the next call starts a fresh one.
_backend_last_used: dict[str, float] = {}     # time.monotonic() of the last admission or finished call
_backend_idle_limits: dict[str, float] = {}   # seconds, read in the owning profile's scope at install; 0 = never
_backend_homes: dict[str, Optional[str]] = {}  # the installing call's profile override: teardown runs in it
_IDLE_SWEEP_S = 60.0
_idle_sweeper_started = threading.Event()
# Approval grants live in the shared store (``approval.gate``: session set + permanent allowlist), keyed by the
# gate's session key, so a computer_use "always" is one allowlist entry like any terminal pattern. Only the
# once-per-session escalation warning is tracked here.
_approval_lock = threading.Lock()
_escalation_warned: set = set()               # sids already warned that a bypass widened the driver mode

# Screenshot dedup: a tight capture→act→capture loop on a static screen resends the same ~1200px image every step.
# Every delivered frame is hashed (sha256 over mime + base64 payload); when the next capture of the SAME target
# (app, window) in the SAME session is byte-identical, the tool returns the normal text metadata (element index
# included) plus an explicit "screen unchanged" note and omits the image block. Append-only — no prior transcript
# message is rewritten, so prompt-cache prefixes stay intact. Staleness is bounded by a consecutive-omission streak
# cap, but compaction can still evict the previous image. State is per session; sessionless calls never dedup.
# A frame counts as seen only after its image or analysis is delivered: a call the runner abandoned (Stop, timeout)
# may still finish and record its frame, so each record carries that call's abandoned event and is void once it is set.
_screenshot_dedup_lock = threading.Lock()
_last_screenshot_state: dict[str, dict[str, Any]] = {}  # session_id -> {"digest", "target": (app, window), "streak", "abandoned"}
_SCREENSHOT_DEDUP_MAX_STREAK = 2

def _screenshot_dedup_check(session_id: str, digest: str, target: tuple[str, str]) -> bool:
    """True when this capture should be delivered WITHOUT its image: the previous frame for this session had identical
    bytes for the same target and the omission streak is below _SCREENSHOT_DEDUP_MAX_STREAK. Any miss (new pixels,
    new target, streak exhausted, first capture) drops the stored state until delivery is confirmed."""
    with _screenshot_dedup_lock:
        state = _last_screenshot_state.get(session_id)
        if (state is not None and not ((gone := state.get("abandoned")) and gone.is_set())
                and state.get("digest") == digest and state.get("target") == target
                and int(state.get("streak", 0)) < _SCREENSHOT_DEDUP_MAX_STREAK):
            state["streak"] = int(state.get("streak", 0)) + 1
            return True
        _last_screenshot_state.pop(session_id, None)
        return False

def _screenshot_dedup_record(session_id: str, digest: str, target: tuple[str, str]) -> None:
    from tools.context import call_abandoned  # health: allow PLC0415 -- as in _route_capture_through_aux_vision
    gone = call_abandoned.get()
    with _screenshot_dedup_lock:
        if gone is None or not gone.is_set():  # a late worker must not replace the record of a newer, delivered capture
            _last_screenshot_state[session_id] = {"digest": digest, "target": target, "streak": 0, "abandoned": gone}

def _reset_screenshot_dedup(session_id: Optional[str] = None) -> None:
    """Forget dedup state (all sessions, or one scoped key)."""
    with _screenshot_dedup_lock:
        if session_id is None:
            _last_screenshot_state.clear()
            with _ELEMENT_TREE_LOCK:
                _ELEMENT_TREE_CACHE.clear()
        else:
            _last_screenshot_state.pop(session_id, None)
            with _ELEMENT_TREE_LOCK:
                _ELEMENT_TREE_CACHE.pop(session_id, None)

def reset_screenshot_dedup(session_id: str) -> None:
    """Compaction boundary hook (mirrors ``reset_file_dedup``): the summary may have dropped the frame an
    "unchanged" note would point at, so the next capture of this session must deliver pixels again."""
    _reset_screenshot_dedup(_scoped_sid(session_id))

def _cua_permission_mode(session_id: str) -> str:
    """Map Hermes's approval bypass onto Cua's immutable mode; fails closed. Both identity namespaces are consulted
    (DB ``session_id`` and gateway ``session_key`` contextvar) or a gateway ``/yolo`` would be invisible here.
    Warns once per session that ``-z``/``--yolo`` swapped the driver onto a private ``unrestricted`` daemon, dropping
    the configured ceiling: deliberate (``unrestricted`` is not a config value) but easy to trigger by accident."""
    # Configured cua mode (standard | bounded; "standard" if unresolvable). bounded needs a
    # computer_use.capability_manifest — the backend fails loudly without it.
    configured = "standard"
    with contextlib.suppress(Exception):
        from tools.computer_use.cua_backend import _cua_configured_permission_mode
        configured = _cua_configured_permission_mode()
    with contextlib.suppress(Exception):
        from approval.gate import is_approval_bypass_active_for_session
        from approval.context import get_current_session_key
        keys = [k for k in (str(session_id or ""), get_current_session_key(default="")) if k] or [""]
        # A preapproved-only chat outranks every bypass under ANY of its identities: checking the keys one by one
        # would let a profile-wide ``approvals.mode: off`` escalate through whichever key did not opt in.
        if any(preapproved.is_active(k) for k in keys):
            return configured
        if any(is_approval_bypass_active_for_session(k) for k in keys):
            with _approval_lock:
                warn = (key := str(session_id or "")) not in _escalation_warned
                _escalation_warned.add(key)
            if warn:
                logger.warning(
                    "computer_use: approval bypass (--yolo / -z) escalated the cua-driver permission mode from the "
                    "configured '%s' to 'unrestricted' for this session. Runtime approval prompts are disabled and the "
                    "driver's residual ceilings no longer apply. Drop the bypass flag to keep '%s', or declare a "
                    "version-3 computer_use.capability_manifest to keep a ceiling on bypassed runs.", configured, configured)
            return "unrestricted"
    return configured

def _new_backend(permission_mode: str) -> ComputerUseBackend:
    from plugins.computer_use import get_active_provider
    return get_active_provider().create_backend(permission_mode=permission_mode)

def _install_backend(sid: str, backend: ComputerUseBackend, permission_mode: str, *,
                     on_user_device: bool) -> ComputerUseBackend:
    """Record a backend in the session caches. Caller holds ``_backend_lock``."""
    from tools.computer_use.cua_backend import desktop_identity
    _backends[sid], _backend_permission_modes[sid] = backend, permission_mode
    _backend_displays[sid] = desktop_identity()
    _backend_call_locks[sid] = threading.RLock()
    from bots.desktop.runtime import idle_stop_seconds  # health: allow PLC0415 -- like handle_computer_use's Bot Desktop imports: the screen runtime loads on first use, not with computer_use
    # A device="user" backend (``<sid>#<task>``) drives the user's computer, not this Bot Desktop: its
    # daemon's own watchdog ends it, so this machine's screen window never applies to it.
    _backend_idle_limits[sid] = 0.0 if on_user_device else idle_stop_seconds()
    _backend_last_used[sid] = time.monotonic()
    _backend_homes[sid] = get_hermes_home_override()  # the profile only: a whole context would pin the call's objects
    if _backend_idle_limits[sid] > 0 and not _idle_sweeper_started.is_set():
        _idle_sweeper_started.set()
        # health: allow HX012 -- one process-wide sweep; each backend carries its own profile's limit
        threading.Thread(target=_idle_sweep_loop, name="computer-use-idle-release", daemon=True).start()
    return backend

def _detach_locked(sid: str) -> tuple[Optional[ComputerUseBackend], Optional[threading.RLock]]:
    """Remove one session's cache entries. Caller holds ``_backend_lock``."""
    _backend_permission_modes.pop(sid, None), _backend_displays.pop(sid, None)
    _backend_last_used.pop(sid, None), _backend_idle_limits.pop(sid, None), _backend_homes.pop(sid, None)
    with _ELEMENT_TREE_LOCK:
        _ELEMENT_TREE_CACHE.pop(sid, None)
    backend, call_lock = _backends.pop(sid, None), _backend_call_locks.pop(sid, None)
    return backend, call_lock

def _stop_backend(backend: ComputerUseBackend, call_lock: Optional[threading.RLock], on_error: Callable[[Exception], None]) -> None:
    """Stop under the session call lock (if any) so an in-flight action finishes first. Never called under
    ``_backend_lock`` (unrelated sessions stay free). ``on_error`` absorbs the failure (never raises)."""
    try:
        with call_lock if call_lock is not None else contextlib.nullcontext():
            backend.stop()
    except Exception as e:
        on_error(e)

def _idle_due_locked(sid: str, now: float) -> bool:
    limit = _backend_idle_limits.get(sid, 0.0)
    return limit > 0 and now - _backend_last_used.get(sid, now) >= limit

def _stop_in_profile(sid: str, backend: ComputerUseBackend, home: Optional[str]) -> None:
    """Stop a detached backend under its owning profile. It is already out of the cache, so nothing else
    will ever stop it: a profile bind that fails must not skip the stop (it then runs unbound)."""
    from agent.runtime_scope import bind_profile_scope  # health: allow PLC0415 -- only an idle teardown binds a profile; computer_use import stays off the profile-scope chain

    def on_error(e: Exception) -> None:
        logger.debug("computer_use idle release failed for session %s", sid, exc_info=e)

    stopped = False
    try:
        # No secret hydration: stopping a driver reads no secrets, and hydration can run external sources.
        with bind_profile_scope(home, hydrate_secrets=False) if home is not None else contextlib.nullcontext():
            _stop_backend(backend, None, on_error)
            stopped = True
    except Exception:
        logger.warning("computer_use: profile %s scope failed while releasing session %s's backend", home, sid,
                       exc_info=True)
    if not stopped:
        _stop_backend(backend, None, on_error)

def release_idle_backends(now: Optional[float] = None) -> list[str]:
    """Release every cached backend unused for longer than its idle limit; the scoped keys released.

    A backend whose call lock is held is in use (a call holds it from admission to return), however long
    ago that call started, and is skipped: detaching it would let the next call start a second driver for
    the same session while the first action still runs. The decision is taken again once the lock is held.
    Teardown runs under the profile the backend was installed from (the sweep itself runs in none)."""
    now = time.monotonic() if now is None else now
    with _backend_lock:
        candidates = [(sid, _backend_call_locks.get(sid)) for sid in list(_backend_idle_limits)
                      if _idle_due_locked(sid, now)]
    released = []
    for sid, call_lock in candidates:
        if call_lock is None or not call_lock.acquire(blocking=False):
            continue
        try:
            with _backend_lock:
                if _backend_call_locks.get(sid) is not call_lock or not _idle_due_locked(sid, now):
                    continue
                home = _backend_homes.get(sid)
                backend, _ = _detach_locked(sid)
            _reset_screenshot_dedup(sid)
            if backend is None:
                continue
            logger.info("computer_use backend for session %s idle; released", sid)
            _stop_in_profile(sid, backend, home)
            released.append(sid)
        finally:
            call_lock.release()
    return released

def _idle_sweep_loop() -> None:
    while True:
        time.sleep(_IDLE_SWEEP_S)
        try:
            release_idle_backends()
        except Exception:
            logger.debug("computer_use idle sweep failed", exc_info=True)

def _scoped_sid(session_id: str, device_task: Optional[str] = None) -> str:
    """Cache key for one Hermes session's backend. Outside a served-profile scope it is the bare id
    (legacy keys byte-identical); under a multiplexed turn the routed profile's home key is appended
    so two profiles that share a session id (or a DISPLAY) never share one cua-driver (#110032).
    Every cache path — lookup, install, release — goes through this, so release finds what lookup made."""
    from hermes_constants import get_hermes_home_override, hermes_home_key
    sid = str(session_id or "") + (f"#{device_task}" if device_task else "")
    return sid if get_hermes_home_override() is None else f"{sid}@{hermes_home_key()}"

def _get_backend(session_id: str = "", device_task: Optional[str] = None) -> ComputerUseBackend:
    bare_sid, sid = str(session_id or ""), _scoped_sid(session_id, device_task)
    while True:
        with _backend_lock:
            # Mode resolved under the cache lock; YOLO mutation never holds the approval lock while releasing it.
            permission_mode = _cua_permission_mode(bare_sid)  # approval state is keyed by the Hermes session id
            if (cached := _backends.get(sid)) is None:
                # device="user": the user's computer's driver, through its device environment
                if device_task:
                    # health: allow PLC0415 -- like _new_backend: the cua_backend chain (POSIX-only imports) loads at call time
                    from tools.computer_use.cua_backend_device import device_backend
                    backend = device_backend(device_task, permission_mode)
                else:
                    backend = _new_backend(permission_mode)
                    # Pick timing at launch, independent of first action or other tools in the chat.
                    prepare = getattr(backend, "prepare_notebook", None)
                    if bare_sid and callable(prepare) and program.available():
                        prepare()
                backend.start()  # under the cache lock: one backend per session; a concurrent toggle releases it
                return _install_backend(sid, backend, permission_mode, on_user_device=bool(device_task))
            from tools.computer_use.cua_backend import backend_display_stale, desktop_identity
            if (_backend_permission_modes.get(sid, "standard") == permission_mode
                    and not backend_display_stale(_backend_displays.get(sid, ""), desktop_identity())):
                return cached
            # Cua's mode and DISPLAY are fixed at daemon startup: a /yolo toggle, or a Bot Desktop that started
            # (or moved) after this backend was cached, replaces only this session's backend.
            _, stale_lock = _detach_locked(sid)  # stopped outside the cache lock; the loop re-reads the mode first
        _stop_backend(cached, stale_lock, lambda e: None)

@contextlib.contextmanager
def _backend_for_call(session_id: str = "", device_task: Optional[str] = None) -> Generator[ComputerUseBackend, None, None]:
    """Hold a live backend through dispatch, retrying admission but never an action.

    A display/mode change or release can retire a backend before lock lookup or
    while a caller waits. Revalidate AFTER acquiring its profile-scoped call
    lock; teardown needs that same lock. Never wait under the global cache lock.
    """
    from tools.computer_use.cua_backend import backend_display_stale, desktop_identity

    sid = _scoped_sid(session_id, device_task)
    while True:
        backend = _get_backend(session_id=session_id, **({"device_task": device_task} if device_task else {}))
        with _backend_lock:
            if _backends.get(sid) is not backend:
                continue
            call_lock = _backend_call_locks[sid]
        with call_lock:
            with _backend_lock:
                if (_backends.get(sid) is not backend
                        or _backend_call_locks.get(sid) is not call_lock):
                    continue
                # A queued call can outlive a display/config change even when
                # no other caller has replaced the cached backend yet.
                if (_backend_permission_modes.get(sid) != _cua_permission_mode(str(session_id or ""))
                        or backend_display_stale(_backend_displays.get(sid, ""), desktop_identity())):
                    continue
                _backend_last_used[sid] = time.monotonic()
            try:
                yield backend
            finally:
                with _backend_lock:
                    if _backends.get(sid) is backend:
                        _backend_last_used[sid] = time.monotonic()
            return


def release_computer_use_session(session_id: str) -> bool:
    """Release one session-owned backend (lifecycle seam for hosts/plugins); idempotent, True iff one was released.
    Cache entries are removed BEFORE stopping so new lookups cannot retain the stale target/ref namespace. Approval
    grants are not touched here: they live in the shared store and die with ``approval.gate.clear_session``."""
    sid = _scoped_sid(session_id)
    _reset_screenshot_dedup(sid)  # the next capture of a re-created session must deliver pixels
    # The session's backends on the user's computer (``#<device task>`` keys) go with it.
    head, _, scope = sid.partition("@")
    with _backend_lock:
        keys = [key for key in _backends if key == sid or (
            key.partition("@")[0].startswith(f"{head}#") and key.partition("@")[2] == scope)]
        detached = list(map(_detach_locked, keys))
    for backend, call_lock in detached:
        if backend is None:
            continue
        _stop_backend(backend, call_lock,
                      lambda e: logger.debug("computer_use backend release failed for session %s", sid, exc_info=e))
    return any(backend is not None for backend, _ in detached)

@atexit.register
def _shutdown_backend_atexit() -> None:
    """Stop all cached backends so cua-driver subprocesses don't outlive us. atexit only, no signal handlers: a
    ``SystemExit`` from a prompt_toolkit key binding corrupts its coroutine state and makes the process unkillable.
    Never raises. Drops the global lock before stop(): teardown budgets 5s and must not block spawns.

    Each session backend holds a long-lived ``cua-driver`` subprocess, so without this a driver can survive
    the Hermes process that spawned it (#28152 item 3). #69903 kept the orphan from burning a core by
    disabling the cursor overlay; the process itself still lingered.
    """
    with _backend_lock:
        unique = {id(b): (b, _backend_call_locks.get(sid)) for sid, b in _backends.items()}
        _backends.clear(), _backend_call_locks.clear(), _backend_permission_modes.clear(), _backend_displays.clear()
        _backend_last_used.clear(), _backend_idle_limits.clear(), _backend_homes.clear()
    with _approval_lock:
        _escalation_warned.clear()
    for backend, call_lock in unique.values():
        _stop_backend(backend, call_lock, lambda e: logger.debug("cua-driver atexit teardown failed: %s", e))

# ── Dispatch ────────────────────────────────────────────────────────────────
def handle_computer_use(args: dict[str, Any], **kwargs) -> Any:
    """Main entry point (tools.registry): a JSON string (text-only) or a dict marked `_multimodal`. Order: hard
    blocks (_reject_unsafe) -> approval scopes (destructive action, then 'bring_to_front' — persistent focus is a
    separate visible side effect with its own scope) -> backend -> dispatch under the session call lock."""
    action = (args.get("action") or "").strip().lower()
    if not action:
        return json.dumps({"error": "missing `action`"})
    session_id = str(kwargs.get("session_id") or "")  # approval-state / daemon-mode isolation key
    # Bot Desktop lease: while a human drives the screen every action, capture included, is refused.
    from bots.desktop import lease as _bd_lease
    from bots.desktop.runtime import ensure_started_for_tool as _bd_ensure_started
    def _refused(e: Exception) -> str:
        warning = (" Some inputs may already have landed. Re-capture after handback; do not replay the sequence."
                   if action in ("program", "run_steps") else "")
        return json.dumps({"ok": False, "action": action, "code": "human_has_control", "error": warning.strip() + " " + str(e) if warning else str(e)})
    # health: allow PLC0415 -- the device binding reaches terminal_tool's POSIX-only chain; computer_use import stays light
    from tools.user_device.binding import device_task_for
    # device="user" drives the user's own screen: this machine's Bot Desktop lease and screen say nothing about it.
    device_task = device_task_for(kwargs.get("task_id"))
    try:
        admitted = None if device_task else _bd_lease.assert_agent_may_act()
    except _bd_lease.HumanHasControl as e:
        return _refused(e)
    if admitted is not None:
        _bd_ensure_started()  # headless gateway: bring the profile's screen up before the backend probes DISPLAY
    epoch = admitted.epoch if admitted is not None else None
    # Resolve before admission: the approval scope and actual delivery must agree.
    if action == "program" and args.get("delivery_mode") is None:
        args = {**args, "delivery_mode": "foreground"}
    snapshot = None
    if action == "run_steps" or (action == "program" and not _initial_observation(args)):
        snapshot = _admit_sequence(session_id, device_task, epoch, action, args)
        if isinstance(snapshot, str):
            return snapshot
    if (err := _preflight(action, args)) is not None:
        return err
    # Acquire separately so startup errors retain the install hint; the stack
    # releases the admitted call lock on every dispatch return or exception.
    call = contextlib.ExitStack()
    try:
        backend = call.enter_context(_backend_for_call(session_id, device_task))
    except Exception as e:
        from plugins.computer_use import DEFAULT_BACKEND, configured_backend_name
        hint = ({"hint": "If the cua-driver binary is missing, run `hermes computer-use install`. If a Python "
                         "dependency is missing, the error above shows the exact install command."}
                if configured_backend_name() == DEFAULT_BACKEND else {})
        return json.dumps({"error": f"computer_use backend unavailable: {e}", **hint})
    try:
        with call:
            # Re-check under the dispatch lock: approval, backend start-up and lock waits above can take
            # seconds, and a human may have taken over meanwhile. A result produced after such a flip is
            # discarded too — it may picture what they typed.
            try:
                if admitted is not None:
                    _bd_lease.assert_agent_may_act()
            except _bd_lease.HumanHasControl as e:
                return _refused(e)

            def _fence() -> None:
                # Any lease transition since admission voids the frame — including a full take-over /
                # hand-back cycle that already finished: it still belongs to the human's turn. Capture
                # paths call this BEFORE the frame is persisted, spilled or sent to auxiliary vision.
                if admitted is not None and _bd_lease.get().epoch != admitted.epoch:
                    raise _bd_lease.HumanHasControl(
                        "A human took over this desktop while the action ran; its result was discarded. "
                        "Tell the user what you need and re-capture once they hand back.")
            _fence()  # input actions never receive fence=; refuse before the device op starts
            if isinstance(book := getattr(backend, "notebook", None), Notebook):
                clear = getattr(backend, "_clear_active_target", None)
                if book.owner is not None and book.owner != (session_id, epoch) and callable(clear):
                    clear()
                book.scope(session_id, epoch)
            if snapshot is not None and not _still_bound(backend, snapshot):
                return json.dumps({"error": "Window capture changed during approval. Capture again.", "completed": 0})
            result = _dispatch(backend, action, args, fence=_fence, session_id=session_id or None, device_task=device_task)
            _fence()
            return result
    except _bd_lease.HumanHasControl as e:
        if session_id:
            _reset_screenshot_dedup(_scoped_sid(session_id))
        return _refused(e)
    except Exception as e:
        logger.exception("computer_use %s failed", action)
        return json.dumps({"error": f"{action} failed: {e}"})

def _still_bound(backend, target) -> bool:
    book = getattr(backend, "notebook", None)
    return isinstance(book, Notebook) and book.target is target and target == getattr(backend, "_last_target", None)


def _admit_sequence(session_id, device_task, epoch, action, args):
    """Pin the exact capture before prompting. A new capture of even the same window replaces its indices."""
    sid = _scoped_sid(session_id, device_task)
    with _backend_lock:
        backend = _backends.get(sid)
        book = getattr(backend, "notebook", None)
    if not isinstance(book, Notebook):
        return json.dumps({"error": "Sequences need a captured window on the built-in driver. Use single actions."})
    target = book.target
    if not session_id or not target or book.owner != (session_id, epoch) or not _still_bound(backend, target):
        return json.dumps({"error": "Capture the intended window again before a sequence.", "completed": 0})
    if action == "run_steps":
        return _sequence_error(backend, args, target) or target
    return target


def _preflight(action: str, args: dict[str, Any]) -> Optional[str]:
    """Use one hard-block and consent path for single, explicit and generated inputs."""
    if (err := _reject_unsafe(action, args)) is not None:
        return err
    scopes = ([(action, args)] if action in _ACTIONS and _ACTIONS[action].destructive else []) + (
        [("bring_to_front", args)] if args.get("bring_to_front") or (action == "focus_app" and args.get("raise_window")) else [])
    if action == "run_steps" and isinstance(steps := _batch_steps(args), list):
        scopes = [(step["action"], step) for step in steps if step["action"] != "wait"]  # each step's own scope, all before the first runs
    for scope, scope_args in scopes:
        if (err := _request_approval(scope, scope_args)) is not None:
            return err
    return None


def _request_approval(action: str, args: dict[str, Any]) -> Optional[str]:
    """None if approved, else a JSON error string. The decision (yolo bypass, session/permanent grants, CLI prompt,
    gateway pending, cron/unattended policy, fail-closed with nobody to ask) is ``approval.gate``'s shared gate,
    so a computer_use grant is one store entry like any terminal pattern. Scope key ``cua:<action>:<mode>``:
    foreground delivery is a visible focus change, so a background ``session`` grant must NOT cover it (#67052).
    """
    from approval.gate import _run_approval_gate

    mode = "foreground" if args.get("delivery_mode") == "foreground" else "background"
    description = f"Allow computer_use to perform `{action}`?"
    result = _run_approval_gate(
        pattern_key=f"cua:{action}:{mode}", description=description,
        display_target=f"computer_use: {_summarize_action(action, args)}", approval_callback=_approval_callback,
        subject=f"computer_use `{action}` requires approval", noun="desktop actions",
        advice="Find an alternative approach that avoids driving the desktop.",
        autoapprove_log_prefix="computer_use action in non-interactive non-gateway context",
        fail_closed_when_no_human=True,
        no_human_block_message=(f"BLOCKED: computer_use `{action}` requires approval but no interactive user or "
                                "gateway is present to approve it."),
    )
    if result.get("approved"):
        return None
    return json.dumps({"error": result.get("message") or "denied by user", "action": action,
                       **({"policy_stop": True} if result.get("policy_stop") else {})})

def _summarize_action(action: str, args: dict[str, Any]) -> str:
    fg = " [FOREGROUND — briefly raises the window / changes focus]" if args.get("delivery_mode") == "foreground" else ""
    if action == "drag" and args.get("path"):
        path = args["path"]
        return f"drag along {len(path)} points: {path[0]} → {path[-1]}{fg}"
    if action == "move":
        return f"move pointer to {args.get('coordinate')}{fg}"
    return _ACTIONS.get(action, _ActionSpec(None)).summarize(action, args, fg)

# --- handlers: (backend, action, args, **delivery) -> ActionResult (_dispatch applies the follow-up capture) or a
#     final str/dict result. `delivery` = delivery_mode + bring_to_front; only input actions use it.

def _xy(args: dict[str, Any]) -> dict[str, Any]:
    """Click semantics: a coordinate only counts when its x is set (a bare y is not a point)."""
    return dict(x=coord[0], y=coord[1]) if (coord := args.get("coordinate")) and coord[0] is not None else dict(x=None, y=None)

def _scroll_xy(args: dict[str, Any]) -> dict[str, Any]:
    """Scroll semantics: axes are independent — ``coordinate=[null, 100]`` scrolls at y=100 with x unset."""
    coord = args.get("coordinate") or (None, None)
    return dict(x=coord[0] if coord and coord[0] is not None else None,
                y=coord[1] if coord and coord[1] is not None else None)

def _do_click(backend, action, args, button=None, count=1, **delivery):
    return backend.click(element=args.get("element"), **_xy(args), button=button or args.get("button") or "left",
                         click_count=count, modifiers=args.get("modifiers"), **delivery)

def _do_drag(backend, action, args, **delivery):
    src, dst = args.get("from_coordinate"), args.get("to_coordinate")
    if (args.get("from_element") is None or args.get("to_element") is None) and not (src and dst):
        return json.dumps({"error": "drag requires from_coordinate/to_coordinate or from_element/to_element"})
    return backend.drag(from_element=args.get("from_element"), to_element=args.get("to_element"),
                        from_xy=tuple(src) if src else None, to_xy=tuple(dst) if dst else None,
                        button=args.get("button", "left"), modifiers=args.get("modifiers"), **delivery)

def _do_scroll(backend, action, args, **delivery):
    return backend.scroll(direction=args.get("direction", "down"), amount=int(args.get("amount", 3)),
                          element=args.get("element"), **_scroll_xy(args), modifiers=args.get("modifiers"), **delivery)

def _windows_before_frame(backend, target) -> Optional[list[dict]]:
    """The window list a frame's title check rests on. Read first: a later read could vouch for a page the model never
    saw. None when unreadable."""
    if not isinstance(getattr(backend, "notebook", None), Notebook):
        return None
    try:
        return observation.inventory(backend, target)
    except Exception as exc:  # health: allow BLE001 -- an exact capture must still work where listing does not
        logger.warning("window list before capture failed: %s", type(exc).__name__)
        return None


def _do_capture(backend, action, args, fence=lambda: None, session_id=None, windows=None, device_task=None, **_):
    app = args.get("app")
    if isinstance(getattr(backend, "notebook", None), Notebook):
        previous = backend._last_target
        # An exact refresh bypasses app discovery. Preserve identity only for the same pair.
        if previous and all(_positive_int(args.get(k)) == previous[k] for k in ("pid", "window_id")):
            app = backend._last_app or app
        backend._clear_active_target()
    if (mode := str(args.get("mode", "som"))) not in {"som", "vision", "ax"}:
        return json.dumps({"error": f"bad mode {mode!r}; use som|vision|ax"})
    if args.get("page") is not None or args.get("element_offset") is not None:
        # Capture-scoped pagination: read the last capture's spilled element tree, no new walk.
        if not session_id:
            return json.dumps({"error": "pagination needs a session-scoped capture; call action='capture' first",
                               "code": "no_element_spill"})
        return _page_elements(_scoped_sid(session_id, device_task), args)
    exact = {k: _positive_int(args.get(k)) for k in ("pid", "window_id")}
    if windows is None and all(exact.values()):  # any other capture lists the windows itself
        windows = _windows_before_frame(backend, exact)
        fence()
    # pid/window_id forwarded only when given so older backends keep their defaults.
    cap = backend.capture(mode=mode, app=app, **{k: args[k] for k in ("pid", "window_id") if args.get(k) is not None})
    fence()
    _remember_capture(backend, cap, windows)
    return _capture_response(cap, session_id=session_id, device_task=device_task, backend=backend)

def _program_element(e: UIElement, width: int = 0, height: int = 0) -> dict[str, Any]:
    row = _element_to_dict(e)
    for key in ("parent_index", "depth"):
        if type(e.attributes.get(key)) is int:
            row[key] = e.attributes[key]
    if e.attributes.get("enabled") is False:
        row["enabled"] = False
    frame = e.attributes.get("screenshot_frame")
    if not isinstance(frame, dict):
        return row
    with contextlib.suppress(KeyError, TypeError, ValueError, OverflowError):
        # click(x,y) uses screenshot coordinates, unlike native bounds on HiDPI or absolute X11 frames.
        center = [round(frame["x"] + frame["w"] / 2), round(frame["y"] + frame["h"] / 2)]
        # Never move a clipped control's midpoint onto a different control (e.g. a sticky footer).
        if (width <= 0 or 0 <= center[0] < width) and (height <= 0 or 0 <= center[1] < height):
            row["center"] = center
    return row


_NOTEBOOK_ROWS = 2000


def _match_frame_title(backend, target, cap: CaptureResult, windows: list[dict]) -> Optional[dict]:
    """Give the bound window's row the title its frame shows, since a page can load between the list and the frame.
    Returns the row of a window the list lacks. Drivers may format the two titles differently, so the frame's
    title counts only once a list carries it too."""
    row, title = lookup(windows, target), (cap.window_title or "")[:160]
    if row and title in ("", row["title"]):
        return None
    now = lookup(observation.inventory(backend, target, backend.list_all_windows()), target)
    if row and now and now["title"] == title:
        row["title"] = title
    return None if row else now


def _remember_capture(backend, cap: CaptureResult, windows: Optional[list[dict]] = None) -> None:
    """Keep the same redacted, bounded control descriptions and indices the model saw, never image bytes. ``windows``
    was read before the frame, by default by the capture itself. The next sequence compares the window's title with it."""
    book = getattr(backend, "notebook", None)
    target = getattr(backend, "_last_target", None)
    if not isinstance(book, Notebook) or not target or not (cap.elements or cap.png_b64):
        return
    book.elements = [_program_element(e, cap.width, cap.height) for e in cap.elements[:_NOTEBOOK_ROWS]]
    book.target = dict(target)
    book.page = getattr(backend, "capture_page", None)
    listed = getattr(backend, "capture_listing", None)
    if windows is None and isinstance(listed, list) and listed:
        windows = observation.inventory(backend, target, listed)
    if windows is not None:  # after an unreadable list, asking again could hang: leave nothing to compare
        book.hidden = _match_frame_title(backend, target, cap, windows)
        book.windows = windows


def _sequence_target_error(backend, args, target):
    if args.get("delivery_mode") not in (None, "background", "foreground"):
        return json.dumps({"error": "invalid delivery_mode"})
    if any(_positive_int(target.get(k)) is None or (
            args.get(k) is not None and _positive_int(args[k]) != target[k]) for k in ("pid", "window_id")):
        return json.dumps({"error": "Capture the intended window by pid and window_id first."})
    if args.get("app") and (not isinstance(args["app"], str) or _input_target_mismatch(backend, args["app"])):
        return json.dumps({"error": "Capture the requested app before running a sequence."})
    return None


def _sequence_error(backend, args, target):
    if error := _sequence_target_error(backend, args, target):
        return error
    steps = _batch_steps(args)
    if isinstance(steps, str):
        return steps
    if any(step.keys() & _INDEX_KEYS for step in steps[1:]):
        return json.dumps({"error": "Only the first input may use a snapshot index. Capture again after changes."})
    indices = {e["index"] for e in backend.notebook.elements}
    if any(steps[0][k] not in indices for k in steps[0].keys() & _INDEX_KEYS):
        return json.dumps({"error": "Control not present in the latest capture. Inspect it again or use pixels."})
    return None


def _program_batch(backend, args, target, steps):
    if args.get("steps") is not None or args.get("bring_to_front") or args.get("raise_window"):
        return json.dumps({"error": "program takes code, not steps or focus changes"})
    batch = {**args, "action": "run_steps", "steps": steps}
    if steps and (error := _sequence_error(backend, batch, target) or _preflight("run_steps", batch)):
        return error
    return {**batch, **target}


def _initial_observation(args):
    # Only these literal, no-input calls may bootstrap a notebook without a previous capture.
    code = args.get("code")
    return isinstance(code, str) and code.strip().rstrip(";") in ("shot()", "refresh()") and not any(
        args.get(k) is not None for k in ("app", "pid", "window_id", "steps"))


def _observation_failure(backend, report, reason):
    backend._clear_active_target()
    # A completed cell already committed its state. Losing the frame invalidates
    # the input target, not its JS variables. A failed bind never committed.
    if not report.get("ok", False):
        backend.notebook.reset_worker()
        report = {**report, "runtime_reset": True}
    error = "Window observation failed. Capture again; do not repeat delivered input."
    if not report.get("completed"):
        return json.dumps({**report, "ok": False, "error": report.get("error", error), "observation_error": reason})
    return json.dumps({**report, "observation_error": reason, "hint": error})


def _observation_target(backend, windows, target, prior):
    """Resolve a direct dialog transition for observation only, never for delivery."""
    if prior and target == prior.child and not lookup(windows, target):
        parent = {k: prior.parent[k] for k in ("pid", "window_id")}
        if prior.dismissed(target, windows) and backend.dialog_returned(target, parent):
            return parent, None
        return None, None  # never fall back to the active window
    probe = getattr(backend, "focused_dialog", None)
    child = probe(target) if target and callable(probe) else None
    if child and (anchor := lookup(windows, target)) and lookup(windows, child):
        return child, Dialog(child, anchor)
    if prior and prior.child == target and lookup(windows, prior.parent) == prior.parent:
        return target, prior
    return target, None


def _observe(backend, args, target, fence, session_id, report, verify_pattern=None, *, bind_state=None, prior_dialog=None,
             windows=None):
    """Take one fresh frame, preserving the input receipt if the window has closed. ``windows`` is an inventory the
    caller read after its last approval and input; any other observation reads its own."""
    book = backend.notebook
    if target and args.get("capture_after") is False and not verify_pattern:
        return json.dumps(report)
    fence()
    try:
        if windows is None:
            windows = observation.inventory(backend, target)
            fence()
        # Only a fresh observation can switch windows. Explicit bind always stays exact.
        original, dialog = target, None
        prior = prior_dialog or book.dialog
        if bind_state is None and target:
            target, dialog = _observation_target(backend, windows, original, prior)
            if not target:
                return _observation_failure(backend, report, "Dialog closed without returning focus to its parent")
        window = lookup(windows, target)
        options = {**(target or {}), "mode": _capture_after_mode()}
        if window:
            options["app"] = window.get("app")
        response = _do_capture(backend, "capture", options, fence, session_id, windows=windows)
        fence()
        if not book.target or (target and target != book.target):
            return _observation_failure(backend, report, "No matching window capture" + (
                f": {MAC_EMPTY_CAPTURE_HINT}" if MAC_EMPTY_CAPTURE_HINT in str(response) else ""))
        if target != original:
            windows = observation.inventory(backend, target)
            fence()
            if _observation_target(backend, windows, original, prior) != (target, dialog):
                return _observation_failure(backend, report, "Dialog or parent changed during capture")
            event = "dialog_followed" if dialog else "dialog_returned"
            report = {**report, event: {"from": original, "to": target}}
        book.dialog = dialog
        book.windows, book.observed = windows, True
        receipt = report if bind_state is None else {**report, "completed": 1, "bound": target}
        if bind_state is not None and not receipt["raised"]:
            receipt["hint"] = "Bound only, not raised. To leave visible use bind with foreground permission."
        result = observation.format_response(response, windows=windows, target=binding(backend), report=receipt,
                                             elements=book.elements, verify_pattern=verify_pattern)
        fence()
        if bind_state is not None:
            book.state = bind_state
        return result
    except Exception as exc:  # health: allow BLE001 -- never mask already dispatched input on a lost follow-up
        fence()  # a takeover must discard both the observation and receipt
        return _observation_failure(backend, report, type(exc).__name__)


def _bind_window(backend, args, step, fence, session_id, state, output):
    """Bind by a previously observed native pair, never by a fuzzy application match."""
    book = backend.notebook
    if set(step) != {"action", "pid", "window_id"} or not all(
            _is_int(step[k]) and step[k] > 0 for k in ("pid", "window_id")):
        return json.dumps({"error": "bind requires one listed pid and window_id"})
    window = lookup(book.windows, step)
    if not window:
        return json.dumps({"error": "Unknown window. Use shot() to refresh windows first."})
    old = book.target
    target = {k: step[k] for k in ("pid", "window_id")}
    raise_window = args.get("delivery_mode") == "foreground"
    focus = {**target, "app": window.get("app") or window.get("title") or str(target),
             "raise_window": raise_window, "delivery_mode": args.get("delivery_mode")}
    if refusal := _preflight("focus_app", focus):
        return refusal
    fence()
    windows = observation.inventory(backend, target)
    fresh = lookup(windows, target)
    fence()
    if not _still_bound(backend, old) or fresh != window:
        return json.dumps({"error": "Window changed during bind. Use shot() first.", "completed": 0})
    if raise_window:
        res = backend.bring_to_front(**target)
        fence()
        if not res.ok:
            return _text_response(res)
    report = {"action": "program", "completed": 0, "output": output, "raised": raise_window}
    # Nothing ran since the check above unless the window was raised, so reuse that inventory.
    return _observe(backend, {**args, "capture_after": True}, target, fence, session_id, report, bind_state=state,
                    windows=None if raise_window else windows)


_WINDOW_IDENTITY = ("pid", "window_id", "app")


def _run_bound_press(backend, args, target, step, fence, session_id):
    """Resolve only after approval. Never redirect a saved binding to another window."""
    anchor = established(backend.notebook, target)
    label, role = step.get("label"), step.get("role")
    result = {"ok": False, "completed": 0, "binding": "live_ax"}
    # bindApp() froze its observed window. Titles drift (unsaved markers, page titles), so compare only the
    # verified identity; the fresh title is still checked against the capture and again before dispatch.
    saved = step.get("window")
    if (not anchor or not isinstance(saved, dict) or any(saved.get(k) != anchor[k] for k in _WINDOW_IDENTITY)
            or not isinstance(label, str) or not label.strip()
            or (role is not None and (not isinstance(role, str) or not role.strip()))):
        return {**result, "error": "Expected the current bound window, exact label and optional role."}
    click = {**target, "delivery_mode": args.get("delivery_mode")}
    if refusal := _preflight("click", {**click, "bound_label": label}):
        return {**result, **json.loads(refusal)}
    fence()
    if not _still_bound(backend, target):
        return {**result, "error": "Bound window changed before press."}
    page = backend.notebook.page  # the fresh read below must not vouch for a page the model has not seen
    try:
        cap = backend.capture_for_press(app=anchor["app"], label=label, **target)
    except Exception as exc:  # health: allow BLE001 -- no input was sent; do not leak screen data
        fence()
        if isinstance(exc, ValueError):
            return {**result, "error": "Could not verify a complete control list for this window. "
                    "No click sent. Inspect a fresh screenshot before choosing a target."}
        return {**result, "error": f"Fresh AX capture failed: {type(exc).__name__}"}
    fence()
    # A valid zero-row query leaves the backend disarmed; it is not evidence of a window change.
    if not cap.elements:
        return {**result, "matches": 0, "error": "No matching control returned. Inspect the window before retrying."}
    # _do_run_steps checks the original inventory entry again just before dispatch.
    if (backend._last_target != target or len(cap.elements) >= cap.ax_max_elements > 0
            or (cap.window_title and anchor["title"] and cap.window_title[:160] != anchor["title"])):
        return {**result, "error": "Window changed or AX capture capped; cannot confirm a unique control."}
    index, matches = observation.resolve_press(cap, label, role)
    if index is None:
        return {**result, "matches": matches, "error": "Need one exact control with a fresh AX token."}
    batch = {**click, "steps": [{"action": "click", "element": index}]}
    receipt = _do_run_steps(backend, batch, fence, session_id, expected_target=target, anchor=anchor, page=page)
    return {**json.loads(receipt), "binding": "live_ax", "resolved_index": index}


def _execute_plan(backend, args, target, steps, state, output, fence, session_id):
    book = backend.notebook
    if len(steps) == 1 and steps[0].get("action") == "bind":
        return _bind_window(backend, args, steps[0], fence, session_id, state, output)
    bound_press = len(steps) == 1 and steps[0].get("action") == "bound_press"
    batch = _program_batch(backend, args, target, [] if bound_press else steps)
    if isinstance(batch, str):
        book.reset_worker()
        return batch
    fence()
    if not _still_bound(backend, target):
        book.reset_worker()
        return json.dumps({"error": "Capture changed during planning. Capture again.", "completed": 0})
    prior_dialog = book.dialog  # input disarms the snapshot before the post-action observation
    verify = book.runtime.verify_pattern
    report: dict[str, Any] = {"ok": True, "completed": 0}
    if bound_press:
        report = _run_bound_press(backend, args, target, steps[0], fence, session_id)
    elif steps:
        batch["capture_after"] = False  # one observation below, including after partial delivery
        report = json.loads(_do_run_steps(backend, batch, fence, session_id, expected_target=target,
                                          anchor=lookup(book.windows, target),
                                          first_only=not book.observed))
    fence()
    if report.get("completed") == len(steps) and report.get("ok", True):
        book.state = state
        report["output"] = output
    else:
        book.reset_worker()
        report["runtime_reset"] = True
    report["action"] = "program"
    return _observe(backend, args, target, fence, session_id, report, verify, prior_dialog=prior_dialog)


def _unique_wait_label(rows: list[UIElement], label: str) -> bool:
    # This check sees the complete native rows, before notebook clipping or label shortening.
    if len(rows) > _NOTEBOOK_ROWS:
        return False
    matches = [row.label for row in rows if row.label[:_MAX_ELEMENT_LABEL_CHARS] == label]
    return matches == [label]


class _TitleChanged(ValueError):
    """The bound window kept its identity and input target; only its title differs."""


def _title_only_change(anchor, current) -> bool:
    # The public inventory clips app names at 80 characters; equality at that limit is ambiguous.
    return bool(anchor and current and 0 < len(anchor.get("app", "")) < 80 and current != anchor
                and {**current, "title": anchor["title"]} == anchor)


def _window_changed(backend, target, anchor, current, message) -> ValueError:
    same_target = backend._last_target == target
    return (_TitleChanged if same_target and _title_only_change(anchor, current) else ValueError)(message)


def _wait_projection(backend, target, anchor, label, fence):
    # The native predicate is a substring wakeup. A transient "Loading Ready" isn't "Ready".
    deadline = time.monotonic() + 1.5
    backend.wait_for_label(**target, label=label)
    while True:
        fence()
        windows = observation.inventory(backend, target)
        fence()
        current = lookup(windows, target)
        if backend._last_target != target or current != anchor:
            error = _window_changed(backend, target, anchor, current, "Window changed during control wait")
            backend._clear_active_target()
            raise error
        # Require a complete, token-validated walk and keep pixel grounding for the next input.
        cap = backend.read_ax(**target, include_screenshot=True).capture
        fence()
        if not cap or not cap.elements or backend._last_target != target:
            break
        if _unique_wait_label(cap.elements, label):
            return windows, cap
        remaining = deadline - time.monotonic()
        if remaining <= 0 or any(row.label == label for row in cap.elements):
            break
        time.sleep(min(0.05, remaining))
    backend._clear_active_target()
    raise ValueError("Expected one exact label in a complete set of fresh controls")


def _live_ax(backend, target, anchor, fence):
    """Read only this window. No screenshot, renderer or model crosses into JS."""
    book = backend.notebook
    fence()
    windows = observation.inventory(backend, target)
    fence()
    current = lookup(windows, target)
    if not anchor or current != anchor or backend._last_target != target:
        raise _window_changed(backend, target, anchor, current, "Window changed before live refresh")
    label = book.runtime.wait_label
    if label is not None:
        windows, cap = _wait_projection(backend, target, anchor, label, fence)
    else:
        app = backend._last_app
        backend._clear_active_target()
        cap = backend.capture(mode="ax", app=app, **target)
        fence()
        if backend._last_target != target or not cap.elements:
            backend._clear_active_target()
            raise ValueError("No fresh AX rows on the original window")
    _remember_capture(backend, cap, windows)
    book.observed = True
    return book.target


def _execute_live(backend, args, target, plan, fence, session_id):
    """Only the suspended generator resumes. Each segment needs fresh admission."""
    book = backend.notebook
    anchor = established(book, target)
    page = book.page  # what the model saw; until this program sends input, every read must still show it
    runtime = book.runtime
    prior_dialog = book.dialog
    receipts = []
    landed_output = []
    confirmed_prefix = True
    report = {"action": "program", "ok": False, "completed": 0, "live_ax_reads": 0, "segments": receipts}
    try:
        while True:
            steps, state, output = plan
            if report["completed"] + len(steps) > _MAX_BATCH_STEPS:
                raise ValueError("At most 16 inputs across live segments")
            if runtime.wait_label is not None and not backend.can_wait_for_label(**target, label=runtime.wait_label):
                raise ValueError("Driver lacks control waits; use yield refresh()")
            if book.runtime.pending and report["live_ax_reads"] >= 4:
                raise ValueError("At most four live refreshes per program")
            if not anchor:
                raise ValueError("Use shot() to establish a window before live refresh")
            fence()
            batch = _program_batch(backend, args, target, steps)
            if isinstance(batch, str):
                receipts.append(json.loads(batch))
                raise ValueError(receipts[-1].get("error", "Segment refused"))
            fence()
            if not _still_bound(backend, target):
                raise ValueError("Capture changed during planning")
            if steps:
                batch["capture_after"] = False
                receipt = json.loads(_do_run_steps(backend, batch, fence, session_id,
                                                   expected_target=target, anchor=anchor))
                receipts.append({key: value for key, value in receipt.items() if key != "meta"})
                report["completed"] += receipt.get("completed", 0)
                if not receipt.get("ok", True) or receipt.get("completed") != len(steps):
                    stop = _TitleChanged if receipt.get("title_changed") else ValueError
                    raise stop(receipt.get("error", "Segment stopped; inspect the receipt"))
            fence()
            if book.runtime is not runtime:
                raise ValueError("Notebook reset during input")
            if any(s["action"] != "wait" for s in steps):
                page = None
            # Output is cumulative. A wait-only or empty segment did not check the window.
            confirmed_prefix = confirmed_prefix and any(s["action"] != "wait" for s in steps)
            if confirmed_prefix:
                landed_output = output
            if not runtime.pending:
                book.state = state
                report.update(ok=True, output=output)
                break
            target = _live_ax(backend, target, anchor, fence)
            # Compared after the read, which can wait for a label: a change before or during it counts.
            if page and _page_changed(backend, target, page, fence):
                book.page = page  # that read must not vouch for the next input either
                raise ValueError(_PAGE_CHANGED)
            report["live_ax_reads"] += 1
            plan = runtime.resume(book.elements, state, windows=book.windows, target=binding(backend))
    except Exception as exc:  # health: allow BLE001 -- preserve delivered prefix, fence takeover below
        fence()
        report.update(error=str(exc), runtime_reset=True, hint="Inspect the result; do not replay input.")
        # Same window, no refusal or takeover: these reads were already allowed and may be gone from the screen.
        if isinstance(exc, _TitleChanged) and landed_output:
            report["partial_output"] = landed_output
    finally:
        if not report["ok"]:
            book.reset_worker()
    verify = book.runtime.verify_pattern if report["ok"] else None
    return _observe(backend, args, target, fence, session_id, report, verify, prior_dialog=prior_dialog)


def _do_program(backend, action, args, fence, session_id):
    """Run persistent, session-local planning while the backend call lock is held."""
    book = getattr(backend, "notebook", None)
    if not isinstance(book, Notebook) or not program.available():
        return json.dumps({"error": "program unavailable here; use run_steps or individual actions"})
    if not isinstance(args.get("code"), str) or not args["code"].strip():
        return json.dumps({"error": "program needs non-empty JavaScript code"})
    if args.get("steps") is not None or args.get("bring_to_front") or args.get("raise_window"):
        return json.dumps({"error": "program takes code, not steps or focus flags"})
    if session_id and _initial_observation(args):
        return _observe(backend, {**args, "capture_after": True}, book.target, fence, session_id,
                        {"ok": True, "action": "program", "completed": 0})
    if not session_id or not book.target or not _still_bound(backend, book.target):
        return json.dumps({"error": "program needs a fresh window capture; call shot()"})
    target = book.target
    if error := _sequence_target_error(backend, args, target):
        return error
    try:
        steps, state, output = book.runtime.evaluate(args["code"], book.elements, book.state,
                                                     windows=book.windows, target=binding(backend))
    except ValueError as exc:
        book.reset_worker()
        return _observe(backend, args, target, fence, session_id,
                        {"ok": False, "action": action, "error": str(exc), "completed": 0, "runtime_reset": True})
    if book.runtime.pending:
        return _execute_live(backend, args, target, (steps, state, output), fence, session_id)
    fence()
    return _execute_plan(backend, args, target, steps, state, output, fence, session_id)


def _do_listing(backend, action, args, key, **_):
    return json.dumps({key: (items := getattr(backend, action)()), "count": len(items)})

def _do_host_call(backend, action, args, fence, session_id):
    """In-process hosts only (``tab_switch``): run a callable inside this tool's lease, lock and fence. JSON tool
    arguments cannot carry a callable, so for a model this is an unknown action."""
    if not callable(run := args.get("run")):
        return json.dumps({"error": f"unknown action {action!r}"})
    return run(backend, fence, session_id)

def _step_stops(payload: dict[str, Any]) -> bool:
    """A step that did not land, or whose verdict asks to escalate (suspected no-op), ends the batch: the single
    action would have handed that verdict to the model before any further input."""
    verdict = payload.get("verdict")
    verdict = verdict if isinstance(verdict, dict) else {}
    return (payload.get("ok") is not True or "error" in payload or payload.get("effect") == "suspected_noop"
            or verdict.get("decision") == "escalate"
            or (verdict.get("decision") == "verify_fresh_state"
                and payload.get("code") in ("timeout_outcome_unknown", "transport_outcome_unknown")))

def _send_step(backend, step, fence, session_id, capture_after):
    if step["action"] == "move" or "path" in step:
        target = backend._last_target
        bound = _input_target(backend) if capture_after else None

        def gesture_fence():
            fence()
            if not target or not backend.gesture_focused(target):
                raise RuntimeError("Cannot confirm focus on this window; stop the gesture and inspect it.")

        gesture_fence()
        backend.notebook.invalidate()
        res = (backend.move_cursor(*step["coordinate"]) if step["action"] == "move"
               else backend.drag_path(step["path"], gesture_fence))
        return _maybe_follow_capture(backend, res, capture_after, fence, session_id=session_id, bound=bound)
    return _dispatch(backend, step["action"], {**step, "capture_after": capture_after},
                     fence=fence, session_id=session_id, page_checked=True)


def _step_receipt(payload):
    # Retain partial delivery counts on failure without repeating successful input metadata.
    keys = ("ok", "action", "effect", "code", "error", "message")
    if _step_stops(payload):
        keys += ("meta",)
    return {key: payload[key] for key in keys if key in payload}


def _retitled(backend, target, anchor, hidden, first_only: bool) -> tuple[bool, Optional[dict]]:
    """``(stop, current row)``: the window no longer carries its title from the capture. Equal titles do not prove the
    page is the same. ``hidden`` is the row of a window the capture's list lacked."""
    current = lookup(observation.inventory(backend, target), target)
    if current is None and first_only:  # minimized since: still a valid background target, so read its title too
        current = lookup(observation.inventory(backend, target, backend.list_all_windows()), target)
    if current is None:  # no title to compare; a batch leaves a closed window to the driver
        return bool(anchor) and not first_only, None
    return current != (anchor or hidden), current


_PAGE_CHANGED = "The page changed since the capture, or someone was using it meanwhile. No input was sent. Capture again."


def _page_changed(backend, target, page, fence) -> bool:
    """The last check before an input meant for a captured page, so little time is left for another change. One check
    per capture: what the input itself loads is the agent's own doing, and more input may follow it unseen."""
    same = backend.still_shows(target, page)
    fence()
    return not same


def _do_run_steps(backend, args, fence, session_id, expected_target=None, anchor=None, first_only=False, page=None):
    """Run the batch's steps in order through the single-action dispatch; stop at the first step that does not
    land. ``fence`` runs before EVERY step, so a Bot Desktop takeover between inputs raises ``HumanHasControl``
    (handled by the caller) and no later step is sent. Only the last step may take the batch's ``capture_after``.
    ``first_only`` compares the title before the first input alone: a batch may switch tabs or save on purpose. It does
    not where the page is known, which may retitle itself.
    ``page``, by default the capture's, is compared before the first input of every sequence for the same reason."""
    # health: allow PLC0415 -- same lazy lease import as handle_computer_use (keeps computer_use import light)
    from bots.desktop.lease import HumanHasControl as _HumanHasControl
    steps, done = _batch_steps(args), []
    if isinstance(steps, str):
        return steps
    def stopped_at(i: int, **fields: Any) -> str:
        return json.dumps({"ok": False, "action": "run_steps", "completed": i, "of": len(steps), "failed_step": i + 1,
                           "steps": done, **fields})
    hidden = getattr(getattr(backend, "notebook", None), "hidden", None)  # the first input clears it
    page = page or getattr(getattr(backend, "notebook", None), "page", None)
    compare = bool(expected_target and (anchor or hidden)) and not (first_only and page)
    for i, step in enumerate(steps):
        last = i == len(steps) - 1
        fence()
        if expected_target is not None and expected_target != getattr(backend, "_last_target", None):
            return stopped_at(i, error="Target changed. Capture again before continuing.")
        try:
            if compare and step["action"] != "wait":
                compare = bool(anchor) and not first_only
                stop, current = _retitled(backend, expected_target, anchor, hidden, first_only)
                fence()
                if expected_target != backend._last_target:
                    return stopped_at(i, error="Target changed. Capture again before continuing.")
                if stop:
                    return stopped_at(i, error="Window title changed since the capture. No input was sent. Capture again."
                                      if first_only else "Window changed; inspect the new capture before continuing.",
                                      **({"title_changed": True} if _title_only_change(anchor, current) else {}))
            blocked = getattr(backend, "sequence_blocked", None)
            if expected_target and step["action"] != "wait" and callable(blocked):
                stop = blocked(expected_target, foreground=step.get("delivery_mode") == "foreground")
                fence()
                if stop:
                    return stopped_at(i, error="Window focus changed or uncertain; inspect before sending new input.")
            if page and step["action"] != "wait":
                if _page_changed(backend, expected_target, page, fence):
                    return stopped_at(i, error=_PAGE_CHANGED)
                page = None
            res = _send_step(backend, step, fence, session_id, last and bool(args.get("capture_after")))
        except _HumanHasControl:
            raise
        except Exception as e:  # health: allow BLE001 -- retain progress across backend errors without logging screen data
            logger.warning("computer_use run_steps step %d (%s) failed: %s", i + 1, step["action"], type(e).__name__)
            return stopped_at(i, error=f"step {i + 1} raised {type(e).__name__}; re-capture before continuing")
        text = res.get("text_summary", "") if isinstance(res, dict) else res
        payload = json.loads(text.split("\n\n", 1)[0]) if text.lstrip().startswith("{") else {"ok": False, "error": text}
        if _step_stops(payload):
            done.append(_step_receipt(payload))
            observation_fields = {k: payload[k] for k in ("observation_error", "hint") if k in payload}
            return stopped_at(i, verdict=payload.get("verdict"), **observation_fields)
        if last:
            batch = {"action": "run_steps", "completed": len(steps), "of": len(steps), "earlier_steps": done}
            if isinstance(res, dict):
                res["content"][0]["text"] = res["text_summary"] = json.dumps(batch, separators=(",", ":")) + "\n\n" + res["text_summary"]
                return res
            return json.dumps({**json.loads(res), **batch, "last_step": step["action"]})
        done.append(_step_receipt(payload))
    return json.dumps({"ok": True, "action": "run_steps", "completed": len(steps), "steps": done})

def _do_batch(backend, action, args, fence=lambda: None, session_id=None):
    book = getattr(backend, "notebook", None)
    target = getattr(book, "target", None)
    return _do_run_steps(backend, args, fence, session_id, expected_target=target, first_only=True,
                         anchor=lookup(book.windows, target) if isinstance(book, Notebook) else None)


def _summarize_gesture(action: str, args: dict[str, Any]) -> str:
    """The button and held keys, when they are more than the action's name already says ("" for a plain left one)."""
    button = "left" if action in ("right_click", "middle_click") else str(args.get("button") or "left").lower()
    held = args.get("modifiers")
    return ((f" with the {button} button" if button != "left" else "")
            + (f" holding {'+'.join(map(str, held))!r}" if held else ""))

def _summarize_click(action: str, args: dict[str, Any], fg: str) -> str:
    where = (f" element #{args['element']}" if args.get("element") is not None
             else f" at {tuple(args['coordinate'])}" if args.get("coordinate") else "")
    if not where and args.get("bound_label"):
        where = f" named control {args['bound_label']!r} in window {args.get('window_id')}"
    return f"{action}{where}{_summarize_gesture(action, args)}{fg}"

# One `action`. ``input``: native input to the backend's sticky target (gets delivery kwargs + the target mismatch
# guards). ``destructive``: mutates user-visible state -> approval prompt (the rest only read).
# ``summarize(action, args, fg_suffix)`` renders the one-line approval prompt.
_ActionSpec = namedtuple("_ActionSpec", "handler input destructive summarize",
                         defaults=(False, False, lambda a, args, fg: a + fg))
_input = partial(_ActionSpec, input=True, destructive=True)

_ACTIONS: dict[str, _ActionSpec] = {
    "click": _input(_do_click, summarize=_summarize_click),
    "double_click": _input(partial(_do_click, count=2), summarize=_summarize_click),
    "right_click": _input(partial(_do_click, button="right"), summarize=_summarize_click),
    "middle_click": _input(partial(_do_click, button="middle"), summarize=_summarize_click),
    "drag": _input(_do_drag, summarize=lambda a, args, fg: "drag {} → {}{}".format(*(
        # CuaDriverBackend.drag's precedence: both elements (index 0 included), else the coordinate pair.
        (args["from_element"], args["to_element"])
        if args.get("from_element") is not None and args.get("to_element") is not None
        else (args.get("from_coordinate"), args.get("to_coordinate"))), _summarize_gesture(a, args) + fg)),
    "scroll": _input(_do_scroll, summarize=lambda a, args, fg: f"scroll {args.get('direction', '?')} x{args.get('amount', 3)}{fg}"),
    "type": _input(lambda backend, action, args, **delivery: backend.type_text(args.get("text", ""), **delivery),
                   summarize=lambda a, args, fg: f"type {args.get('text', '')[:60]!r}" + ("..." if len(args.get("text", "")) > 60 else "") + fg),
    "key": _input(lambda backend, action, args, **delivery: backend.key(args.get("keys", ""), **delivery),
                  summarize=lambda a, args, fg: f"key {args.get('keys', '')!r}{fg}"),
    "set_value": _input(lambda backend, action, args, **_: (
        json.dumps({"error": "set_value requires `value`"}) if args.get("value") is None
        else backend.set_value(value=str(args["value"]), element=args.get("element")))),
    "focus_app": _ActionSpec(lambda backend, action, args, **_: (
        json.dumps({"error": "focus_app requires `app`"}) if not args.get("app")
        else backend.focus_app(args["app"], raise_window=bool(args.get("raise_window")))), destructive=True,
        summarize=lambda a, args, fg: f"focus {args.get('app', '')!r}" + (" (raise)" if args.get("raise_window") else "")),
    "run_steps": _ActionSpec(_do_batch),
    "program": _ActionSpec(_do_program),
    "host_call": _ActionSpec(_do_host_call),
    "capture": _ActionSpec(_do_capture),
    "wait": _ActionSpec(lambda backend, action, args, **_: backend.wait(float(args.get("seconds", 1.0)))),
    "list_apps": _ActionSpec(partial(_do_listing, key="apps")),
    "list_windows": _ActionSpec(partial(_do_listing, key="windows")),
}
# Native input actions deliver to the backend's sticky target; `app=`, `pid=` and `window_id=` are NOT targeting
# parameters (guards in _dispatch).
_INPUT_ACTIONS = frozenset(a for a, s in _ACTIONS.items() if s.input)

# Unknown actions are never aliased (no repairing bad model output), but the nearest real action is named as guidance.
_ACTION_SUGGESTIONS = {
    "hotkey": "key", "press_key": "key", "keypress": "key", "key_combo": "key", "shortcut": "key", "type_text": "type",
    "input_text": "type", "screenshot": "capture", "get_window_state": "capture", "left_click": "click", "mouse_click": "click",
}

def _dispatch(backend: ComputerUseBackend, action: str, args: dict[str, Any], fence: Callable[[], None] = lambda: None,
              session_id: Optional[str] = None, device_task: Optional[str] = None, page_checked: bool = False) -> Any:
    """``fence`` raises when the screen lease moved since admission; capture paths call it as soon as the
    frame is in hand, before anything derived from it leaves the process (including the screenshot dedup
    cache keyed by ``session_id``)."""
    spec = _ACTIONS.get(action)
    if spec is None:
        return json.dumps({"error": f"unknown action {action!r}" + (f" — did you mean {hint!r}? See the action enum in the tool schema."
                                                                 if (hint := _ACTION_SUGGESTIONS.get(str(action))) else "")})
    # app= guard: input goes to the sticky target from the last capture/focus_app and the backend drops app=
    # silently — refuse a clear mismatch rather than type into the wrong window while reporting ok:true.
    if (spec.input and isinstance(requested_app := args.get("app"), str) and requested_app.strip()
            and (mismatch := _input_target_mismatch(backend, requested_app)) is not None):
        return json.dumps({"ok": False, "action": action, "code": "input_target_mismatch", "error": (
            f"{action} would go to the current target {mismatch!r}, not {requested_app.strip()!r} "
            "— input actions always hit the sticky target from the last capture/focus_app. "
            f"Call capture(app={requested_app.strip()!r}) or focus_app first, then retry.")})
    # pid= / window_id= are dropped by the backend the same way: refuse ids that name another window.
    if spec.input and (refusal := _input_target_id_refusal(backend, action, args)) is not None:
        return refusal
    book = getattr(backend, "notebook", None)
    page = target = None
    if isinstance(book, Notebook) and (spec.input or action == "focus_app"):
        page, target = book.page, getattr(backend, "_last_target", None)
    if spec.input and isinstance(book, Notebook):
        if page and target and not page_checked and _page_changed(backend, target, page, fence):
            return json.dumps({"ok": False, "action": action, "code": "stale_page", "error": _PAGE_CHANGED,
                               "verdict": {"decision": "verify_fresh_state", "hint": "Do not retry on the old capture."}})
        book.invalidate()
    # delivery_mode / bring_to_front thread through every input action (background → foreground ladder); input
    # handlers forward their kwargs to the backend verbatim, so the lease fence and the dedup session key ride
    # only on read handlers (delivery kwargs would leak into backend input calls, and vice versa). Input reaches
    # the fence through ``backend.input_fence`` for this call only: its pre-input reads can outlast the lease.
    bound = _input_target(backend) if spec.input and args.get("capture_after") else None
    if spec.input:
        backend.input_fence = fence
    try:
        res = spec.handler(backend, action, args, **(dict(delivery_mode=args.get("delivery_mode"), bring_to_front=bool(args.get("bring_to_front")))
                                                     if spec.input else dict(fence=fence, session_id=session_id,
                                                                             device_task=device_task)))
    finally:
        if spec.input:
            backend.input_fence = None
    # Nothing landed, or the same window was only focused: the next input still relies on that capture's page.
    if isinstance(book, Notebook) and page and target == getattr(backend, "_last_target", None) and (
            action == "focus_app" or isinstance(res, str) or _step_stops(_action_payload(res))):
        book.page = page
    return res if isinstance(res, (str, dict)) else _maybe_follow_capture(backend, res, bool(args.get("capture_after")), fence,
                                                                         session_id=session_id, device_task=device_task, bound=bound)

# ── Response shaping ────────────────────────────────────────────────────────
def _classify_action_result(res: ActionResult) -> dict[str, Any]:
    """Next ladder step from semantic evidence, in precedence order. Escalation is advisory: it never overrides
    a confirmed effect nor licenses repeating input."""
    if res.effect == "confirmed" or res.verified is True:
        return {"decision": "done"}
    if res.code in ("timeout_outcome_unknown", "transport_outcome_unknown"):
        return {"decision": "verify_fresh_state", "hint": ("The reply was lost. The input may have taken effect. "
                "Check fresh state before retrying. If the outcome is still unclear, do not repeat the input.")}
    if res.effect == "unverifiable":
        return {"decision": "verify_fresh_state", "hint": ("Input was delivered but not confirmed. Re-capture and check the "
                "result BEFORE any retry — do not repeat the input on an escalation recommendation alone.")}
    if res.code == "stale_element":  # refused before any input: the capture no longer describes the window
        return {"decision": "verify_fresh_state", "hint": (
            "No input was sent: the element changed since the capture. Capture again and act on the new index; "
            "do not retry at the old coordinates or with another delivery mode.")}
    meta = res.meta if isinstance(res.meta, dict) else {}
    # Refused before input because of what is at the target point, so the ladder's coordinate retry would click
    # whatever is there. Linux shares its code with "no bounds, click by pixel", so only this reason counts.
    if not res.ok and (res.code == "element_not_visible" or (
            res.code == "element_bounds_unavailable" and meta.get("reason") == "point_owned_by_another_element")):
        return {"decision": "verify_fresh_state", "hint": (
            "No input was sent: the target is covered, moved or out of view. Capture again and clear what the message "
            "describes first; do not click the old coordinates or only switch delivery mode.")}
    if res.effect == "suspected_noop" or not res.ok or res.code is not None:
        delivered, requested = meta.get("delivered_chars"), meta.get("requested_chars")
        if (
            res.action in ("type", "type_text")
            and res.code == "type_text_incomplete"
            and isinstance(delivered, int)
            and isinstance(requested, int)
            and requested > 0
            and delivered <= 0
        ):
            # Zero delivery on the driver's own partial-delivery verdict: the field swallowed every
            # synthetic keystroke (trusted-event checks on web inputs do this). Neither rung of the
            # delivery ladder can fix a target that drops events at the source — the AX set_value
            # path writes the value directly and bypasses event filtering. The code gate matters:
            # `type_text_synthesis_budget_exceeded` also reports delivered 0, but that is the bounded
            # synthesis budget declining to emit at all, and the driver's own `chunk` recommendation
            # stays the right next step there.
            return {
                "decision": "escalate",
                "recommended": "set_value",
                "hint": (
                    "0 characters landed: this input drops synthetic keystrokes, so no delivery rung will fix it. "
                    "Climb to the set_value action on the field's element index instead — it is an action, not a "
                    "delivery mode, and sets the value through the accessibility API, bypassing event filtering. "
                    "Re-capture first if the index is stale."
                ),
            }
        return {"decision": "escalate", **({"recommended": res.escalation.get("recommended")}
                                           if isinstance(res.escalation, dict) else {}), "hint": (
            "The input likely did not land. Climb one rung following `recommended`: 'px' → re-issue by coordinate; "
            "'foreground' (or a failed pixel click) → re-issue with delivery_mode='foreground' (separate approval). "
            "Do not predict the rung from the app being Electron/Chromium — react to this signal.")}
    return {"decision": "verify_fresh_state",  # transport success without semantic proof is not proof of effect
            "hint": "Transport succeeded but the effect is unproven. Re-capture and confirm before continuing."}

def _present(**fields: Any) -> dict[str, Any]:
    return {k: v for k, v in fields.items() if v}  # only the truthy optional fields, in the given order

def _action_payload(res: ActionResult) -> dict[str, Any]:
    # cua-driver's structured verdict fields only when returned (None = old driver). ok is transport success;
    # effect/escalation are the semantic verdict.
    return {"ok": res.ok, "action": res.action, **_present(message=res.message),
            **{k: v for k in ("verified", "effect", "escalation", "path", "degraded", "delivery_mode", "code")
               if (v := getattr(res, k)) is not None}, **_present(meta=res.meta),
            "verdict": _classify_action_result(res)}

def _text_response(res: ActionResult) -> str:
    return json.dumps(_action_payload(res))

# AX `elements` cap: dense UIs publish 500+ nodes (one capture would exhaust context); the full tree spills to a file.
_DEFAULT_MAX_ELEMENTS = 100
# Some providers reject images below 8x8 before the model sees the result; such captures fall back to text.
_MIN_PROVIDER_IMAGE_DIMENSION = 8
# Some AX trees (Discord/Slack via UIA, Electron chat clients) expose ENTIRE message bodies as labels; uncapped
# they blew the tool-result budget and leaked private chat text. Labels identify a control, not text extraction.
_MAX_ELEMENT_LABEL_CHARS = 120
# Bounded cache trails: every dense capture can spill, and CLI-only sessions never run the gateway's media cleanup.
_MAX_SPILL_FILES = _MAX_CAPTURE_FILES = 20

def _capture_image_format(cap: CaptureResult) -> tuple[str, str]:
    # (MIME, file extension): cua-driver's explicit MIME type, else sniff the base64 prefix (JPEG starts with /9j/,
    # PNG with iVBOR). The extension matches the on-disk bytes for MIME sniffing.
    mime = cap.image_mime_type or ("image/jpeg" if (cap.png_b64 or "").startswith("/9j/") else "image/png")
    return mime, (".jpg" if mime.lower() == "image/jpeg" else ".png")

def _bounds_unknown(bounds) -> bool:
    # No real geometry: KDE/Qt apps report [0, 0, 0, 0] for elements clickable by index; serializing that as a
    # rect invites coordinate=[0, 0] clicks.
    with contextlib.suppress(TypeError, ValueError):
        return all(int(v) == 0 for v in bounds)
    return False

def _disabled_field(e: UIElement) -> dict[str, bool]:
    return {"enabled": False} if e.attributes.get("enabled") is False else {}

def _element_to_dict(e: UIElement) -> dict[str, Any]:
    # A zero rect is "geometry unknown", not a position — null it so no coordinate= is ever derived from it (the index still works).
    return {"index": e.index, "role": e.role, **_disabled_field(e), "label": e.label[:_MAX_ELEMENT_LABEL_CHARS],
            "bounds": None if _bounds_unknown(e.bounds) else list(e.bounds), "app": e.app,
            **({"label_truncated": True} if len(e.label) > _MAX_ELEMENT_LABEL_CHARS else {})}

# The screenshot route lists controls as text only, with tighter limits than the `elements` array.
_PREVIEW_LABEL_CHARS, _PREVIEW_MAX_ROWS = 60, 40

def _format_elements(elements: list[UIElement], max_lines: int = _PREVIEW_MAX_ROWS,
                     more_hint: str = "call capture with app= to narrow") -> list[str]:
    out = [f"  #{e.index} {e.role} {'(disabled) ' if _disabled_field(e) else ''}{e.label.replace(chr(10), ' ')[:_PREVIEW_LABEL_CHARS]!r} "
           + ("[label cut] " if len(e.label) > _PREVIEW_LABEL_CHARS else "")
           + ("@ bounds-unknown (click by element index)" if _bounds_unknown(e.bounds) else f"@ {e.bounds}")
           + (f" [{e.app}]" if e.app else "") for e in elements[:max_lines]]
    return out + ([f"  ... +{len(elements) - max_lines} more ({more_hint})"] if len(elements) > max_lines else [])

def _bounds_hints(elements: list[UIElement], image_width: int, image_height: int) -> tuple[Optional[float], Optional[str]]:
    """(scale, note) when element bounds live in a different coordinate space than the screenshot, else (None, None).
    On HiDPI displays AX bounds are native while the screenshot is downscaled, so coordinate= clicks read off the
    screenshot miss by the scale factor. 5% slack: window chrome can hang a few px past the captured frame without
    implying a different space. Scale heuristic: larger axis ratio wins."""
    if not elements or image_width <= 0 or image_height <= 0:
        return None, None
    max_x = max_y = 0
    for e in elements:
        try:
            x, y, w, h = e.bounds
        except (TypeError, ValueError):
            continue
        max_x, max_y = max(max_x, int(x) + int(w)), max(max_y, int(y) + int(h))
    if max_x <= image_width * 1.05 and max_y <= image_height * 1.05:
        return None, None
    note = (f"element bounds are in native desktop coordinates (extend to ~{max_x}x{max_y}), "
            f"NOT screenshot pixels ({image_width}x{image_height}). coordinate= clicks expect the native "
            "space — derive click points from element bounds, or scale screenshot positions up accordingly")
    return round(max(max_x / image_width, max_y / image_height), 2), note


def _capture_view(cap: CaptureResult, max_elements: int) -> SimpleNamespace:
    """One capture's derived facts, computed once for every response branch: ``visible`` is the capped element list,
    ``dims_omitted`` an image below the provider minimum."""
    visible, dims = cap.elements[:max_elements], None
    with contextlib.suppress(Exception):  # (width, height) of the inline PNG/JPEG screenshot, else the backend's
        dims = image_dimensions_from_bytes(base64.b64decode(cap.png_b64, validate=False)) if cap.png_b64 else None
    width, height = dims or (cap.width, cap.height)
    scale, note = _bounds_hints(visible, width, height)
    # Capped labels / capped element array: spill the complete tree for on-demand reads.
    lost_detail = len(cap.elements) > len(visible) or any(len(e.label) > _MAX_ELEMENT_LABEL_CHARS for e in visible)
    too_small = bool(dims) and min(dims) < _MIN_PROVIDER_IMAGE_DIMENSION
    has_image = bool(cap.png_b64) and cap.mode != "ax" and not too_small
    # The driver's own AX walk may have stopped at the ``max_elements`` the backend sent: then the spill file is
    # NOT the full tree, and the hint must not promise one.
    ax_capped = len(cap.elements) >= cap.ax_max_elements > 0
    elements_file = _spill_elements_to_file(cap) if lost_detail else None
    return SimpleNamespace(cap=cap, visible=visible, total=len(cap.elements), width=width, height=height,
                           truncated=len(cap.elements) - len(visible), bounds_scale=scale, bounds_note=note,
                           ax_capped=cap.ax_max_elements if ax_capped else 0,
                           generation=uuid.uuid4().hex[:12] if elements_file else None,
                           elements_file=elements_file,
                           screenshot_path=_persist_capture_image(cap) if has_image else None,
                           dims_omitted=dims if too_small else None, has_image=has_image)

def _capture_summary_lines(v: SimpleNamespace, *, has_elements_field: bool = False) -> list[str]:
    """Human-readable capture summary; line ORDER is contract. Lists only what `elements` surfaces, otherwise the
    summary names indices the model can't find."""
    notes = (
        v.bounds_note and v.bounds_note + (f"; estimated scale ~{v.bounds_scale}x (screenshot position x "
                                           f"{v.bounds_scale} ≈ native coordinate)" if v.bounds_scale else ""),
        v.screenshot_path and f"shareable screenshot saved to {v.screenshot_path}",
        v.cap.note,
        v.elements_file and (f"{'' if v.ax_capped else 'full '}element tree with untruncated labels "
                             f"saved to {v.elements_file} — "
                             + ("page it with action='capture' page=N / element_offset=N, or " if v.generation else "")
                             + "read_file/search_files it for dropped label text"),
        v.ax_capped and (f"accessibility walk capped at {v.ax_capped} elements (computer_use.ax_max_elements) — "
                         "nodes beyond the walk were never collected, so pagination cannot recover them; "
                         "pass app= to narrow"),
    )
    # A single control doubles as a useful inline preview for summary-only clients.
    if has_elements_field and len(v.visible) > 1:
        unknown = any(_bounds_unknown(e.bounds) for e in v.visible)
        controls = ["  (listed in `elements`" + ("; null bounds = unknown, click by element index)" if unknown else ")")]
    else:
        controls = _format_elements(v.visible)
    return [
        f"capture mode={v.cap.mode} {v.width}x{v.height}"
        + (f" app={v.cap.app}" if v.cap.app else "") + (f" window={v.cap.window_title!r}" if v.cap.window_title else ""),
        f"{v.total} interactable element(s):",
        *(f"  ({note})" for note in notes if note),
        *controls,
        *([f"  (screenshot omitted: {v.dims_omitted[0]}x{v.dims_omitted[1]} is below the "
           f"{_MIN_PROVIDER_IMAGE_DIMENSION}x{_MIN_PROVIDER_IMAGE_DIMENSION} provider minimum)"] if v.dims_omitted else []),
    ]

def _text_capture_payload(v: SimpleNamespace, summary: str, extra: Optional[dict[str, Any]] = None) -> str:
    """JSON text payload shared by the AX, vision-unavailable and aux-vision branches. Key order is contract:
    fixed fields, ``extra`` branch markers, then set optionals."""
    return json.dumps({
        "mode": v.cap.mode, "width": v.width, "height": v.height, "app": v.cap.app, "window_title": v.cap.window_title,
        "elements": [_element_to_dict(e) for e in v.visible], "total_elements": v.total, "summary": summary,
        **(extra or {}),
        **_present(truncated_elements=v.truncated, elements_file=v.elements_file,
                   elements_generation=getattr(v, "generation", None), ax_capped=getattr(v, "ax_capped", 0),
                   screenshot_path=v.screenshot_path, bounds_scale=v.bounds_scale),
    })

def _capture_digest(cap: CaptureResult) -> str:
    return hashlib.sha256((str(cap.image_mime_type or "") + ":").encode("utf-8")
                          + (cap.png_b64 or "").encode("ascii", "ignore")).hexdigest()

# Capture-scoped pagination: the LAST spilled element tree per session, keyed by the generation token of the
# capture that produced it. Pages read this cache (no new accessibility walk); a newer capture (new generation)
# supersedes the record, and a page request carrying an old generation token is refused rather than mis-paged.
_ELEMENT_TREE_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_ELEMENT_TREE_CACHE_MAX = 16
_ELEMENT_TREE_LOCK = threading.Lock()


def _remember_capture_tree(session_key: str, v: SimpleNamespace) -> None:
    with _ELEMENT_TREE_LOCK:
        _ELEMENT_TREE_CACHE[session_key] = {
            "generation": v.generation, "elements": list(v.cap.elements), "total": v.total, "ax_capped": v.ax_capped,
            "mode": v.cap.mode, "width": v.width, "height": v.height, "app": v.cap.app,
            "window_title": v.cap.window_title, "elements_file": v.elements_file,
        }
        _ELEMENT_TREE_CACHE.move_to_end(session_key)
        while len(_ELEMENT_TREE_CACHE) > _ELEMENT_TREE_CACHE_MAX:
            _ELEMENT_TREE_CACHE.popitem(last=False)


def _forget_capture_tree(session_key: str) -> None:
    """A newer capture without a spilled tree supersedes the old one: leave a tombstone so an old
    ``elements_generation`` is refused as stale instead of paging the previous tree."""
    with _ELEMENT_TREE_LOCK:
        if session_key in _ELEMENT_TREE_CACHE:
            _ELEMENT_TREE_CACHE[session_key] = {"generation": None}
            _ELEMENT_TREE_CACHE.move_to_end(session_key)


def _page_elements(session_key: str, args: dict[str, Any]) -> str:
    """One page of the session's LAST capture's element tree from the spill cache — no new capture. Pages are
    bound to the capture generation that produced the tree: a supplied ``elements_generation`` that no longer
    matches is refused (stale) instead of silently paging a different tree. When the driver's walk itself was
    capped, the page says so — those nodes were never collected and pagination cannot recover them."""
    with _ELEMENT_TREE_LOCK:
        rec = _ELEMENT_TREE_CACHE.get(session_key)
        if rec is not None:
            _ELEMENT_TREE_CACHE.move_to_end(session_key)
    if rec is None:
        return json.dumps({"error": "no captured element tree in this session to page; call action='capture' first",
                           "code": "no_element_spill"})
    gen = args.get("elements_generation")
    if rec.get("generation") is None:  # tombstone: the session's last capture had no spilled tree
        if gen not in (None, ""):
            return json.dumps({"error": f"stale elements_generation {gen!r}: a newer capture in this session has no "
                                        "spilled element tree", "code": "stale_elements_generation"})
        return json.dumps({"error": "the session's last capture has no spilled element tree (<=100 elements, or the "
                                    "spill failed) — the elements array from that capture is the full tree",
                           "code": "no_element_spill"})
    if gen not in (None, "") and str(gen) != rec["generation"]:
        return json.dumps({"error": f"stale elements_generation {gen!r}: pages are bound to the capture that produced "
                                     f"them (the session's last capture is {rec['generation']!r}); re-capture instead",
                           "code": "stale_elements_generation", "elements_generation": rec["generation"]})
    raw_page, raw_offset = args.get("page"), args.get("element_offset")
    if any(v is not None and (isinstance(v, bool) or not isinstance(v, int)) for v in (raw_page, raw_offset)):
        return json.dumps({"error": f"bad pagination args page={raw_page!r} element_offset={raw_offset!r}; "
                                    "use integer page>=1 or element_offset>=0", "code": "bad_pagination_args"})
    if raw_offset is not None:  # element_offset wins when both are given
        if raw_offset < 0:
            return json.dumps({"error": f"bad pagination args page={raw_page!r} element_offset={raw_offset!r}; "
                                        "use integer page>=1 or element_offset>=0", "code": "bad_pagination_args"})
        offset, page_n = raw_offset, raw_offset // _DEFAULT_MAX_ELEMENTS + 1
    elif raw_page is not None:
        if raw_page < 1:
            return json.dumps({"error": f"bad pagination args page={raw_page!r} element_offset={raw_offset!r}; "
                                        "use integer page>=1 or element_offset>=0", "code": "bad_pagination_args"})
        page_n, offset = raw_page, (raw_page - 1) * _DEFAULT_MAX_ELEMENTS
    else:  # defensive: _do_capture routes only page / element_offset here
        page_n, offset = 1, 0
    total, elements = rec["total"], rec["elements"]
    if offset >= total:
        return json.dumps({"error": f"element_offset {offset} is past the end of the captured tree ({total} elements)",
                           "code": "element_offset_out_of_range", "total_elements": total,
                           "elements_generation": rec["generation"]})
    page_elements = elements[offset:offset + _DEFAULT_MAX_ELEMENTS]
    remaining = total - offset - len(page_elements)
    lines = [f"capture elements page {page_n} (elements {offset}-{offset + len(page_elements) - 1} of {total}; "
             f"generation {rec['generation']})"]
    if rec["ax_capped"]:
        lines.append(f"  (accessibility walk capped at {rec['ax_capped']} elements (computer_use.ax_max_elements) — "
                     "nodes beyond the walk were never collected, so pagination cannot recover them; pass app= to narrow)")
    lines.append(f"  element tree saved to {rec['elements_file']}")
    lines.extend(_format_elements(page_elements, more_hint="page through with element_offset"))
    if remaining > 0:
        lines.append(f"  ... +{remaining} more element(s); request element_offset={offset + len(page_elements)} "
                     "for the next page")
    else:
        lines.append("  (last page — end of the collected element tree)")
    return json.dumps({
        "mode": rec["mode"], "width": rec["width"], "height": rec["height"], "app": rec["app"],
        "window_title": rec["window_title"], "elements": [_element_to_dict(e) for e in page_elements],
        "total_elements": total, "summary": "\n".join(lines),
        "truncated_elements": total - len(page_elements), "page": page_n, "element_offset": offset,
        "elements_generation": rec["generation"], "elements_file": rec["elements_file"],
        **({"ax_capped": rec["ax_capped"]} if rec["ax_capped"] else {}),
    })


def _capture_response(cap: CaptureResult, max_elements: int = _DEFAULT_MAX_ELEMENTS,
                      session_id: Optional[str] = None, device_task: Optional[str] = None,
                      backend: Optional[ComputerUseBackend] = None) -> Any:
    v = _capture_view(cap, max_elements)
    if not session_id:
        v.generation = None
    else:
        session_key = _scoped_sid(session_id, device_task)
        with _backend_lock:
            if backend is not None and _backends.get(session_key) is not backend:
                v.generation = None
            elif v.elements_file:
                _remember_capture_tree(session_key, v)
            else:
                _forget_capture_tree(session_key)
    lines = _capture_summary_lines(v, has_elements_field=True)
    if v.truncated and v.generation:
        lines.append(f"  (response truncated to {len(v.visible)} of {v.total} elements (presentation cap); "
                     f"page the rest with action='capture' page=2 or element_offset={len(v.visible)} "
                     f"(elements_generation={v.generation}), or pass app= to narrow scope)")
    extra = None
    dedup = (_scoped_sid(session_id), _capture_digest(cap), (str(cap.app or ""), str(cap.window_title or ""))) \
        if v.has_image and session_id else None
    if dedup and _screenshot_dedup_check(*dedup):
        # Unchanged frame: same pixels for the same target in this session — no image (and no aux-vision call).
        # The earlier frame can leave the request after this is written (compaction, resume, a text-only model),
        # so the note never promises it is visible; it points at what this result carries.
        lines.append("  (screen unchanged since the previous capture — image omitted to save context. That earlier "
                     "screenshot/analysis may no longer be in context"
                     + ("; the file saved above has the same pixels" if v.screenshot_path else "")
                     + ". The element indices in this result are fresh and remain the preferred way to act.)")
        extra = {"screen_unchanged": True}
    elif v.has_image:
        native = not _should_route_through_aux_vision()
        # Only the native result lists controls without the `elements` array, so only there does the preview lose any.
        if native and not v.elements_file and (len(v.visible) > _PREVIEW_MAX_ROWS or any(
                len(e.label) > _PREVIEW_LABEL_CHARS for e in v.visible)):
            v.elements_file = _spill_elements_to_file(cap)
        summary = "\n".join(_capture_summary_lines(v))
        # Hand the screenshot to auxiliary.vision (text-only result) when the main model may not consume images
        # natively; returning the multimodal envelope unconditionally tripped HTTP 404/400 at the provider.
        if native:  # envelope carrying the screenshot (not the elements array, so no truncation note)
            if dedup:
                _screenshot_dedup_record(*dedup)
            return {
                "_multimodal": True,
                "content": [{"type": "text", "text": summary},
                            {"type": "image_url", "image_url": {"url": f"data:{_capture_image_format(cap)[0]};base64,{cap.png_b64}"}}],
                "text_summary": summary,
                "meta": {"mode": cap.mode, "width": v.width, "height": v.height, "elements": v.total, "png_bytes": cap.png_bytes_len,
                         **_present(screenshot_path=v.screenshot_path, elements_file=v.elements_file,
                                    elements_generation=v.generation, ax_capped=v.ax_capped,
                                    bounds_scale=v.bounds_scale)},
            }
        # Decide whether to hand the screenshot to the auxiliary.vision pipeline (text-only result) or keep
        # the multimodal envelope (main model handles vision natively). Issue #24015: previously the
        # multimodal envelope was returned unconditionally, so non-vision main models tripped HTTP 404 / 400
        # at the provider boundary even when auxiliary.vision was explicitly configured to handle this.
        routed = _route_capture_through_aux_vision(
            cap, summary, text_summary="\n".join(lines), visible_elements=v.visible, truncated_elements=v.truncated,
            elements_file=v.elements_file, screenshot_path=v.screenshot_path,
            elements_generation=v.generation, ax_capped=v.ax_capped)
        if routed is not None:
            if dedup:
                _screenshot_dedup_record(*dedup)
            return routed
        # Aux routing requested but failed (vision node down, empty analysis...): the multimodal envelope could
        # now break with a provider error, so degrade to text.
        advice = " Element-index actions still work — drive via the element list above." if v.visible else ""
        lines.append("  (vision unavailable: the auxiliary vision model could not be reached; screenshot "
                     f"omitted.{advice})")
        extra = {"vision_unavailable": True}
    if v.truncated and not v.generation:  # text paths carry the `elements` array; without a paging token, point at the file
        hint = ("the full tree is in elements_file — read_file/search_files it, or " if v.elements_file
                else "element file unavailable; ")
        lines.append(f"  (response truncated to {len(v.visible)} of {v.total} elements; {hint}pass app= to narrow scope)")
    return _text_capture_payload(v, "\n".join(lines), extra)

def _missing_observation(payload: dict[str, Any], reason: str, *, ax: bool = False) -> str:
    """Preserve delivery facts, but do not advise reissuing input on a missing observation."""
    mode = " in som or vision mode" if ax else ""
    if payload["verdict"].get("recommended") == "set_value":  # no typed character landed: that advice repeats nothing
        hint = f"Capture the intended window again{mode} for a fresh element index, then use set_value; do not type again."
    else:
        hint = (f"Capture the intended window again{mode} and check the effect before any retry; "
                "do not repeat delivered input.")
        if payload["verdict"]["decision"] == "escalate":
            payload["verdict"]["hint"] = hint
    return json.dumps({**payload, "observation_error": reason, "hint": hint})


def _maybe_follow_capture(backend: ComputerUseBackend, res: ActionResult, do_capture: bool,
                          fence: Callable[[], None] = lambda: None, session_id: Optional[str] = None,
                          device_task: Optional[str] = None, bound: Optional[InputTarget] = None) -> Any:
    # No follow-up capture after a failed action: a normal-looking screenshot would suggest success.
    if not do_capture or not res.ok:
        return _text_response(res)
    bound = bound or _input_target(backend)  # a failed listing clears the live target too
    exact = bound["pid"] is not None and bound["window_id"] is not None
    windows = _windows_before_frame(backend, bound) if exact else None
    fence()
    try:
        # Recapture the exact window when known: on Linux several unrelated windows may share an app name, so
        # app-only recapture can switch targets.
        # ``bound`` is that window as it was BEFORE the input: a driver reconnect clears the live target, and
        # falling back to the frontmost window would show, and arm, one that never received the input.
        current = _input_target(backend)
        target = bound if bound and current["pid"] is None else current
        if target["pid"] is not None and target["window_id"] is not None:
            lost = {"app": target["app"]} if current["pid"] is None else {}
            cap = backend.capture(mode=_capture_after_mode(action=getattr(res, "action", None)),
                                  pid=target["pid"], window_id=target["window_id"], **lost)
        else:
            cap = backend.capture(mode=_capture_after_mode(action=getattr(res, "action", None)), app=target["app"])
    except Exception as e:
        logger.warning("follow-up capture failed: %s", e)
        return _missing_observation(_action_payload(res), f"Follow-up capture failed ({type(e).__name__})")
    fence()  # a frame taken after a takeover never reaches the dedup cache nor the model
    _remember_capture(backend, cap, windows)
    resp, payload = _capture_response(cap, session_id=session_id, device_task=device_task, backend=backend), _action_payload(res)
    if isinstance(resp, dict) and resp.get("_multimodal"):
        # Keep the evidence/verdict contract visible alongside the image — it governs whether input may repeat.
        resp["content"][0]["text"] = resp["text_summary"] = json.dumps(payload) + "\n\n" + resp["text_summary"]
        resp["action_result"] = payload
        return resp
    # Judge the visible result: AX can hide pixels; dedup and auxiliary analysis still convey the frame.
    result = {**json.loads(resp), **payload}
    if result.get("elements") or result.get("screen_unchanged") or result.get("vision_analysis"):
        return json.dumps(result)
    if cap.mode == "ax":
        return _missing_observation(result, "Follow-up AX capture exposed no controls", ax=True)
    return _missing_observation(result, "Follow-up capture showed no image or controls")

# ── Cache files (screenshots, element spills, vision temps) ─────────────────
def _secure_dir_policy(cache_dir) -> None:
    """Create/reconcile a Hermes media-cache dir owner-only (0700), except managed.

    A capture is as sensitive as the screen it came from — an open password
    manager, a private chat, a bank tab. The umask-derived 0755 these dirs
    used to get made every local account able to list (and read) those
    frames whenever ``HERMES_HOME`` itself is traversable, which is exactly
    what the documented ``HERMES_HOME_MODE=0701`` web-server escape hatch
    arranges. Delegates to the same house policy as every Hermes secret dir —
    ``hermes_cli.config._secure_dir`` — with the mode passed to ``mkdir`` so
    there is no window between mkdir and chmod; managed/NixOS installs keep
    their group-share design (the mode is left to the configured umask/setgid
    because these lazily-created dirs are not covered by the module's
    ``systemd.tmpfiles`` rules). Best-effort; never breaks a capture.
    """
    try:
        managed = False
        try:
            from hermes_cli.config import is_managed

            managed = bool(is_managed())
        except Exception:  # pragma: no cover - defensive
            pass
        if managed:
            cache_dir.mkdir(parents=True, exist_ok=True)
            return
        make_user_dir(cache_dir, parents=True, exist_ok=True, mode=0o700)
        try:
            from hermes_cli.config import _secure_dir

            _secure_dir(cache_dir)
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("computer_use: cache dir chmod skipped: %s", exc)
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("computer_use: cache dir creation failed for %s: %s", cache_dir, exc)
        cache_dir.mkdir(parents=True, exist_ok=True)


def _write_private_bytes(path, data: bytes) -> None:
    """Write ``data`` to ``path`` with owner-only (0600) permissions.

    ``Path.write_bytes`` would land 0644 under a default umask. POSIX mode
    bits are advisory on Windows (``os.chmod`` there only toggles the
    read-only flag), so this is a best-effort narrowing that falls back to a
    plain write rather than failing the capture.
    """
    import os as _os_priv

    flags = _os_priv.O_WRONLY | _os_priv.O_CREAT | _os_priv.O_TRUNC
    try:
        fd = _os_priv.open(str(path), flags, 0o600)
    except OSError:
        path.write_bytes(data)
        return
    with _os_priv.fdopen(fd, "wb") as handle:
        handle.write(data)


def _cache_file(subdir: str, legacy: str, name: str, pattern: str = "", cap: int = 0):
    """Path for a new file under ``$HERMES_HOME/<subdir>`` (dir created owner-only, per #77579).
    With ``pattern``/``cap``, first unlinks matching files past the media-cache age (a CLI-only session has no
    gateway sweep) and the oldest others so at most ``cap - 1`` remain (best-effort)."""
    from hermes_constants import get_hermes_dir  # lazy so tests can patch get_hermes_dir
    cache_dir = get_hermes_dir(subdir, legacy)
    _secure_dir_policy(cache_dir)
    with contextlib.suppress(Exception):
        cutoff = time.time() - MEDIA_CACHE_MAX_AGE_HOURS * 3600
        files = sorted(cache_dir.glob(pattern), key=lambda p: p.stat().st_mtime) if pattern else []
        for stale in files[: max(0, len(files) - (cap - 1), sum(p.stat().st_mtime < cutoff for p in files))]:
            stale.unlink(missing_ok=True)
    return cache_dir / name

def _write_cache_file(what: str, subdir: str, legacy: str, name: str, pattern: str, cap: int,
                      write: Callable[[Any], None]) -> Optional[str]:
    """Bounded cache write via ``write(path)``; the path, or None on any failure — an unwritable cache must never
    break control (a capture keeps working without its spill/screenshot copy)."""
    try:
        write(path := _cache_file(subdir, legacy, name, pattern, cap))
        return str(path)
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("computer_use: %s failed: %s", what, exc)
        return None

def _persist_capture_image(cap: CaptureResult) -> Optional[str]:
    """Copy of the capture in Hermes' media cache so attachment surfaces can deliver it (None without an image)."""
    png_b64 = cap.png_b64
    if not png_b64:
        return None
    return _write_cache_file(
        "screenshot persistence", "cache/images", "image_cache", f"computer_use_{uuid.uuid4().hex}{_capture_image_format(cap)[1]}",
        "computer_use_*.*", _MAX_CAPTURE_FILES,
        lambda p: _write_private_bytes(p, base64.b64decode(png_b64, validate=False)),
    )

def _spill_elements_to_file(cap: CaptureResult) -> Optional[str]:
    """FULL element tree (untruncated labels) in a cache file — the read_file/search_files escape hatch for capped text."""
    payload = {"app": cap.app, "window_title": cap.window_title, "total_elements": len(cap.elements),
               "elements": [{"index": e.index, "role": e.role, **_disabled_field(e), "label": e.label,
                             "bounds": list(e.bounds), "app": e.app}
                            for e in cap.elements]}
    path = _write_cache_file("element spill", "cache/computer_use", "computer_use_cache", f"elements_{uuid.uuid4().hex}.json",
                             "elements_*.json", _MAX_SPILL_FILES,
                             lambda p: p.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"))
    from terminal_backends.credential_files import to_agent_visible_cache_path  # health: allow PLC0415 -- desktop leases import without fcntl
    return to_agent_visible_cache_path(path, host_spill=True) if path else None

# ── auxiliary.vision routing for captured screenshots ───────────────────────
_MAX_VISION_DIM = 1456  # longest image side handed to the aux vision model: full-resolution desktop captures tokenize heavily
# and can overflow small local-model context windows; ~1456px keeps SOM badges legible while cutting vision latency.

def _shrink_capture_for_vision(raw: bytes, ext: str, max_dim: int = _MAX_VISION_DIM) -> tuple[bytes, Optional[str]]:
    """Downscale encoded image bytes so the longest side is <= max_dim -> ``(bytes, scale_note)``. note is None when
    unchanged (fits, or Pillow unavailable/failed), else it tells the vision model the factor so reported
    coordinates map back to the real screen instead of being silently wrong."""
    try:
        from io import BytesIO
        from PIL import Image
        img = Image.open(BytesIO(raw))
        if max(img.size) <= max_dim:
            return raw, None
        (orig_w, orig_h), out = img.size, BytesIO()
        img.thumbnail((max_dim, max_dim))
        new_w, new_h = img.size
        img.save(out, format="JPEG" if ext == ".jpg" else "PNG")
        fx, fy = (orig_w / new_w if new_w else 1.0), (orig_h / new_h if new_h else 1.0)
        factor_clause = (f"multiply any coordinates you report by {fx:.2f} to map back to the real screen." if f"{fx:.2f}" == f"{fy:.2f}"
                         else f"multiply any x coordinates you report by {fx:.2f} and any y coordinates by {fy:.2f} to map back to the real screen.")
        return out.getvalue(), f"Screenshot downscaled from {orig_w}x{orig_h} to {new_w}x{new_h} for vision; {factor_clause}"
    except Exception as exc:
        logger.debug("computer_use: vision downscale skipped: %s", exc)
        return raw, None

def _should_route_through_aux_vision() -> bool:
    """True when ``_capture_response`` should hand the PNG to aux vision. Any failure returns False (fail open) so a
    broken config never silently drops the screenshot for vision-capable main models. Decided per capture (the
    config read is the signature-cached ``load_config_readonly``), so ``/model``, a profile switch or an
    ``image_input_mode`` edit applies to the next screenshot instead of a stale verdict."""
    stage = "import"
    try:
        from agent.auxiliary_client import _read_main_model, _read_main_provider
        from hermes_cli.config import load_config_readonly
        from tools.vision_tools import _native_tool_result_images, _tool_images_refused  # health: allow PLC0415 -- already lazy, as this whole gate is: only a capture needs it
        stage = "decision"
        provider, model = _read_main_provider() or "", _read_main_model() or ""
        # The shared native-tool-result gate (vision_analyze, browser screenshots, MCP images use it too), so a
        # screenshot takes the same lane whichever tool produced it; anything it cannot vouch for goes to aux.
        return _tool_images_refused() or not _native_tool_result_images(provider, model, load_config_readonly())
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("computer_use: aux-vision routing %s failed: %s", stage, exc)
        return False

# N3: the adaptive follow-up mode table. When enabled (opt-in: computer_use.capture_after_adaptive,
# default off), follow-ups after `type` and `set_value` return accessibility elements without an
# image. This can help check an exposed value. The field value or a visual change may be missing
# from the tree — request an explicit `som` or `vision` capture when needed. Every other action,
# and any unknown or absent action, keeps the configured default: deny-by-default. The pixels-only
# (vision) limb is deferred: no measured basis yet for which action classes a pixels-only frame
# answers. The result names are what the backend chain returns ("type_text" is the native name for
# the public `type` action; the public action enum and the returned name are unchanged).
_ADAPTIVE_CAPTURE_AFTER_MODES = {"type": "ax", "type_text": "ax", "set_value": "ax"}


def _capture_after_mode(action: Optional[str] = None) -> str:
    """Mode for ``capture_after`` follow-ups. Default ``som`` (screenshot). With
    ``computer_use.capture_after_adaptive`` (opt-in, default off) the mode adapts to the PRECEDING
    action: when enabled, follow-ups after `type` and `set_value` return accessibility elements
    without an image (this can help check an exposed value; the field value or a visual change may
    be missing from the tree — request an explicit `som` or `vision` capture when needed). An
    explicitly configured NON-DEFAULT ``capture_after_mode`` wins for EVERY action, the text actions
    included; the adaptive table fills in only while the configured mode is the default. A config-load failure
    falls back to uniform ``som``. Unhashable or non-string action names keep the default too."""
    with contextlib.suppress(Exception):
        from hermes_cli.config import load_config
        cfg = (load_config() or {}).get("computer_use") or {}
        mode = str(cfg.get("capture_after_mode") or "som")
        mode = mode if (mode := mode.strip().lower()) in {"som", "vision", "ax"} else "som"
        # The real-boolean contract: only a literal True enables the adaptive limb. Precedence: an
        # explicitly configured NON-DEFAULT capture_after_mode wins for every action, the text
        # actions included; the adaptive table fills in only while the configured mode is the
        # default (som) — the flag is global: turning it off restores the uniform mode.
        adaptive = cfg.get("capture_after_adaptive", False) is True
        if adaptive and mode == "som" and isinstance(action, str):
            return _ADAPTIVE_CAPTURE_AFTER_MODES.get(action, mode)
        return mode
    return "som"

# F4b merge resolution (recorded from the round-1 review): when a per-call follow-up mode override
# exists, EXPLICIT per-call modes win over the adaptive table — resolve as
# `mode_override or _capture_after_mode(action=getattr(res, "action", None))` at the capture call,
# so plain ``True`` follows the adaptive policy while an explicit mode is honored verbatim.

_VISION_PROMPT = ("Describe what is visible in this desktop application screenshot in concise but specific terms. Mention "
                  "the app name and window title if visible, the overall layout, any labelled buttons, menus or text fields, "
                  "and any prominent text content the user would need to know about. Do not invent details that are not "
                  "actually visible.\n\nAX/SOM index for cross-reference:\n")

def _route_capture_through_aux_vision(cap: CaptureResult, summary: str, *, visible_elements: Optional[list[UIElement]] = None,
                                      truncated_elements: int = 0, elements_file: Optional[str] = None,
                                      screenshot_path: Optional[str] = None, text_summary: Optional[str] = None,
                                      elements_generation: Optional[str] = None, ax_capped: int = 0) -> Optional[str]:
    """Pre-analyse the capture via ``vision_analyze_tool`` (temp file under ``$HERMES_HOME/cache/vision/``) and merge
    the description with the AX/SOM summary into one text payload. JSON, or None on any failure."""
    if not cap.png_b64:
        return None
    problem, temp_image_path = "aux-vision import failed", None
    try:
        from tools.context import run_async  # health: allow PLC0415 -- this module must import on a host without fcntl, and tools.context imports utils
        from tools.vision_tools import vision_analyze_tool
        problem = "failed to decode capture base64"
        raw = base64.b64decode(cap.png_b64, validate=False)
        problem = None  # from here on failures are loud (warning)
        ext = _capture_image_format(cap)[1]
        temp_image_path = _cache_file("cache/vision", "temp_vision_images", f"computer_use_{uuid.uuid4().hex}{ext}")
        raw, scale_note = _shrink_capture_for_vision(raw, ext)
        _write_private_bytes(temp_image_path, raw)
        prompt = _VISION_PROMPT + summary + (f"\n\nNote: {scale_note}" if scale_note else "")
        result_json = run_async(vision_analyze_tool(str(temp_image_path), prompt))
    except Exception as exc:
        if problem:
            logger.debug("computer_use: %s: %s", problem, exc)
        else:
            logger.warning("computer_use: auxiliary.vision pre-analysis failed (%s); "
                           "returning to caller without aux analysis", exc)
        return None
    finally:
        if temp_image_path is not None:
            with contextlib.suppress(Exception):
                os.unlink(str(temp_image_path))
    # The ``analysis`` field of vision_analyze_tool's JSON result; raw text when it isn't JSON; empty -> no merge.
    # On ``success: false`` that field explains the error, not the screen, so it is not merged either.
    analysis_text = result_json.strip() if isinstance(result_json, str) else ""
    with contextlib.suppress(TypeError, json.JSONDecodeError):
        parsed = json.loads(analysis_text)
        described = isinstance(parsed, dict) and parsed.get("success") is not False
        analysis_text = str(parsed.get("analysis") or "").strip() if described else ""
    if not analysis_text:
        return None
    # Same element cap as every other capture branch; dumping cap.elements in full would bypass max_elements
    # exactly for non-vision main models. Dimensions are the backend's on this branch.
    view = SimpleNamespace(cap=cap, visible=cap.elements if visible_elements is None else visible_elements,
                           total=len(cap.elements), width=cap.width, height=cap.height, truncated=truncated_elements,
                           elements_file=elements_file, screenshot_path=screenshot_path, bounds_scale=None,
                           generation=elements_generation, ax_capped=ax_capped)
    return _text_capture_payload(view, text_summary or summary, {"vision_analysis": analysis_text,
                                                 "vision_analysis_routed_via": "auxiliary.vision"})

# ── Availability check (used by the tool registry check_fn) ─────────────────
def check_computer_use_requirements() -> bool:
    """The selected ``computer_use.backend``'s ``is_available()``. An unregistered name stays True so the call
    surfaces the "not registered (available: ...)" error instead of the tool silently vanishing."""
    from plugins.computer_use import get_active_provider
    try:
        return get_active_provider().is_available()
    except LookupError:
        return True