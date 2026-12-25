"""Cross-platform human control lease for a profile's CDP browser screen.

Built on ``agent.control_lease`` alongside ``bots/desktop/lease.py`` so both surfaces share
the same cross-process file lock (``pm.filesystem.lock_fd`` / ``unlock_fd``), private atomic
JSON writes, fail-closed corrupt-file warnings, and listener registry.

While a human holds control:
* Browser tools (via ``browser/session.py::run_fenced``) and ``computer_use`` fail closed with
  ``human_has_control`` and void mid-flight results if control moved or the lease became corrupt.
* Non-holder browser viewers receive no screencast frames and cannot send input.
* Per-turn browser teardown and the inactivity janitor keep the browser alive until the human hands
  control back or the lease lapses.

Authority lives on disk under ``<HERMES_HOME>/cache/browser/control-lease.json``.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

from agent.control_lease import (
    _MISSING,
    AGENT,
    HUMAN,
    UNREADABLE_VIEWER_ID,
    FileLock as _locked,
    HumanHasControl,
    LeaseListeners,
    clear_corrupt_warning,
    read_json_lease,
    viewer_hash,
    warn_corrupt_lease,
    write_json_private,
)
from hermes_constants import get_hermes_home, hermes_home_key

logger = logging.getLogger(__name__)

DEFAULT_IDLE_TIMEOUT_S = 300.0


@dataclass
class BrowserLease:
    holder: str = AGENT
    viewer_id: Optional[str] = None
    target_id: Optional[str] = None
    since: float = field(default_factory=time.time)
    last_activity: float = field(default_factory=time.time)
    idle_timeout_s: float = DEFAULT_IDLE_TIMEOUT_S
    reason: str = ""
    epoch: int = 0
    last_holder_viewer_id: Optional[str] = None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def public_view(lease: BrowserLease) -> dict[str, object]:
    """Client-safe view of *lease*: raw ``viewer_id`` is a capability and never leaves the gateway;
    ``viewer_hash`` lets the holder recognize itself in status snapshots and broadcasts."""
    data = lease.as_dict()
    data.pop("last_holder_viewer_id", None)
    data["viewer_id"] = None
    data["viewer_hash"] = viewer_hash(lease.viewer_id)
    return data


_state_lock = threading.Lock()
_listeners: LeaseListeners[BrowserLease] = LeaseListeners("browser lease")
_epoch_end_listeners: LeaseListeners[int] = LeaseListeners("browser lease epoch-end")
_observed_state: dict[str, tuple[str, int, Optional[str]]] = {}
_notified_ended_epoch: dict[str, int] = {}


def _is_finite_num(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _is_nonneg_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _corrupt_lease(reason: str) -> BrowserLease:
    return BrowserLease(holder=HUMAN, viewer_id=UNREADABLE_VIEWER_ID, reason=reason)


def _validate_persisted(path: Path, data: object) -> BrowserLease:
    def _bad() -> BrowserLease:
        warn_corrupt_lease(path, "lease file corrupt")
        return _corrupt_lease("lease file corrupt")

    if not isinstance(data, dict):
        return _bad()
    holder = data.get("holder")
    if holder not in (AGENT, HUMAN):
        return _bad()
    viewer_id = data.get("viewer_id")
    if viewer_id is not None and not isinstance(viewer_id, str):
        return _bad()
    last_holder_viewer_id = data.get("last_holder_viewer_id")
    if last_holder_viewer_id is not None and not isinstance(last_holder_viewer_id, str):
        return _bad()
    target_id = data.get("target_id")
    if target_id is not None and not isinstance(target_id, str):
        return _bad()
    reason = data.get("reason", "")
    if not isinstance(reason, str):
        return _bad()
    if holder == HUMAN:
        # Fail closed if a persisted human lease omits required timing/identity fields, so a
        # truncated or malformed file can never silently expire back to agent control.
        if (
            not isinstance(viewer_id, str)
            or not viewer_id
            or "since" not in data
            or "last_activity" not in data
            or "idle_timeout_s" not in data
            or "epoch" not in data
        ):
            return _bad()
    since = data.get("since", 0.0)
    last_activity = data.get("last_activity", 0.0)
    idle_timeout_s = data.get("idle_timeout_s", DEFAULT_IDLE_TIMEOUT_S)
    epoch = data.get("epoch", 0)
    if (
        not _is_finite_num(since)
        or not _is_finite_num(last_activity)
        or not _is_finite_num(idle_timeout_s)
        or float(idle_timeout_s) < 0.0
        or not _is_nonneg_int(epoch)
    ):
        return _bad()
    if holder == HUMAN and (float(since) <= 0.0 or float(last_activity) <= 0.0 or int(epoch) < 1):
        return _bad()
    clear_corrupt_warning(path)
    return BrowserLease(
        holder=holder,
        viewer_id=viewer_id,
        target_id=target_id,
        since=float(since),
        last_activity=float(last_activity),
        idle_timeout_s=float(idle_timeout_s),
        reason=reason,
        epoch=int(epoch),
        last_holder_viewer_id=last_holder_viewer_id or (viewer_id if holder == HUMAN else None),
    )


def _path(profile_key: Optional[str]) -> Path:
    home = Path(profile_key) if profile_key else get_hermes_home()
    return home / "cache" / "browser" / "control-lease.json"


def _is_expired(lease: BrowserLease, *, now: Optional[float] = None) -> bool:
    if lease.holder != HUMAN:
        return False
    if lease.viewer_id == UNREADABLE_VIEWER_ID:
        return False
    if lease.idle_timeout_s <= 0:
        return False
    current = time.time() if now is None else now
    anchor = lease.last_activity or lease.since
    return (current - anchor) > lease.idle_timeout_s


def _effective(lease: BrowserLease, *, now: Optional[float] = None) -> BrowserLease:
    if not _is_expired(lease, now=now):
        return lease
    return BrowserLease(
        holder=AGENT,
        viewer_id=None,
        target_id=None,
        since=lease.since,
        last_activity=lease.last_activity,
        idle_timeout_s=lease.idle_timeout_s,
        reason="",
        epoch=lease.epoch,
        last_holder_viewer_id=lease.last_holder_viewer_id or lease.viewer_id,
    )


def _read_raw(path: Path) -> BrowserLease:
    """Missing file = agent holds. Unreadable or corrupt file fails CLOSED (human holds) so a torn
    read or tampering never admits an agent action while a human may be entering a credential."""
    data, error = read_json_lease(path)
    if error is not None:
        return _corrupt_lease(error)
    if data is _MISSING:
        return BrowserLease()
    return _validate_persisted(path, data)


def _write(path: Path, lease: BrowserLease) -> None:
    write_json_private(path, lease.as_dict())
    clear_corrupt_warning(path)


def _record_observed(key: str, lease: BrowserLease) -> tuple[bool, Optional[int]]:
    """Update local observed state for *key* and return ``(changed, ended_epoch)``.
    Snapshots older than the highest observed epoch are ignored so a delayed read never
    rewinds remembered state or falsely ends a newer human lease."""
    state = (lease.holder, lease.epoch, lease.viewer_id)
    ended_epoch: Optional[int] = None
    changed = False
    with _state_lock:
        prev = _observed_state.get(key)
        if prev is not None and lease.epoch < prev[1]:
            return False, None
        _observed_state[key] = state
        if prev is not None and prev != state:
            changed = True
            if prev[0] == HUMAN or lease.epoch > prev[1]:
                ended_epoch = max(prev[1], lease.epoch - 1 if lease.epoch > prev[1] else prev[1])
    return changed, ended_epoch


def _notify_epoch_end(key: str, ended_epoch: int) -> None:
    with _state_lock:
        if ended_epoch <= _notified_ended_epoch.get(key, 0):
            return
        _notified_ended_epoch[key] = ended_epoch
    _epoch_end_listeners.notify(key, ended_epoch)


def _reconcile_observed(key: str, lease: BrowserLease) -> None:
    """Detect cross-process lease transitions/expirations on read and publish them locally."""
    changed, ended_epoch = _record_observed(key, lease)
    if ended_epoch is not None:
        _notify_epoch_end(key, ended_epoch)
    if changed:
        _listeners.notify(key, lease)


def get(profile_key: Optional[str] = None, *, now: Optional[float] = None) -> BrowserLease:
    raw = _read_raw(_path(profile_key))
    key = hermes_home_key(profile_key) if profile_key else hermes_home_key()
    if _is_expired(raw, now=now):
        eff = _effective(raw, now=now)
        if now is None:
            _reconcile_observed(key, eff)
            _notify_epoch_end(key, raw.epoch)
        return eff
    if now is None:
        _reconcile_observed(key, raw)
    return raw


def on_change(listener: Callable[[str, BrowserLease], None]) -> Callable[[], None]:
    """Subscribe to in-process browser lease transitions."""
    return _listeners.subscribe(listener)


def on_epoch_end(listener: Callable[[str, int], None]) -> Callable[[], None]:
    """Subscribe to human-control epoch endings (release, takeover, or idle expiration)."""
    return _epoch_end_listeners.subscribe(listener)


def _transition(
    profile_key: Optional[str],
    mutate: Callable[[BrowserLease], str],
) -> BrowserLease:
    """Apply *mutate* under the cross-process lock.

    *mutate* returns ``"none"`` (no write unless an expired lease was cleared), ``"refresh"``
    (persist without bumping epoch), or ``"transition"`` (bump epoch and persist). Listeners are
    notified on transitions, observed cross-process changes, or expirations.
    """
    key = hermes_home_key(profile_key) if profile_key else hermes_home_key()
    path = _path(profile_key)
    ended_epoch: Optional[int] = None
    outcome = "none"
    with _locked(path):
        raw = _read_raw(path)
        prev_was_human = raw.holder == HUMAN
        prev_epoch = raw.epoch
        expired = _is_expired(raw)
        if expired:
            ended_epoch = prev_epoch
            raw = _effective(raw)
        lease = raw
        outcome = mutate(lease)
        if outcome == "none":
            if expired:
                _write(path, lease)
        else:
            if outcome == "transition":
                if prev_was_human and not expired:
                    ended_epoch = prev_epoch
                lease.epoch += 1
            _write(path, lease)
    remote_changed, obs_ended = _record_observed(key, lease)
    if obs_ended is not None:
        ended_epoch = obs_ended if ended_epoch is None else max(ended_epoch, obs_ended)
    if ended_epoch is not None:
        _notify_epoch_end(key, ended_epoch)
    if outcome == "transition" or expired or remote_changed:
        _listeners.notify(key, lease)
    return lease


def acquire(
    viewer_id: str,
    *,
    profile_key: Optional[str] = None,
    target_id: Optional[str] = None,
    reason: str = "",
    idle_timeout_s: float = DEFAULT_IDLE_TIMEOUT_S,
) -> BrowserLease:
    """Human ``viewer_id`` takes control of this profile's browser. Last writer wins."""
    now = time.time()

    def _mutate(lease: BrowserLease) -> str:
        if lease.holder == HUMAN and lease.viewer_id == viewer_id:
            lease.last_activity = now
            if target_id is not None:
                lease.target_id = target_id
            return "refresh"
        lease.holder = HUMAN
        lease.viewer_id = viewer_id
        lease.last_holder_viewer_id = viewer_id
        lease.target_id = target_id
        lease.since = now
        lease.last_activity = now
        lease.idle_timeout_s = max(0.0, float(idle_timeout_s))
        lease.reason = reason or ""
        return "transition"

    return _transition(profile_key, _mutate)


def touch(viewer_id: str, *, profile_key: Optional[str] = None, epoch: Optional[int] = None) -> BrowserLease:
    """Refresh ``last_activity`` for the active holder without bumping ``epoch``."""
    now = time.time()

    def _mutate(lease: BrowserLease) -> str:
        if lease.holder != HUMAN or lease.viewer_id != viewer_id:
            return "none"
        if epoch is not None and lease.epoch != epoch:
            return "none"
        lease.last_activity = now
        return "refresh"

    return _transition(profile_key, _mutate)


def release(
    viewer_id: Optional[str] = None,
    *,
    profile_key: Optional[str] = None,
    unless_human: bool = False,
    epoch: Optional[int] = None,
) -> BrowserLease:
    """Return control to the agent. Only the holder may release unless ``viewer_id`` is None and
    ``unless_human`` is False (forced release)."""
    now = time.time()

    def _mutate(lease: BrowserLease) -> str:
        if epoch is not None and lease.epoch != epoch:
            logger.info("browser lease: release of epoch %d ignored, lease moved since", epoch)
            return "none"
        if unless_human and lease.holder == HUMAN:
            logger.info("browser lease: bare release ignored while a human holds")
            return "none"
        if viewer_id is not None and lease.holder == HUMAN and lease.viewer_id != viewer_id:
            logger.info("browser lease: release by non-holder ignored")
            return "none"
        if lease.holder == AGENT:
            return "none"
        lease.holder = AGENT
        lease.viewer_id = None
        lease.target_id = None
        lease.since = now
        lease.last_activity = now
        lease.reason = ""
        return "transition"

    return _transition(profile_key, _mutate)


def human_holds(profile_key: Optional[str] = None) -> bool:
    return get(profile_key).holder == HUMAN


def viewer_may_send_input(
    viewer_id: str,
    *,
    profile_key: Optional[str] = None,
    epoch: Optional[int] = None,
) -> bool:
    lease = get(profile_key)
    if lease.holder != HUMAN or lease.viewer_id != viewer_id:
        return False
    return epoch is None or lease.epoch == epoch


def holder_epoch(viewer_id: str, *, profile_key: Optional[str] = None) -> Optional[int]:
    """Return the active lease epoch when *viewer_id* currently holds human control, else None."""
    lease = get(profile_key)
    if lease.holder == HUMAN and lease.viewer_id == viewer_id:
        return lease.epoch
    return None


def assert_agent_may_act(profile_key: Optional[str] = None) -> BrowserLease:
    """Return the current lease or raise ``HumanHasControl`` while a human controls the browser."""
    lease = get(profile_key)
    if lease.holder == HUMAN:
        raise HumanHasControl(
            "A human has taken control of this browser (they may be entering a credential). "
            "Browser actions and reads are refused until they hand control back. "
            "Wait for them to finish or tell them what you need in your reply."
        )
    return lease
