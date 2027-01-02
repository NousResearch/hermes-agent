"""Cross-platform human control lease for a profile's CDP browser screen.

Mirrors ``bots/desktop/lease.py`` for the agent's browser on every OS (macOS, Linux, Windows):
the agent (default) or at most one human viewer holds control of a profile's browsers at a time.
While a human holds control:

* ``browser_exec`` (via ``browser/session.py::run_fenced``) fails closed with ``human_has_control``
  and voids mid-flight results if control moved while the call ran.
* Non-holder browser viewers receive no screencast frames and cannot send input.
* Per-turn browser teardown and the inactivity janitor keep the browser alive until the human hands
  control back or the lease lapses.

Authority lives on disk under ``<HERMES_HOME>/cache/browser/control-lease.json`` with a cross-process
file lock (``fcntl`` on POSIX, ``msvcrt`` on Windows) so gateway turns, CLI turns, managed workers,
and viewer sockets agree across process boundaries.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional, TypeVar

from pm.filesystem import lock_fd, unlock_fd
from hermes_constants import get_hermes_home, hermes_home_key, secure_parent_dir

logger = logging.getLogger(__name__)

AGENT = "agent"
HUMAN = "human"
DEFAULT_IDLE_TIMEOUT_S = 300.0

_REPLACE_RETRY_ATTEMPTS = 25
_REPLACE_RETRY_DELAY_S = 0.02
_READ_RETRY_ATTEMPTS = 5
_READ_RETRY_DELAY_S = 0.01


class HumanHasControl(RuntimeError):
    """Raised by browser tools while a human holds control of this profile's browser."""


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
    endpoint_id: str | None = None
    # Retain the last local takeover across release. A desktop capture spanning
    # even a complete acquire/release cycle must be discarded.
    shared_epoch: int = 0

    @property
    def hides_desktop(self) -> bool:
        return self.holder == HUMAN and self.shared_epoch == self.epoch

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def public_view(lease: BrowserLease) -> dict[str, object]:
    """Client-safe view of *lease*: raw ``viewer_id`` is a capability and never leaves the gateway;
    ``viewer_hash`` lets the holder recognize itself in status snapshots and broadcasts."""
    data = lease.as_dict()
    for internal in ("last_holder_viewer_id", "endpoint_id", "shared_epoch"):
        del data[internal]
    data["viewer_id"] = None
    data["viewer_hash"] = (
        hashlib.sha256(lease.viewer_id.encode("utf-8")).hexdigest()[:12]
        if lease.viewer_id
        else None
    )
    return data


_lock = threading.Condition()
_listeners: list[Callable[[str, BrowserLease], None]] = []
_epoch_end_listeners: list[Callable[[str, int], None]] = []
_observed_state: dict[str, tuple[str, int, Optional[str]]] = {}
_notified_ended_epoch: dict[str, int] = {}


def _is_finite_num(value: object) -> bool:
    if isinstance(value, int):
        return not isinstance(value, bool) and value.bit_length() < 1024
    return isinstance(value, float) and math.isfinite(value)


def _is_nonneg_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _corrupt_lease(reason: str) -> BrowserLease:
    return BrowserLease(holder=HUMAN, viewer_id="unreadable-lease", reason=reason)


def _validate_persisted(data: object) -> BrowserLease:
    if not isinstance(data, dict):
        return _corrupt_lease("lease file corrupt")
    holder = data.get("holder")
    if holder not in (AGENT, HUMAN):
        return _corrupt_lease("lease file corrupt")
    viewer_id = data.get("viewer_id")
    if viewer_id is not None and not isinstance(viewer_id, str):
        return _corrupt_lease("lease file corrupt")
    last_holder_viewer_id = data.get("last_holder_viewer_id")
    if last_holder_viewer_id is not None and not isinstance(last_holder_viewer_id, str):
        return _corrupt_lease("lease file corrupt")
    target_id = data.get("target_id")
    if target_id is not None and not isinstance(target_id, str):
        return _corrupt_lease("lease file corrupt")
    reason = data.get("reason", "")
    if not isinstance(reason, str):
        return _corrupt_lease("lease file corrupt")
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
            return _corrupt_lease("lease file corrupt")
    since = data.get("since", 0.0)
    last_activity = data.get("last_activity", 0.0)
    idle_timeout_s = data.get("idle_timeout_s", DEFAULT_IDLE_TIMEOUT_S)
    epoch = data.get("epoch", 0)
    shared_epoch = data.get("shared_epoch", epoch)
    endpoint_id = data.get("endpoint_id")
    if (
        not _is_finite_num(since)
        or not _is_finite_num(last_activity)
        or not _is_finite_num(idle_timeout_s)
        or float(idle_timeout_s) < 0.0
        or not _is_nonneg_int(epoch)
        or not _is_nonneg_int(shared_epoch)
        or shared_epoch > epoch
        or (endpoint_id is not None and not isinstance(endpoint_id, str))
    ):
        return _corrupt_lease("lease file corrupt")
    if holder == HUMAN and (float(since) <= 0.0 or float(last_activity) <= 0.0 or int(epoch) < 1):
        return _corrupt_lease("lease file corrupt")
    return BrowserLease(
        holder=holder,
        viewer_id=viewer_id,
        target_id=target_id,
        since=float(since),
        last_activity=float(last_activity),
        idle_timeout_s=float(idle_timeout_s),
        reason=reason,
        epoch=int(epoch),
        shared_epoch=shared_epoch,
        endpoint_id=endpoint_id,
        last_holder_viewer_id=last_holder_viewer_id or (viewer_id if holder == HUMAN else None),
    )


def _path(profile_key: Optional[str]) -> Path:
    home = Path(profile_key) if profile_key else get_hermes_home()
    return home / "cache" / "browser" / "control-lease.json"


def _is_expired(lease: BrowserLease, *, now: Optional[float] = None) -> bool:
    if lease.holder != HUMAN:
        return False
    if lease.viewer_id == "unreadable-lease":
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
        shared_epoch=lease.shared_epoch,
        last_holder_viewer_id=lease.last_holder_viewer_id or lease.viewer_id,
    )


def _read_raw(path: Path) -> BrowserLease:
    """Missing file = agent holds. Unreadable or corrupt file fails CLOSED (human holds) so a torn
    read or tampering never admits an agent action while a human may be entering a credential."""
    raw: Optional[str] = None
    for attempt in range(_READ_RETRY_ATTEMPTS):
        try:
            raw = path.read_text(encoding="utf-8-sig")
            break
        except FileNotFoundError:
            return BrowserLease()
        except PermissionError:
            if attempt + 1 < _READ_RETRY_ATTEMPTS:
                time.sleep(_READ_RETRY_DELAY_S)
                continue
            return _corrupt_lease("lease file unreadable")
        except UnicodeDecodeError:
            return _corrupt_lease("lease file corrupt")
        except OSError:
            return _corrupt_lease("lease file unreadable")
    if raw is None:
        return _corrupt_lease("lease file unreadable")
    try:
        data = json.loads(raw)
    except ValueError:
        return _corrupt_lease("lease file corrupt")
    return _validate_persisted(data)


def _private_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    secure_parent_dir(path)


def _open_private(path: str | bytes | os.PathLike, flags: int) -> int:
    return os.open(path, flags, 0o600)


def _replace_with_retry(src: Path, dst: Path) -> None:
    """Atomically replace *dst* with *src*, retrying transient ``PermissionError`` (Windows
    ``MoveFileEx`` refuses to overwrite a file while a concurrent reader holds it open)."""
    for attempt in range(_REPLACE_RETRY_ATTEMPTS):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt + 1 >= _REPLACE_RETRY_ATTEMPTS:
                raise
            time.sleep(_REPLACE_RETRY_DELAY_S)


def _write(path: Path, lease: BrowserLease, *, refresh: bool = False) -> None:
    _private_dir(path)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8", opener=_open_private) as fh:
        fh.write(json.dumps(lease.as_dict()))
        if not refresh:
            fh.flush()
            os.fsync(fh.fileno())
    _replace_with_retry(tmp, path)


@contextlib.contextmanager
def _locked(path: Path):
    _private_dir(path)
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path.with_suffix(".lock"), flags, 0o600)
    try:
        if not lock_fd(fd, wait=True, timeout=15):
            raise BrowserBusy("Timed out waiting for browser control.")
        try:
            yield
        finally:
            unlock_fd(fd)
    finally:
        os.close(fd)


def _reconcile_observed(key: str, lease: BrowserLease) -> None:
    """Detect cross-process lease transitions/expirations on read and publish them locally."""
    state = (lease.holder, lease.epoch, lease.viewer_id)
    ended_epoch: Optional[int] = None
    changed = False
    with _lock:
        prev = _observed_state.get(key)
        # A read started before acquisition can finish after it. It cannot end that new epoch.
        if prev is not None and 0 < lease.epoch < prev[1]:
            return
        if lease.epoch < _notified_ended_epoch.get(key, 0):
            _notified_ended_epoch[key] = 0
        _observed_state[key] = state
        if prev is not None and prev != state:
            changed = True
            if prev[0] == HUMAN or lease.epoch > prev[1]:
                ended_epoch = max(prev[1], lease.epoch - 1 if lease.epoch > prev[1] else prev[1])
            _lock.notify_all()
    if ended_epoch is not None:
        _notify_epoch_end(key, ended_epoch)
    if changed:
        _notify(key, lease)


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
    with _lock:
        _listeners.append(listener)

    def _off() -> None:
        with _lock:
            if listener in _listeners:
                _listeners.remove(listener)

    return _off


def on_epoch_end(listener: Callable[[str, int], None]) -> Callable[[], None]:
    """Subscribe to human-control epoch endings (release, takeover, or idle expiration)."""
    with _lock:
        _epoch_end_listeners.append(listener)

    def _off() -> None:
        with _lock:
            if listener in _epoch_end_listeners:
                _epoch_end_listeners.remove(listener)

    return _off


def _notify_epoch_end(key: str, ended_epoch: int) -> None:
    with _lock:
        if ended_epoch <= _notified_ended_epoch.get(key, 0):
            return
        _notified_ended_epoch[key] = ended_epoch
        listeners = list(_epoch_end_listeners)
    for cb in listeners:
        try:
            cb(key, ended_epoch)
        except Exception:  # health: allow BLE001 -- cleanup hook must not wedge lease calls
            logger.debug("browser lease epoch-end listener failed", exc_info=True)


def _notify(key: str, lease: BrowserLease) -> None:
    with _lock:
        listeners = list(_listeners)
    for cb in listeners:
        try:
            cb(key, lease)
        except Exception:  # health: allow BLE001 -- one broken subscriber must not wedge handoff
            logger.debug("browser lease listener failed", exc_info=True)


def _transition(
    profile_key: Optional[str],
    mutate: Callable[[BrowserLease], str],
) -> BrowserLease:
    """Apply *mutate* under the cross-process lock.

    *mutate* returns ``"none"`` (no write), ``"refresh"`` (persist without bumping epoch or
    notifying listeners), or ``"transition"`` (bump epoch, persist, notify listeners).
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
            _write(path, lease, refresh=outcome == "refresh")
    state = (lease.holder, lease.epoch, lease.viewer_id)
    remote_changed = False
    with _lock:
        prev_obs = _observed_state.get(key)
        # Another process can publish and we can observe a newer epoch before
        # this writer gets here. Never announce the end of that newer lease.
        if prev_obs is not None and 0 < lease.epoch < prev_obs[1]:
            return lease
        if lease.epoch < _notified_ended_epoch.get(key, 0):
            _notified_ended_epoch[key] = 0
        _observed_state[key] = state
        if prev_obs is not None and prev_obs != state:
            remote_changed = True
            if prev_obs[0] == HUMAN or lease.epoch > prev_obs[1]:
                obs_ended = max(prev_obs[1], lease.epoch - 1 if lease.epoch > prev_obs[1] else prev_obs[1])
                ended_epoch = obs_ended if ended_epoch is None else max(ended_epoch, obs_ended)
    if ended_epoch is not None:
        _notify_epoch_end(key, ended_epoch)
    if outcome == "transition" or expired or remote_changed:
        with _lock:
            _lock.notify_all()
        _notify(key, lease)
    return lease


class BrowserBusy(HumanHasControl):
    """The viewer must wait for an agent command or another viewer to finish."""


@contextlib.contextmanager
def agent_command(*, enabled: bool = True, profile_key: Optional[str] = None, desktop_only: bool = False):
    """Register before checking control. The same cross-process gate protects takeover."""
    if not enabled:
        yield
        return
    from tools import browser_harness_lease as calls

    try:
        call = calls.acquire(_path(profile_key))
    except calls.GateBusy as exc:
        raise BrowserBusy(f"Nothing was run: {exc}. Retry the same call in a few seconds.") from exc
    try:
        yield assert_agent_may_act(profile_key, desktop_only=desktop_only)
    finally:
        calls.release(call)


def acquire(
    viewer_id: str,
    *,
    profile_key: Optional[str] = None,
    target_id: Optional[str] = None,
    endpoint_id: str | None = None,
    shared_display: bool = True,
    reason: str = "",
    idle_timeout_s: float = DEFAULT_IDLE_TIMEOUT_S,
) -> BrowserLease:
    """Human ``viewer_id`` takes control of this profile's browser. Moving to another tab requires handback."""
    now = time.time()

    def _mutate(lease: BrowserLease) -> str:
        if shared_display:
            from bots.desktop import lease as desktop
            if desktop.human_holds(profile_key):
                raise BrowserBusy("Hand back Bot Desktop before taking this tab.")
        # Only an explicit takeover can repair malformed data. A read error may
        # hide a perfectly valid holder, so keep refusing in that case. Restart
        # above normal counter values to invalidate pre-crash client epochs.
        if lease.holder == HUMAN and lease.epoch == 0 and lease.reason == "lease file corrupt":
            lease.epoch = lease.shared_epoch = time.time_ns() // 1_000
            logger.warning("Replacing corrupt browser lease on explicit takeover")
        elif lease.holder == HUMAN:
            if lease.viewer_id != viewer_id or lease.target_id != target_id or lease.endpoint_id != endpoint_id:
                raise BrowserBusy("Hand back control before taking another tab.")
            lease.last_activity = now
            return "refresh"
        lease.holder = HUMAN
        lease.viewer_id = viewer_id
        lease.last_holder_viewer_id = viewer_id
        lease.target_id = target_id
        lease.endpoint_id = endpoint_id
        if shared_display:
            lease.shared_epoch = lease.epoch + 1
        lease.since = now
        lease.last_activity = now
        lease.idle_timeout_s = max(0.0, float(idle_timeout_s))
        lease.reason = reason or ""
        return "transition"

    from tools import browser_harness_lease as calls

    gate = _path(profile_key)
    _private_dir(gate)
    with calls.expiry_window(gate, None) as idle:
        if not idle:
            raise BrowserBusy("A browser command is running. Try again when it finishes.")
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
    epoch: Optional[int] = None,
) -> BrowserLease:
    """Release the matching lease (or force release internally with no viewer)."""
    now = time.time()

    def _mutate(lease: BrowserLease) -> str:
        if epoch is not None and lease.epoch != epoch:
            logger.info("browser lease: release of epoch %d ignored, lease moved since", epoch)
            return "none"
        if viewer_id is not None and lease.holder == HUMAN and lease.viewer_id != viewer_id:
            logger.info("browser lease: release by non-holder ignored")
            return "none"
        if lease.holder == AGENT:
            return "none"
        lease.holder = AGENT
        lease.viewer_id = None
        lease.target_id = None
        lease.endpoint_id = None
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


def desktop_observation_epoch(profile_key: str | None = None) -> int | None:
    """A stable generation for a desktop capture, or None while a local tab is private."""
    lease = get(profile_key, now=time.time())
    return None if lease.hides_desktop else lease.shared_epoch


@contextlib.contextmanager
def desktop_takeover(profile_key: str | None):
    """Both acquisitions check the other lease and publish under the same browser lock."""
    with _locked(_path(profile_key)):
        if desktop_observation_epoch(profile_key) is None:
            raise BrowserBusy("Hand back the browser tab before taking Bot Desktop.")
        yield


def assert_agent_may_act(profile_key: Optional[str] = None, *, desktop_only: bool = False) -> BrowserLease:
    """Return the current lease or raise ``HumanHasControl`` while a human controls the browser."""
    lease = get(profile_key)
    if lease.holder == HUMAN and (not desktop_only or lease.hides_desktop):
        raise HumanHasControl(
            "A human has taken control of this browser (they may be entering a credential). "
            "Browser actions and reads are refused until they hand control back. "
            "Wait for them to finish or tell them what you need in your reply."
        )
    return lease


_DesktopLease = TypeVar("_DesktopLease")


def check_computer_use_admission(
    device_task: str | None, check_desktop: Callable[[], _DesktopLease],
) -> tuple[_DesktopLease | None, BrowserLease | None]:
    """Check both local leases in dispatch order, including after any wait for approval."""
    if device_task:
        return None, None
    return check_desktop(), assert_agent_may_act(desktop_only=True)


def epoch_changed(admission: BrowserLease | None) -> bool:
    if admission is None:
        return False
    current = get()
    return current.holder == HUMAN or current.epoch != admission.epoch


def desktop_epoch_changed(admission: BrowserLease | None) -> bool:
    return admission is not None and desktop_observation_epoch() != admission.shared_epoch
