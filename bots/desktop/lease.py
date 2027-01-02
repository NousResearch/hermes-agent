"""Who may drive a profile's Bot Desktop screen: the agent (default) or exactly one human viewer.

The lease is the single truth shared by the RFB bridge (drops human input from non-holders), the
``computer_use`` tool (refuses to act while a human holds control — the person may be typing a
credential, so even screenshots are refused; fail closed rather than trusting the agent to pause
itself) and the Desktop UI (Watch / Take over / Hand back).

Scope: the lease is a TOOL-LEVEL fence, not a property of the X server. ``computer_use`` and the browser
tools consult it; a process the agent starts by hand against the published ``DISPLAY``/``XAUTHORITY``
(the ``terminal`` tool, a script) is inside the documented same-user boundary and is not stopped by it
(bot-screen.md, "Threat model"; #110040).

Authority lives on disk: private profiles use ``<HERMES_HOME>/bot-desktop/lease.json``; named
screens use one shared record under the gateway lock directory. A per-profile binding selects the
record. File locks coordinate writers across processes, while the in-process Condition only wakes local
waiters. Readers take no lock: every admission checks the applicable records in a fixed order (see
``_records``) so a handoff cannot make a human-held screen available while a stale private lease remains.

A takeover records the ``screen`` it was made on. The file outlives that screen (a host reboot, a crash), so
starting a new one drops a takeover proven to belong to the old one (:func:`screen_replaced`); any other is kept.
Only core's own screens end that way: a takeover on a provider's screen lasts until it is handed back.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from hermes_constants import get_hermes_home, hermes_home_key, secure_parent_dir
from pm.filesystem import lock_fd, retry_held, unlock_fd

# ``lock_fd`` locks with fcntl on POSIX and msvcrt on Windows. A Python with neither still imports this module on
# every computer_use call: its private leases work unlocked, and ``bind_screen`` refuses shared screens there.
_FILE_LOCKS = any(importlib.util.find_spec(name) is not None for name in ("fcntl", "msvcrt"))

logger = logging.getLogger(__name__)

AGENT = "agent"
HUMAN = "human"
SANDBOX = "sandbox:"  # how the name of a screen inside a terminal sandbox starts
PROVIDER_SCREEN = "provider"  # ``Lease.screen`` of a takeover on a provider's screen: core never sees that one end
HOST_SCREEN = "host"
HUMAN_CONTROL_MESSAGE = (
    "A human has taken over this desktop (they may be entering a credential). Screen actions and "
    "captures are refused until they hand control back. Tell the user what you need in your reply."
)


@dataclass(frozen=True)
class ScreenBinding:
    provider: str
    screen: Optional[str]


UNKNOWN_SCREEN = ScreenBinding("", None)  # the binding cannot be read; never equal to a real one or to None
_ANY_SCREEN: Any = object()


@dataclass(frozen=True)
class Admission:
    epoch: tuple[tuple[str, int], ...]


class HumanHasControl(RuntimeError):
    """Raised by screen-driving tools while a human holds the lease."""


@dataclass
class Lease:
    holder: str = AGENT
    viewer_id: Optional[str] = None
    since: float = field(default_factory=time.time)
    reason: str = ""
    epoch: int = 0
    screen: Optional[str] = None  # runtime.screen_instance() at the takeover; None = not known

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def public_view(lease: Lease) -> dict[str, object]:
    """The lease as anything outside the gateway may see it (RPC results, the ``display.lease`` broadcast,
    the CLI): the holder's viewer id is a capability — whoever presents it co-drives or releases the lease —
    so it is replaced by a short hash the holder can match against its own id to know it is in control."""
    d = lease.as_dict()
    del d["screen"]  # names a process or container of this host, and no client uses it
    d["viewer_id"] = None
    d["viewer_hash"] = hashlib.sha256(lease.viewer_id.encode()).hexdigest()[:12] if lease.viewer_id else None
    return d


_lock = threading.Condition()
_listeners: list[Callable[[str, Lease], None]] = []


def _path(profile_key: Optional[str]) -> Path:
    """``profile_key`` is the HERMES_HOME path of the profile whose lease is meant (the RFB bridge
    serves several profiles from one process); ``None`` means the current profile."""
    home = Path(profile_key) if profile_key else get_hermes_home()
    return home / "bot-desktop" / "lease.json"


def _read(path: Path) -> Lease:
    """No file = fresh profile, agent holds. A file that exists but cannot be parsed is a torn write
    or tampering: fail CLOSED (human holds) — an unreadable lease must never let the agent act on a
    screen a human may be using; the next successful write repairs it."""
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return Lease()
    except (OSError, UnicodeDecodeError):
        return Lease(holder=HUMAN, viewer_id="unreadable-lease", reason="lease file unreadable")
    try:
        data = json.loads(raw)
    except ValueError:
        data = None
    if not isinstance(data, dict) or data.get("holder") not in (AGENT, HUMAN):
        return Lease(holder=HUMAN, viewer_id="unreadable-lease", reason="lease file corrupt")
    try:
        return Lease(**{k: v for k, v in data.items() if k in Lease.__dataclass_fields__})
    except TypeError:
        return Lease(holder=HUMAN, viewer_id="unreadable-lease", reason="lease file corrupt")


def _private_dir(path: Path) -> None:
    """``bot-desktop/`` owner-only even when the lease is the first thing written there (a takeover can be
    recorded before start() ever ran, and the umask would otherwise leave it 0755)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    secure_parent_dir(path)
    if path.parent.parent.name == "bot-screens":
        os.chmod(path.parent.parent, 0o700)


def _open_private(path: str | bytes | os.PathLike, flags: int) -> int:
    """``open(..., opener=_open_private)``: the file is created 0600 regardless of the umask."""
    return os.open(path, flags, 0o600)


def _write(path: Path, lease: Lease) -> None:
    _private_dir(path)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8", opener=_open_private) as fh:
        fh.write(json.dumps(lease.as_dict()))
    retry_held(lambda: os.replace(tmp, path))  # Windows refuses it while a reader has the file open


class _locked:
    """Cross-process critical section over the lease file (a lock on a sibling file)."""

    def __init__(self, path: Path):
        self._lockfile = path.with_suffix(".lock")
        self._fh = None

    def __enter__(self):
        if not _FILE_LOCKS:
            return self
        _private_dir(self._lockfile)
        self._fh = open(self._lockfile, "a+", encoding="utf-8", opener=_open_private)
        try:
            lock_fd(self._fh.fileno(), wait=True)
        except BaseException:
            self._fh.close()
            raise
        return self

    def __exit__(self, *exc):
        if self._fh is None:
            return
        unlock_fd(self._fh.fileno())
        self._fh.close()


def _binding_path(profile_key: Optional[str]) -> Path:
    return _path(profile_key).with_name("screen.json")


def binding(profile_key: Optional[str] = None) -> Optional[ScreenBinding]:
    """Return the profile's screen binding, or raise when its file is unknown."""
    path = _binding_path(profile_key)
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise RuntimeError("screen binding is unreadable") from exc
    screen = data.get("screen") if isinstance(data, dict) else None
    if (not isinstance(data, dict) or not isinstance(data.get("provider"), str) or not data["provider"]
            or (screen is not None and (not isinstance(screen, str) or not screen))):
        raise RuntimeError("screen binding is corrupt")
    return ScreenBinding(data["provider"], screen)


def _shared_path(name: str) -> Path:
    from gateway.status import _get_lock_dir  # health: allow PLC0415 -- ~65 ms import (measured) that only a shared screen needs; lease is imported by every browser and tool admission
    key = hashlib.sha256(name.encode("utf-8")).hexdigest()
    return _get_lock_dir() / "bot-screens" / key / "lease.json"


def _path_for(profile_key: Optional[str], current: Optional[ScreenBinding]) -> Path:
    return _path(profile_key) if current is None or current.screen is None else _shared_path(current.screen)


def lease_path(profile_key: Optional[str] = None) -> Path:
    """Return the currently authoritative private or shared lease path."""
    try:
        return _path_for(profile_key, binding(profile_key))
    except RuntimeError:
        return _path(profile_key)


def _to_agent(lease: Lease) -> None:
    lease.holder, lease.viewer_id, lease.since, lease.reason = AGENT, None, time.time(), ""
    lease.screen = None


def _clear_private(path: Path, lease: Lease) -> None:
    _to_agent(lease)
    lease.epoch += 1
    _write(path, lease)


def _carry_private_takeover(profile_key: Optional[str], screen: str, new: Optional[ScreenBinding]) -> None:
    """Move a human-held private record to the shared one. The order is what keeps the agent out if we
    crash (or a reader looks) half way: shared record, then the binding (``new``, None when unchanged),
    then the private record. The caller holds the private lock."""
    private, target = _path(profile_key), _shared_path(screen)
    with _locked(target):
        held, shared = _read(private), _read(target)
        if shared.holder != HUMAN:
            shared.holder, shared.viewer_id = HUMAN, held.viewer_id
            shared.since, shared.reason, shared.screen = held.since, held.reason, PROVIDER_SCREEN
            shared.epoch += 1
            _write(target, shared)
        if new is not None:
            _write_binding(profile_key, new)
        _clear_private(private, held)


def bind_screen(provider: str, screen: Optional[str], *, profile_key: Optional[str] = None) -> None:
    """Bind the profile to a screen without admitting it during a human handoff."""
    if not provider or not isinstance(provider, str) or (
            screen is not None and (not screen or not isinstance(screen, str))):
        raise ValueError("provider and screen must be non-empty strings (screen may be None)")
    if screen is not None and not _FILE_LOCKS:
        raise RuntimeError("this system's Python has no file locks, so Hermes processes cannot share one "
                           "takeover on a shared screen")
    new = ScreenBinding(provider, screen)
    private = _path(profile_key)
    key = hermes_home_key(profile_key) if profile_key else hermes_home_key()
    # Unchanged is the common case (every agent action) and must only read. Safe without the lock: the
    # binding is read before the private record, as in ``_records``, and a carry writes the binding before
    # it clears the private record. So a carry in progress shows either another binding or a human-held
    # private record, and both take the locked path below, which waits for it. Anything else we see is
    # already complete, and a rebind that follows simply happens after this call.
    try:
        unchanged = binding(profile_key) == new
    except RuntimeError:
        unchanged = False
    if unchanged and (screen is None or _read(private).holder != HUMAN):
        return
    with _locked(private):
        try:
            old = binding(profile_key)
        except RuntimeError:
            old = None
        # A private takeover left behind (crash, or an older process) is carried even when nothing changes.
        carry = screen is not None and _read(private).holder == HUMAN
        if old == new:
            if not carry:
                return
            _carry_private_takeover(profile_key, screen, None)
        elif old is not None and old.screen is not None:
            with _locked(_shared_path(old.screen)):
                if old.screen != screen and _read(_shared_path(old.screen)).holder == HUMAN:
                    raise RuntimeError("hand control back first before leaving a shared screen")
                _write_binding(profile_key, new)
        elif carry:
            _carry_private_takeover(profile_key, screen, new)
        else:
            _write_binding(profile_key, new)
    with _lock:
        _lock.notify_all()
    _notify(key, get(profile_key))


def _write_binding(profile_key: Optional[str], current: ScreenBinding) -> None:
    path = _binding_path(profile_key)
    _private_dir(path)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8", opener=_open_private) as fh:
        fh.write(json.dumps({"provider": current.provider, "screen": current.screen}))
    retry_held(lambda: os.replace(tmp, path))  # Windows refuses it while a reader has the file open


def _remove_binding(profile_key: Optional[str]) -> None:
    """The caller holds the private lock. A person left in the private record was last on the provider's screen,
    wherever they took over. The record says so before the binding goes, or core's next screen could end it."""
    private = _path(profile_key)
    held = _read(private)
    if held.holder == HUMAN and held.screen != PROVIDER_SCREEN:
        held.screen = PROVIDER_SCREEN
        _write(private, held)
    retry_held(lambda: _binding_path(profile_key).unlink(missing_ok=True))


def unbind_screen(*, profile_key: Optional[str] = None) -> None:
    """Remove a provider binding only when its shared screen is agent-held."""
    private = _path(profile_key)
    key = hermes_home_key(profile_key) if profile_key else hermes_home_key()
    with _locked(private):
        current = binding(profile_key)
        if current is None:
            return
        if current.screen is not None:
            shared = _shared_path(current.screen)
            with _locked(shared):
                if _read(shared).holder == HUMAN:
                    raise RuntimeError("hand control back first before leaving a shared screen")
                _remove_binding(profile_key)
        else:
            _remove_binding(profile_key)
    with _lock:
        _lock.notify_all()
    _notify(key, get(profile_key))


def same_screen(a: str, b: str) -> bool:
    """Compare profiles by the normalized lease record that controls each screen."""
    key_a, key_b = hermes_home_key(a), hermes_home_key(b)
    if key_a == key_b:
        return True
    try:
        left, right = binding(key_a), binding(key_b)
    except RuntimeError:
        return False
    return bool(left and right and left.screen and right.screen and left.screen == right.screen)


def _records(profile_key: Optional[str], *,
             host: bool = False) -> tuple[Optional[ScreenBinding], Lease, dict[str, Lease]]:
    """The profile's binding, its private record and the shared ones that apply (its screen's, then the
    host's when ``host``), keyed by screen name, all from one moment. Raises RuntimeError when the
    binding is unknown or keeps changing.

    Readers take no lock and create nothing, so this order is the safety argument; do not change it. Read
    the binding, then the private record, then the shared one, then the host one, then the binding again.
    Every carry writes the shared record, then the binding, and only then clears the private record, so a
    reader that finds the private record already cleared also finds the shared takeover or sees the
    binding change and starts again."""
    for _ in range(5):
        first = binding(profile_key)
        private = _read(_path(profile_key))
        names = [first.screen] if first and first.screen else []
        if host:
            names.append(HOST_SCREEN)
        shared = {name: _read(_shared_path(name)) for name in dict.fromkeys(names)}
        if binding(profile_key) == first:
            return first, private, shared
    raise RuntimeError("screen binding changed repeatedly")


def record_files(profile_key: Optional[str] = None, *,
                 host: bool = False) -> Optional[tuple[str, Optional[dict[str, Any]], tuple[str, ...]]]:
    """What ``_records`` reads, for a process that cannot import Hermes: the binding file, what it holds now
    (None when unbound) and the record files in reading order. The agent has the screen only while the binding
    is unchanged and every record says so. None when the binding is unknown."""
    try:
        bound = binding(profile_key)
    except RuntimeError:
        return None
    paths = [_path(profile_key), _path_for(profile_key, bound)] + ([_shared_path(HOST_SCREEN)] if host else [])
    return (os.path.abspath(_binding_path(profile_key)), asdict(bound) if bound else None,
            tuple(dict.fromkeys(os.path.abspath(path) for path in paths)))


def private_holds(profile_key: Optional[str] = None) -> bool:
    """Whether the profile's own private record is human-held, whatever its screen binding says. A shared
    takeover is a fact about the screen; a headless browser only cares about its profile's own record."""
    return _read(_path(profile_key)).holder == HUMAN


def _effective(private: Lease, shared: Optional[Lease]) -> Lease:
    """The lease that decides control: the shared record, unless only a private takeover (left by an older
    process or a crash) holds a human."""
    return private if shared is None or (shared.holder == AGENT and private.holder == HUMAN) else shared


def agent_admission(profile_key: Optional[str] = None, *, drives_host: bool) -> Admission:
    """Return stable epochs for all applicable records, or refuse human-held control."""
    try:
        _, private, shared = _records(profile_key, host=drives_host)
    except RuntimeError as exc:
        raise HumanHasControl(HUMAN_CONTROL_MESSAGE) from exc
    records = {"private:" + hermes_home_key(profile_key): private,
               **{"shared:" + name: value for name, value in shared.items()}}
    if any(value.holder == HUMAN for value in records.values()):
        raise HumanHasControl(HUMAN_CONTROL_MESSAGE)
    return Admission(tuple(sorted((label, value.epoch) for label, value in records.items())))


def get(profile_key: Optional[str] = None) -> Lease:
    """The lease that decides control for this profile, failing closed when its screen is unknown."""
    return get_with_screen(profile_key)[0]


def get_with_screen(profile_key: Optional[str] = None) -> tuple[Lease, Optional[ScreenBinding]]:
    """``get()`` plus the screen that lease is about (``UNKNOWN_SCREEN`` when it cannot be read). A viewer
    stream compares it with the screen it dialled: a profile can move while the stream stays open."""
    try:
        bound, private, shared = _records(profile_key)
    except RuntimeError as exc:
        return Lease(holder=HUMAN, viewer_id="unreadable-screen", reason=str(exc)), UNKNOWN_SCREEN
    return _effective(private, next(iter(shared.values()), None)), bound


def on_change(listener: Callable[[str, Lease], None]) -> Callable[[], None]:
    """Subscribe to lease transitions made IN THIS PROCESS (the gateway broadcasts them to Desktop
    clients). Transitions made by another process are observed by reading, not by callback."""
    with _lock:
        _listeners.append(listener)

    def _off() -> None:
        with _lock:
            if listener in _listeners:
                _listeners.remove(listener)
    return _off


def _notify(key: str, lease: Lease) -> None:
    # Snapshot under the lock: a viewer disconnecting on another thread runs unsubscribe()
    # concurrently with this loop; removing an entry from the live list mid-iteration skips
    # the next listener, and a still-connected viewer misses the lease transition.
    with _lock:
        listeners = list(_listeners)
    for cb in listeners:
        try:
            cb(key, lease)
        except Exception:  # a broken subscriber must not wedge the handoff
            pass


def _mutate_record(path: Path, mutate: Callable[[Lease], bool]) -> tuple[Lease, bool]:
    lease = _read(path)
    changed = mutate(lease)
    if changed:
        lease.epoch += 1
        _write(path, lease)
    return lease, changed


def _transition(profile_key: Optional[str], mutate: Callable[[Lease], bool], *,
                clears_private: Optional[Callable[[Lease, bool], bool]] = None,
                on_screen: Any = _ANY_SCREEN) -> Lease:
    """Apply ``mutate`` to the record that decides control. On a shared screen a human-held private record
    may remain (crash, older process); ``clears_private(private, moved)`` says whether this call may clear
    it, ``moved`` being whether ``mutate`` changed the shared record. ``on_screen`` (a binding, or None for
    an unbound profile) makes the call a no-op once the profile is on another screen. Locks: private, then
    shared."""
    key = hermes_home_key(profile_key) if profile_key else hermes_home_key()
    private = _path(profile_key)
    with _locked(private):
        # Every writer of the binding holds this lock, so reading it here cannot race a rebind.
        try:
            current = binding(profile_key)
        except RuntimeError as exc:
            raise RuntimeError("screen binding is unknown") from exc
        if on_screen is not _ANY_SCREEN and current != on_screen:
            logger.info("bot-desktop lease: change ignored, the profile moved to another screen")
            return get(profile_key)
        if current is None or current.screen is None:
            lease, changed = _mutate_record(private, mutate)
        else:
            shared = _shared_path(current.screen)
            with _locked(shared):
                lease, changed = _mutate_record(shared, mutate)
                held = _read(private)
                if (clears_private and held.holder == HUMAN and lease.holder == AGENT
                        and clears_private(held, changed)):
                    _clear_private(private, held)  # after the shared record: see _records
                    changed = True
                lease = _effective(held, lease)
    if changed:
        _announce(key, lease)
    return lease


def _announce(key: str, lease: Lease) -> None:
    with _lock:
        _lock.notify_all()
    _notify(key, lease)


def acquire(viewer_id: str, *, profile_key: Optional[str] = None, reason: str = "",
            screen: Optional[str] = None) -> Lease:
    """Human ``viewer_id`` takes control. Last writer wins: a second viewer evicts the first, and the
    RFB bridge closes the evicted socket so its UI drops to view-only. ``screen`` names the running screen
    (``runtime.screen_instance()``), None when there is none or it cannot be told."""
    def _m(lease: Lease) -> bool:
        if lease.holder == HUMAN and lease.viewer_id == viewer_id and screen in (None, lease.screen):
            return False  # already theirs: no epoch bump, `since` and the reason on screen stay put
        # The agent's ask ("please log in to X") stays as the takeover reason: the human needs it
        # on screen WHILE they act, not only before they clicked Take over.
        lease.holder, lease.viewer_id, lease.since = HUMAN, viewer_id, time.time()
        lease.reason, lease.screen = reason or "", screen
        return True
    return _transition(profile_key, _m)


def release(viewer_id: Optional[str] = None, *, profile_key: Optional[str] = None,
            unless_human: bool = False, epoch: Optional[int] = None, screen: Any = _ANY_SCREEN) -> Lease:
    """Return control to the agent. With ``viewer_id`` only that holder may release (a stale viewer
    closing its window must not yank control from the one who took over after it). ``unless_human``
    makes a bare release a no-op while any human holds: the decision is taken under the file lock,
    so a takeover racing a check-then-release cannot be silently revoked. ``epoch`` releases only the
    lease generation the caller judged: any transition since (a takeover, a hand-back and re-take by the
    same viewer) keeps the lease. ``screen`` releases only while the profile is still bound to it, so a
    viewer closing its old stream does not hand back the screen the profile moved to. Callers read the
    returned lease's holder to learn whether anything happened."""
    def _m(lease: Lease) -> bool:
        if epoch is not None and lease.epoch != epoch:
            logger.info("bot-desktop lease: release of epoch %d ignored, the lease changed since", epoch)
            return False
        if unless_human and lease.holder == HUMAN:
            logger.info("bot-desktop lease: bare release ignored, a human holds")
            return False
        if viewer_id is not None and lease.holder == HUMAN and lease.viewer_id != viewer_id:
            # Ignored, not an error: the returned lease still shows the real holder. Logged so a
            # caller that never inspects the return value leaves a trace.
            logger.info("bot-desktop lease: release by %r ignored, another viewer holds", viewer_id)
            return False
        if lease.holder == AGENT:
            # Already the agent's. Bumping the epoch here would make a legitimately admitted in-flight
            # agent action (a double-clicked Hand back, a stray CLI stop) look overtaken and get voided.
            return False
        _to_agent(lease)
        return True

    def _clears_private(held: Lease, moved: bool) -> bool:
        # Only a release entitled to the private takeover may clear it: one that just moved the shared
        # record, or a bare/own-viewer one with no epoch to judge (not `unless_human`) on an agent-held one.
        return moved or (epoch is None and not unless_human and viewer_id in (None, held.viewer_id))
    return _transition(profile_key, _m, clears_private=_clears_private, on_screen=screen)


def screen_replaced(gone: Optional[str], *, booted: Optional[float] = None) -> Lease:
    """A new screen of this profile is about to start. ``gone`` names the earlier screen proven to have ended,
    ``booted`` is when the only machine that can have hosted one started; None = not known. A human's lease goes
    back to the agent only when it was taken on that screen or before that boot. Any other stays, for the person
    to hand back or take over again: not seeing their screen from here does not prove that it ended.
    The agent's own lease gets a fresh ``since`` and keeps its epoch: the action whose tool call is starting
    this screen was admitted under it, and a new epoch would refuse that action as overtaken.

    A profile bound to a provider keeps its lease as it is: a tool's sandbox screen starts beside the provider's
    screen, and the lease is about the provider's."""
    key, path = hermes_home_key(), _path(None)
    with _locked(path):
        lease = _read(path)
        try:
            bound = binding() is not None
        except RuntimeError:
            bound = True  # which screen the person is on is unknown, so nothing proves that it ended
        if bound:
            return lease
        dropped = lease.holder == HUMAN
        # Not on this machine, or not known to be: its boot says nothing.
        elsewhere = str(lease.screen or "").startswith((SANDBOX, PROVIDER_SCREEN))
        older = (booted is not None and not elsewhere and isinstance(lease.since, (int, float))
                 and lease.since < booted)
        if dropped and not older and (gone is None or lease.screen != gone):
            return lease
        lease = Lease(epoch=lease.epoch + int(dropped))
        _write(path, lease)
    if dropped:
        logger.info("bot-desktop lease: the screen a human controlled is gone; the new one starts with the agent")
        _announce(key, lease)
    return lease


def human_holds(profile_key: Optional[str] = None) -> bool:
    return get(profile_key).holder == HUMAN


def viewer_may_send_input(viewer_id: str, *, profile_key: Optional[str] = None) -> bool:
    lease = get(profile_key)
    return lease.holder == HUMAN and lease.viewer_id == viewer_id


def assert_agent_may_act(profile_key: Optional[str] = None) -> Lease:
    """The lease as of now, or ``HumanHasControl``. Callers keep the returned ``epoch`` and compare it
    with ``get().epoch`` after an admitted action: a change means a human took over mid-flight."""
    lease = get(profile_key)
    if lease.holder == HUMAN:
        raise HumanHasControl(HUMAN_CONTROL_MESSAGE)
    return lease
