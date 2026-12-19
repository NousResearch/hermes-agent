"""Cross-process lease watcher: ``display.lease`` for transitions made OUTSIDE ``hermes serve``.

The lease (``bots.desktop.lease``) lives on disk and is changed by whatever process hosts the
agent — a ``hermes computer-use screen`` takeover from the CLI, a cron worker's release.
``lease.on_change`` only fires in the writing process, so ``methods_display``'s in-process
listener never sees those; the Desktop's hero tone and pane state stayed stale until the
pane was reopened. One daemon thread stats every served home's ``bot-desktop/lease.json`` (launch
home + ``_served_profile_homes``) every 0.5s and broadcasts the SAME ``display.lease`` payload when
the epoch moves. Bodies are rebound onto server.py's globals (method_ctx.bind_module).
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

from .method_ctx import bind_module

_LEASE_POLL_S = 0.5
_LEASE_IDLE_POLL_S = 2.0
_lease_watcher_started = threading.Event()
# profile key → last epoch broadcast or seen (in-process transitions record theirs too, so a change
# made by THIS process is not re-broadcast when its file write is noticed a tick later).
_lease_epochs: dict[str, int] = {}
_lease_mtimes: dict[str, int | None] = {}
# profile key → (env mtime, launcher.pid mtime, launcher alive): the screen's running/display
# identity. A start or stop made by another process (CLI, gateway auto-start) moves a file; a crash
# leaves both files and only flips liveness.
_runtime_marks: dict[str, tuple] = {}
_any_bot_desktop_dir = False


def _lease_event_payload(profile_key: str, lease) -> dict:
    # Same shape and the same redaction (viewer_hash, never the raw id) as the in-process broadcast.
    from bots.desktop.lease import public_view
    return {"profile_key": profile_key, "lease": public_view(lease)}


def _watched_lease_homes() -> list[Path]:
    return [Path(_hermes_home), *_served_profile_homes]


def _mtime(path: Path):
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


def _notify_agents_of_screen_change(profile_key: str, payload: dict) -> None:
    """Stage the Bot Screen line as a per-turn note on that profile's live agents (#125830).

    The system prompt is byte-stable and only rebuilt at compaction, so a screen started or
    stopped mid-session would otherwise stay unknown to the model until then. The note rides
    the one-shot user-message channel (``_gateway_turn_context_notes``, consumed by
    ``agent/turn_context.py``), landing behind the cached prefix. Sessions may hold a fresh
    agent per turn, so the note is staged on every live session of the profile, not just one.
    ``payload`` is the just-broadcast display.status snapshot (``running``/``display`` and the
    lease's public view), already read under the profile's home override."""
    from hermes_constants import hermes_home_key
    try:
        from agent.prompt_builder import bot_screen_note
        lease_view = payload.get("lease") if isinstance(payload.get("lease"), dict) else {}
        line = bot_screen_note(bool(payload.get("running")), payload.get("display"),
                               str(lease_view.get("holder") or ""))
    except Exception:
        return
    if not line:
        return
    with _sessions_lock:
        sids = [sid for sid, sess in _sessions.items() if isinstance(sess, dict) and sess.get("agent") is not None
                and hermes_home_key(sess.get("profile_home") or get_process_hermes_home()) == profile_key]
    for sid in sids:
        agent = _sessions[sid]["agent"]
        try:
            prior = getattr(agent, "_gateway_turn_context_notes", "") or ""
            agent._gateway_turn_context_notes = f"{prior}\n\n{line}" if prior else line
        except Exception:
            logger.debug("could not stage Bot Screen note on session %s", sid, exc_info=True)


def _poll_runtime_files() -> None:
    """Broadcast ``display.status`` when a home's screen started/stopped outside this process — a
    file move (start/stop by the CLI or gateway) or the launcher dying without touching its files
    (Xvnc crash: env and launcher.pid stay put, only the pid stops being live)."""
    global _any_bot_desktop_dir
    from hermes_constants import hermes_home_key, reset_hermes_home_override, set_hermes_home_override
    from bots.desktop import runtime as _bd_runtime
    found_dir = False
    for home in _watched_lease_homes():
        key = hermes_home_key(home)
        sd = home / "bot-desktop"
        sd_mtime = _mtime(sd)
        if sd_mtime is None:
            mark = (None, None, False)
            first = key not in _runtime_marks
            if _runtime_marks.get(key) == mark:
                continue
            _runtime_marks[key] = mark
            if first:
                continue
            from agent.runtime_scope import bind_profile_scope
            with bind_profile_scope(home):
                payload = _display_snapshot()
            _broadcast_global_event("display.status", payload)
            _notify_agents_of_screen_change(key, payload)
            continue
        found_dir = True
        env_mtime = _mtime(sd / "env")
        pid_mtime = _mtime(sd / "launcher.pid")
        token = set_hermes_home_override(home)
        try:
            alive = (_bd_runtime._launcher_pid() is not None) if pid_mtime is not None else False
            mark = (env_mtime, pid_mtime, alive)
            first = key not in _runtime_marks
            if _runtime_marks.get(key) == mark:
                continue
            _runtime_marks[key] = mark
            if first:  # seeding: display.status carries the current state
                continue
            payload = _display_snapshot()
        finally:
            reset_hermes_home_override(token)
        _broadcast_global_event("display.status", payload)
        _notify_agents_of_screen_change(key, payload)
    _any_bot_desktop_dir = found_dir


_IDLE_CHECK_S = 30.0
_last_idle_check = 0.0


def _poll_idle_screens() -> None:
    """Every _IDLE_CHECK_S: stop screens idle past ``bot_desktop.idle_stop_minutes`` (runtime.stop_if_idle
    holds the rules). The stop moves the runtime files, so _poll_runtime_files broadcasts display.status."""
    global _last_idle_check
    if time.monotonic() - _last_idle_check < _IDLE_CHECK_S:
        return
    _last_idle_check = time.monotonic()
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from bots.desktop import runtime as _bd_runtime
    for home in _watched_lease_homes():
        token = set_hermes_home_override(home)
        try:
            _bd_runtime.stop_if_idle()
        finally:
            reset_hermes_home_override(token)


def _poll_lease_files() -> None:
    """One pass: read a home's lease only when its file mtime moved; broadcast when the epoch did."""
    from hermes_constants import hermes_home_key
    from bots.desktop import lease as _bd_lease
    for home in _watched_lease_homes():
        key = hermes_home_key(home)
        try:
            mtime = (home / "bot-desktop" / "lease.json").stat().st_mtime_ns
        except OSError:
            mtime = None
        if mtime == _lease_mtimes.get(key, 0):
            continue
        _lease_mtimes[key] = mtime
        lease = _bd_lease.get(str(home))
        if key not in _lease_epochs:  # first sighting seeds silently: display.status carries it
            _lease_epochs[key] = lease.epoch
            continue
        if lease.epoch == _lease_epochs[key]:
            continue
        _lease_epochs[key] = lease.epoch
        _broadcast_global_event("display.lease", _lease_event_payload(key, lease))


def _ensure_lease_watcher() -> None:
    """Once per process, from the first display.* call: start the lease-file poll thread and mark
    in-process transitions as seen so they broadcast exactly once (via the in-process listener)."""
    if _lease_watcher_started.is_set():
        return
    _lease_watcher_started.set()
    from bots.desktop import lease as _bd_lease

    def _seen_locally(profile_key: str, lease) -> None:
        # methods_display's listener broadcasts in-process transitions; only then is the file
        # move ours to skip. Before display.status installed it, the poll below carries them.
        if _lease_listener_installed.is_set():
            _lease_epochs[profile_key] = lease.epoch
    _bd_lease.on_change(_seen_locally)

    def _loop() -> None:
        while True:
            try:
                _poll_runtime_files()
                if _any_bot_desktop_dir or _lease_mtimes:
                    _poll_lease_files()
                if _any_bot_desktop_dir:
                    _poll_idle_screens()
            except Exception:
                logger.debug("lease watcher poll failed", exc_info=True)
            time.sleep(_LEASE_POLL_S if _any_bot_desktop_dir else _LEASE_IDLE_POLL_S)
    threading.Thread(target=_loop, name="hermes-lease-watcher", daemon=True).start()


def register(server) -> None:
    bind_module(globals(), server, skip=("_",))
