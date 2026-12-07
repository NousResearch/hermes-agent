"""Lease transitions made by ANOTHER process reach `hermes serve` clients as ``display.lease``.

The agent lives in whatever process hosts it (messaging gateway, ``hermes chat``, a cron worker);
``lease.on_change`` is in-process only, so the serve backend must notice the file move itself.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _other_process(home: Path, stmt: str) -> None:
    env = {**os.environ, "HERMES_HOME": str(home)}
    subprocess.run(
        [sys.executable, "-c", f"import sys; sys.path.insert(0, {str(REPO)!r}); "
         f"from bots.desktop import lease; {stmt}"],
        cwd=str(REPO), env=env, check=True, timeout=60, stdin=subprocess.DEVNULL)


def _wait_for(pred, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.05)
    return pred()


def _serialize_polls(server, monkeypatch) -> None:
    """The process-wide watcher thread runs the same poll passes every 0.5 s that these tests drive by
    hand. A pass is check-mark → snapshot → broadcast, so a watcher pass that claims a transition first
    broadcasts it only after its (slow, under load) snapshot — past the test's assert, which saw an
    unchanged mark and no event. One lock around every pass (the thread resolves these names from the
    server globals on each tick) makes a hand-driven poll return only once any claimed transition is out."""
    lock = threading.Lock()
    for name in ("_poll_lease_files", "_poll_runtime_files"):
        def locked(real=getattr(server, name)) -> None:
            with lock:
                real()
        monkeypatch.setattr(server, name, locked)


def _watching(server, home: Path, monkeypatch) -> list:
    from hermes_constants import hermes_home_key
    events: list = []
    # Before the home is watched: no pass that can see it runs unlocked.
    _serialize_polls(server, monkeypatch)
    monkeypatch.setattr(server, "_broadcast_global_event", lambda ev, payload=None: events.append((ev, payload)))
    monkeypatch.setattr(server, "_hermes_home", str(home))
    server._ensure_lease_watcher()
    assert _wait_for(lambda: hermes_home_key(home) in server._lease_epochs), "watcher never seeded the home"
    return events


def _lease_events(events, **want):
    return [p for ev, p in events if ev == "display.lease" and all(p["lease"].get(k) == v for k, v in want.items())]


def test_takeover_in_another_process_is_broadcast(tmp_path, monkeypatch):
    from tui_gateway import server
    from hermes_constants import hermes_home_key
    home = tmp_path / "home"
    home.mkdir()
    events = _watching(server, home, monkeypatch)

    _other_process(home, 'lease.acquire("cli-viewer", reason="probe")')

    assert _wait_for(lambda: _lease_events(events, reason="probe")), events
    (payload,) = _lease_events(events, reason="probe")
    assert payload["profile_key"] == hermes_home_key(home)


def test_release_in_another_process_is_broadcast_and_local_transition_not_duplicated(tmp_path, monkeypatch):
    from tui_gateway import server
    from bots.desktop import lease
    home = tmp_path / "home"
    home.mkdir()
    events = _watching(server, home, monkeypatch)
    server._install_lease_listener()  # what display.status does: in-process transitions broadcast here

    lease.acquire("viewer-1", profile_key=str(home))
    assert _wait_for(lambda: _lease_events(events, holder="human"))
    before = len(events)
    server._poll_lease_files()  # the file moved too, but the watcher saw that epoch locally: no re-broadcast
    assert len(events) == before

    _other_process(home, 'lease.release("viewer-1")')

    assert _wait_for(lambda: _lease_events(events, holder="agent")), events
    assert len(_lease_events(events, holder="agent")) == 1


def test_screen_started_or_stopped_by_another_process_is_broadcast_as_status(tmp_path, monkeypatch):
    """A start/stop made by the CLI or gateway process must reach an open Desktop: the portal's
    status was otherwise one-shot (fetched once, then only lease events)."""
    from tui_gateway import server

    home = tmp_path / "home"
    (home / "bot-desktop").mkdir(parents=True)
    events = _watching(server, home, monkeypatch)
    server._poll_runtime_files()  # seed
    assert not [e for e in events if e[0] == "display.status"]

    # what runtime.start() publishes from another process: launcher.pid then env
    (home / "bot-desktop" / "launcher.pid").write_text("424242 1.5", encoding="utf-8")
    (home / "bot-desktop" / "env").write_text("DISPLAY=:77\n", encoding="utf-8")
    server._poll_runtime_files()
    statuses = [p for e, p in events if e == "display.status"]
    assert statuses and statuses[-1]["profile_key"] == str(home)

    (home / "bot-desktop" / "env").unlink()  # stop() from the other process
    server._poll_runtime_files()
    assert len([e for e in events if e[0] == "display.status"]) == 2
    assert [p for e, p in events if e == "display.status"][-1]["running"] is False


def test_launcher_dying_without_touching_its_files_is_broadcast_as_stopped(tmp_path, monkeypatch):
    """Xvnc/the launcher crashing leaves env and launcher.pid exactly as they were, so a watcher keyed
    on mtimes alone never told the Desktop the screen was gone. The mark must include liveness."""
    import psutil
    from tui_gateway import server

    home = tmp_path / "home"
    (home / "bot-desktop").mkdir(parents=True)
    launcher = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], stdin=subprocess.DEVNULL)
    try:
        born = psutil.Process(launcher.pid).create_time()
        (home / "bot-desktop" / "launcher.pid").write_text(f"{launcher.pid} {born!r}", encoding="utf-8")
        (home / "bot-desktop" / "env").write_text("DISPLAY=:77\n", encoding="utf-8")
        events = _watching(server, home, monkeypatch)
        server._poll_runtime_files()  # seed: running
        server._poll_runtime_files()
        assert not [e for e in events if e[0] == "display.status"], "unchanged state was re-broadcast"

        launcher.kill()
        launcher.wait(5)
        server._poll_runtime_files()
        server._poll_runtime_files()
        statuses = [p for e, p in events if e == "display.status"]
        assert len(statuses) == 1 and statuses[0]["running"] is False, statuses
    finally:
        if launcher.poll() is None:
            launcher.kill()
            launcher.wait(5)


def test_screen_start_and_stop_reach_the_models_turn_notes(tmp_path, monkeypatch):
    """#125830: a screen started/stopped mid-session must reach the model without waiting for a
    prompt rebuild — the watcher stages the Bot Screen line as a one-shot per-turn note on every
    live session of THAT profile. The staged note is consumed on the next turn
    (``agent/turn_context.py``), so only its presence here is asserted."""
    import psutil
    from tui_gateway import server

    home = tmp_path / "home"
    (home / "bot-desktop").mkdir(parents=True)
    events = _watching(server, home, monkeypatch)

    class _Agent:  # a plain object: MagicMock would auto-create the note attribute
        _gateway_turn_context_notes = ""

    agent, other = _Agent(), _Agent()
    server._sessions["ws-a"] = {"agent": agent, "profile_home": str(home), "transport": server._detached_ws_transport}
    other_home = tmp_path / "other"
    other_home.mkdir()
    server._sessions["ws-b"] = {"agent": other, "profile_home": str(other_home), "transport": server._detached_ws_transport}
    # the stub "launcher": a real live process with matching create_time, like runtime.start() records
    launcher = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], stdin=subprocess.DEVNULL)
    try:
        server._poll_runtime_files()  # seed: stopped
        assert not getattr(agent, "_gateway_turn_context_notes", "")

        born = psutil.Process(launcher.pid).create_time()
        (home / "bot-desktop" / "launcher.pid").write_text(f"{launcher.pid} {born!r}", encoding="utf-8")
        (home / "bot-desktop" / "env").write_text("DISPLAY=:77\n", encoding="utf-8")
        server._poll_runtime_files()
        note = getattr(agent, "_gateway_turn_context_notes", "")
        assert "Bot Screen" in note and "display :77" in note and "RUNNING" in note, note
        assert not getattr(other, "_gateway_turn_context_notes", ""), "another profile's session was told"

        (home / "bot-desktop" / "env").unlink()  # stop() from another process
        server._poll_runtime_files()
        note = getattr(agent, "_gateway_turn_context_notes", "")
        assert "no longer running" in note, note
        assert [e for e in events if e[0] == "display.status"]  # the broadcast still happened
    finally:
        with server._sessions_lock:
            server._sessions.pop("ws-a", None)
            server._sessions.pop("ws-b", None)
        if launcher.poll() is None:
            launcher.kill()
            launcher.wait(5)



def _scoped_polls(server, homes, **globals_):
    """The two poll bodies over ``homes`` in that order (the first is the launch home), rebound onto
    a private copy of the server's globals: the process-wide watcher thread an earlier test started
    keeps its own, and the idle-stop pass runs on every call."""
    from tui_gateway.method_ctx import rebind
    for home in homes:
        (home / "bot-desktop").mkdir(parents=True, exist_ok=True)
    g = {**vars(server), "_hermes_home": str(homes[0]), "_watched_lease_homes": lambda: list(homes),
         "_runtime_marks": {}, "_IDLE_CHECK_S": float("-inf"),
         "_broadcast_global_event": lambda *args, **kwargs: None,
         "_notify_agents_of_screen_change": lambda *args, **kwargs: None, **globals_}
    return g, rebind(server._poll_runtime_files, g), rebind(server._poll_idle_screens, g)


def _probe(name, seen, fail_in=None):
    """Stands in for a runtime probe: records the home and SSH user each call from the test's own
    thread runs under, then raises when that home is ``fail_in``."""
    from hermes_constants import get_hermes_home
    from terminal_backends.terminal_scope import terminal_env
    caller = threading.current_thread()

    def record(*args, **kwargs):
        if threading.current_thread() is not caller:
            return
        home = Path(get_hermes_home()).resolve()
        seen.append((name, home, terminal_env("TERMINAL_SSH_USER")))
        if fail_in is not None and home == fail_in.resolve():
            raise RuntimeError("terminal policy refused")
    return record


def _served(tmp_path, name, user=None):
    home = tmp_path / name
    home.mkdir()
    login = f", ssh_user: {user}" if user else ""
    (home / "config.yaml").write_text(f"terminal: {{backend: ssh, ssh_host: box.invalid{login}}}\n", encoding="utf-8")
    return home.resolve()


def test_pollers_probe_a_served_profile_under_its_own_terminal_policy(tmp_path, monkeypatch):
    """Regression for #143816: the status and idle-stop pollers bound only a served profile's
    HERMES_HOME, so its screen was probed through the launch profile's terminal policy (its SSH
    login, its forwarded secrets). Single-profile, the launch home keeps the live launch env, and
    polling leaves it unfrozen."""
    from hermes_constants import get_process_hermes_home
    from bots.desktop import runtime
    from tui_gateway import launch_profile_policy, server

    launch, served = Path(get_process_hermes_home()).resolve(), _served(tmp_path, "served", "served-user")
    _, status, idle = _scoped_polls(server, [launch, served])
    monkeypatch.setenv("TERMINAL_SSH_USER", "launch-user")  # the launch profile's env-only policy
    monkeypatch.setattr(launch_profile_policy, "_snapshot", None)
    seen: list = []
    monkeypatch.setattr(runtime, "_launcher_pid", _probe("status", seen))
    monkeypatch.setattr(runtime, "stop_if_idle", _probe("idle", seen))

    status()
    idle()

    assert seen == [("status", launch, "launch-user"), ("status", served, "served-user"),
                    ("idle", launch, "launch-user"), ("idle", served, "served-user")]
    assert launch_profile_policy._snapshot is None


def test_pollers_route_by_the_pinned_launch_home_when_multiplexing(tmp_path, monkeypatch):
    """Multiplexing, with a host mirroring the served home into HERMES_HOME: the served home is still
    probed as itself, so a login it leaves unset is not filled from the launch env, and the launch
    home runs under the launch env frozen at activation."""
    import hermes_constants
    from agent.secret_scope import reset_multiplex_context, set_multiplex_context
    from bots.desktop import runtime
    from tui_gateway import launch_profile_policy, server

    launch, served = Path(hermes_constants.get_process_hermes_home()).resolve(), _served(tmp_path, "served")
    _, status, idle = _scoped_polls(server, [launch, served])
    monkeypatch.setattr(hermes_constants, "_PINNED_PROCESS_HERMES_HOME", str(launch))
    monkeypatch.setattr(launch_profile_policy, "_snapshot", {**os.environ, "TERMINAL_SSH_USER": "launch-user"})
    monkeypatch.setenv("TERMINAL_SSH_USER", "drifted-user")
    monkeypatch.setenv("HERMES_HOME", str(served))  # the host's mirror
    seen: list = []
    monkeypatch.setattr(runtime, "_launcher_pid", _probe("status", seen))
    monkeypatch.setattr(runtime, "stop_if_idle", _probe("idle", seen))

    token = set_multiplex_context(True)
    try:
        status()
        idle()
    finally:
        reset_multiplex_context(token)

    assert seen == [("status", launch, "launch-user"), ("status", served, ""),
                    ("idle", launch, "launch-user"), ("idle", served, "")]


def test_one_profiles_failed_poll_leaves_the_next_polled(tmp_path, monkeypatch):
    """A served profile whose scope or probe fails (an unreadable ``.env``, a refused terminal policy)
    is skipped for that pass, and the home after it is still polled."""
    from hermes_constants import hermes_home_key
    from bots.desktop import runtime
    from tui_gateway import server

    launch, broken, healthy = (tmp_path / name for name in ("launch", "broken", "healthy"))
    g, status, idle = _scoped_polls(server, [launch, broken, healthy])
    seen: list = []
    monkeypatch.setattr(runtime, "_launcher_pid", _probe("status", seen, fail_in=broken))
    monkeypatch.setattr(runtime, "stop_if_idle", _probe("idle", seen, fail_in=broken))

    status()
    idle()

    assert [(name, home) for name, home, _ in seen] == [
        (name, home.resolve()) for name in ("status", "idle") for home in (launch, broken, healthy)]
    assert set(g["_runtime_marks"]) == {hermes_home_key(launch), hermes_home_key(healthy)}  # broken's is retried


def test_a_failed_snapshot_is_retried_on_the_next_pass(tmp_path, monkeypatch):
    """A changed mark is recorded only once its snapshot is taken: a snapshot that fails is taken
    again on the next pass, and the change is broadcast once."""
    from bots.desktop import runtime
    from tui_gateway import server

    home = tmp_path / "home"
    events: list = []
    attempts: list = []

    def snapshot():
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("sandbox unreachable")
        return {"running": True}

    _, status, _ = _scoped_polls(server, [home], _display_snapshot=snapshot,
                                 _broadcast_global_event=lambda event, payload=None: events.append((event, payload)))
    monkeypatch.setattr(runtime, "_launcher_pid", lambda: None)
    status()  # seed
    (home / "bot-desktop" / "env").write_text("DISPLAY=:77\n", encoding="utf-8")

    status()  # the snapshot fails
    assert events == []
    status()  # retried

    assert len(attempts) == 2
    assert events == [("display.status", {"running": True})]
