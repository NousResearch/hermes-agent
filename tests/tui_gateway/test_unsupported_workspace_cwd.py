"""A folder on this machine cannot be picked as the workspace of a plugin backend that runs elsewhere.

``session.cwd.set`` and ``session.workspace.move`` check the picked folder on the gateway machine. For a
plugin backend whose commands run somewhere else that check says nothing: the folder is another machine's,
and the same path here is unrelated. A plugin that declares it runs on this machine, and the built-in
backends, keep the check they had.
"""

from __future__ import annotations

import contextlib
import threading

import pytest

from agent.terminal_env_provider import TerminalEnvironmentProvider
from tui_gateway import server


class _Provider(TerminalEnvironmentProvider):
    def is_available(self):
        return True

    def create_environment(self, **kwargs):
        raise NotImplementedError


def _provider(name: str, *, remote: bool, container: bool) -> TerminalEnvironmentProvider:
    return type(f"_{name.title()}", (_Provider,), {"name": name, "is_remote": remote, "is_container": container})()


@pytest.fixture
def registry():
    from agent import terminal_env_registry

    terminal_env_registry._reset_for_tests()
    yield terminal_env_registry
    terminal_env_registry._reset_for_tests()


@pytest.fixture
def launch_backend(tmp_path, monkeypatch, registry):
    """Set the launch profile's terminal backend."""
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(server, "_hermes_home", home)
    monkeypatch.delenv("TERMINAL_CWD", raising=False)
    return lambda name: monkeypatch.setenv("TERMINAL_ENV", name)


@pytest.mark.parametrize("flags", [{"remote": True, "container": True}, {"remote": True, "container": False},
                                   {"remote": False, "container": True}, None])
@pytest.mark.parametrize("folder", ["on-this-machine", "only-elsewhere"])
def test_a_backend_elsewhere_takes_no_folder_from_this_machine(launch_backend, registry, tmp_path, flags, folder):
    if flags is not None:
        registry.register_provider(_provider("sandbox", **flags))
    launch_backend("sandbox")
    picked = str(tmp_path) if folder == "on-this-machine" else "/only-elsewhere/project"

    with pytest.raises(ValueError, match="cannot be picked.*'sandbox'"):
        server._workspace_cwd(None, picked)


@pytest.mark.parametrize("backend", ["hostrunner", "modal", "local"])
def test_backends_that_keep_the_folder_check(launch_backend, registry, tmp_path, backend):
    registry.register_provider(_provider("hostrunner", remote=False, container=False))
    launch_backend(backend)

    assert server._workspace_cwd(None, str(tmp_path)) == str(tmp_path)
    with pytest.raises(ValueError, match="does not exist"):
        server._workspace_cwd(None, str(tmp_path / "missing"))


def test_the_backend_is_judged_in_the_sessions_profile(launch_backend, registry, tmp_path):
    """A provider only the session's profile loaded decides for that profile, not for the launch profile."""
    profile = tmp_path / "profiles" / "runner"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text("terminal:\n  backend: hostrunner\n", encoding="utf-8")
    registry.register_provider(_provider("hostrunner", remote=False, container=False), scope=str(profile))
    launch_backend("hostrunner")

    assert server._workspace_cwd(str(profile), str(tmp_path)) == str(tmp_path)
    with pytest.raises(ValueError, match="cannot be picked"):
        server._workspace_cwd(None, str(tmp_path))


def test_moving_a_stored_chat_is_refused_before_anything_changes(launch_backend, registry, tmp_path, monkeypatch):
    registry.register_provider(_provider("sandbox", remote=True, container=True))
    launch_backend("sandbox")
    monkeypatch.setattr(server, "_profile_db", lambda params, **_kw: pytest.fail("the chat's folder was changed"))
    monkeypatch.setattr(server.git_probe, "branch", lambda cwd: pytest.fail("the folder was probed"))

    response = server._methods["session.workspace.move"]("r1", {"session_key": "stored", "cwd": str(tmp_path)})

    assert response["error"]["code"] == 4017


@pytest.mark.parametrize("named", [False, True], ids=["launch-profile", "named-profile"])
@pytest.mark.parametrize("method", ["session.workspace.move", "session.cwd.set"])
def test_plugins_load_before_a_backend_is_refused(launch_backend, registry, tmp_path, monkeypatch, named, method):
    """Right after a restart no chat has loaded the profile's plugins: they load first, in that profile, so a
    backend that runs on this machine is not mistaken for a missing one."""
    from hermes_cli import plugins
    from hermes_constants import get_hermes_home

    launch_backend("hostrunner")
    home = tmp_path / "hermes-home"
    profile = None
    if named:
        profile = tmp_path / "profiles" / "runner"
        profile.mkdir(parents=True)
        (profile / "config.yaml").write_text("terminal:\n  backend: hostrunner\n", encoding="utf-8")
        home = profile
    monkeypatch.setattr(plugins, "discover_plugins", lambda force=False: registry.register_provider(
        _provider("hostrunner", remote=False, container=False), scope=str(get_hermes_home())))
    session = {"session_key": "chat", "profile_home": str(profile) if named else None}

    if method == "session.cwd.set":
        monkeypatch.setattr(server, "_register_session_cwd", lambda session: None)
        monkeypatch.setattr(server, "_persist_session_cwd_and_schedule_git_meta", lambda session, cwd: None)
        assert server._set_session_cwd(session, str(tmp_path)) == str(tmp_path)
    else:
        monkeypatch.setattr(server, "_profile_home", lambda name: session["profile_home"])
        # No store here: the answer after the folder was accepted.
        monkeypatch.setattr(server, "_db_unavailable_error", lambda rid, code: {"accepted": True})
        monkeypatch.setattr(server, "_persistence_for", lambda db: contextlib.nullcontext())
        monkeypatch.setattr(server, "_profile_db", lambda params, **_kw: contextlib.nullcontext())
        answer = server._methods[method]("r1", {"session_key": "stored", "cwd": str(tmp_path)})
        assert answer == {"accepted": True}
    assert registry.snapshot_registration("hostrunner", scope=str(home)) is not None


@pytest.mark.platforms("posix")
def test_the_first_plugin_load_has_the_profiles_external_secrets(launch_backend, registry, tmp_path, monkeypatch):
    """A plugin that misses its secret on the first load stays unloaded, so a folder pick that loads the
    profile's plugins first waits for the profile's secret sources."""
    from agent.secret_scope import get_secret
    from hermes_cli import plugins

    launch_backend("local")
    profile = tmp_path / "profiles" / "runner"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text(
        "terminal: {backend: hostrunner}\n"
        "secrets: {command: {enabled: true, command: 'echo CMDTEST_API_KEY=sk-test'}}\n", encoding="utf-8")

    def load_plugins(force=False):
        if get_secret("CMDTEST_API_KEY") == "sk-test":
            registry.register_provider(_provider("hostrunner", remote=False, container=False), scope=str(profile))
    monkeypatch.setattr(plugins, "discover_plugins", load_plugins)

    assert server._workspace_cwd(str(profile), str(tmp_path)) == str(tmp_path)


@pytest.mark.parametrize("turn_started", [False, True], ids=["idle", "turn-started-meanwhile"])
def test_a_slow_folder_pick_does_not_hold_up_the_connection(
        launch_backend, registry, tmp_path, monkeypatch, turn_started):
    """The first plugin load can wait on a secret helper: later requests (a stop, an approval) are still read. A
    turn that starts in that time keeps its folder and its terminal."""
    from hermes_cli import plugins

    launch_backend("hostrunner")
    loading, release, answered = threading.Event(), threading.Event(), threading.Event()
    replies = []

    def slow_load(force=False):
        loading.set()
        release.wait(30)
        registry.register_provider(_provider("hostrunner", remote=False, container=False))

    class _Client:
        def write(self, frame):
            if frame.get("id") == "pick":
                replies.append(frame)
                answered.set()
            return True

        def close(self):
            pass

    monkeypatch.setattr(plugins, "discover_plugins", slow_load)
    monkeypatch.setattr(server, "_register_session_cwd", lambda session: None)
    monkeypatch.setattr(server, "_persist_session_cwd_and_schedule_git_meta", lambda session, cwd: None)
    monkeypatch.setattr("terminal_backends.lifecycle.cleanup_vm", lambda key: None)
    monkeypatch.setattr(server, "_cwd_info", lambda session, cwd: {"cwd": cwd})
    monkeypatch.setattr(server._contracts, "check_result", lambda contract, result: None)
    session = {"session_key": "chat", "cwd": "/before", "profile_home": None}
    monkeypatch.setattr(server, "_sessions", {"live": session})
    client = _Client()
    request = {"jsonrpc": "2.0", "id": "pick", "method": "session.cwd.set",
               "params": {"session_id": "live", "cwd": str(tmp_path)}}
    reader = threading.Thread(target=server.dispatch, args=(request, client), daemon=True)

    reader.start()
    try:
        assert loading.wait(30)
        reader.join(5)
        held_up = reader.is_alive()
        session["running"] = turn_started
    finally:
        release.set()
    assert not held_up
    assert answered.wait(30)
    if turn_started:
        assert replies[0]["error"]["code"] == 4009 and session["cwd"] == "/before"
    else:
        assert replies[0]["result"]["cwd"] == session["cwd"] == str(tmp_path)


def test_no_turn_starts_while_a_folder_pick_ends_the_terminal(launch_backend, tmp_path, monkeypatch):
    """The pick stops the session's terminal. A prompt sent meanwhile waits for it instead of losing the terminal
    it just started."""
    launch_backend("local")
    moving, release = threading.Event(), threading.Event()
    seen = []
    session = {"session_key": "chat", "cwd": "/before", "profile_home": None, "history_lock": threading.Lock()}

    def persist(session, cwd):
        moving.set()
        release.wait(30)

    def turn():
        with server._session_turn_admission(session):
            session["running"] = True

    monkeypatch.setattr(server, "_register_session_cwd", lambda session: None)
    monkeypatch.setattr(server, "_persist_session_cwd_and_schedule_git_meta", persist)
    monkeypatch.setattr("terminal_backends.lifecycle.cleanup_vm", lambda key: seen.append(session.get("running")))
    pick = threading.Thread(target=server._set_session_cwd, args=(session, str(tmp_path)),
                            kwargs={"idle_only": True}, daemon=True)
    prompt = threading.Thread(target=turn, daemon=True)

    pick.start()
    try:
        assert moving.wait(30)
        prompt.start()
        prompt.join(0.5)
    finally:
        release.set()
    pick.join(30)
    prompt.join(30)
    assert seen == [None] and session["running"] is True and session["cwd"] == str(tmp_path)
