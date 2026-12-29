"""A folder on this machine cannot be picked as the workspace of a plugin backend that runs elsewhere.

``session.cwd.set`` and ``session.workspace.move`` check the picked folder on the gateway machine. For a
plugin backend whose commands run somewhere else that check says nothing: the folder is another machine's,
and the same path here is unrelated. A plugin that declares it runs on this machine, and the built-in
backends, keep the check they had.
"""

from __future__ import annotations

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


def test_moving_a_stored_chat_says_why_it_was_refused(launch_backend, registry, tmp_path, monkeypatch):
    registry.register_provider(_provider("sandbox", remote=True, container=True))
    launch_backend("sandbox")
    monkeypatch.setattr(server, "_profile_db", lambda params, **_kw: pytest.fail("the chat's folder was changed"))
    monkeypatch.setattr(server.git_probe, "branch", lambda cwd: pytest.fail("the folder was probed"))

    response = server._methods["session.workspace.move"]("r1", {"session_key": "stored", "cwd": str(tmp_path)})

    assert response["error"]["code"] == 4017
    assert "cannot be picked" in response["error"]["message"] and "sandbox" in response["error"]["message"]
