"""``computer_use.read_only_session: true``: the explicit restricted profile mode.

Every agent built for the profile loses the shell, script and page-driving toolsets (the shared
``session_disabled_toolsets`` chokepoint, which delegate children and the tool_search bridge inherit), and
computer_use refuses every input action on every app. Turning the mode off widens nothing for a running runtime;
a profile without the key is unchanged.
"""

import json

import pytest

from tests.computer_use_fakes import NoopBackend, reset_backend
from tools.computer_use import tool
from tools.toolsets import session_disabled_toolsets


class _TargetingBackend(NoopBackend):
    _last_app = None

    def capture(self, mode=None, app=None, **kw):
        self._last_app = app or self._last_app
        return NoopBackend.capture(self, mode=mode, app=app, **kw)


def _write(home, body):
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(body, encoding="utf-8")


@pytest.fixture
def rig(tmp_path, monkeypatch):
    backends = []

    def _new(mode):
        backends.append(_TargetingBackend())
        return backends[-1]

    reset_backend()
    monkeypatch.setattr(tool, "_new_backend", _new)
    monkeypatch.setattr(tool, "_request_approval", lambda action, args: None)

    def call(sid, action, **args):
        out = tool.handle_computer_use({"action": action, **args}, session_id=sid)
        return out if isinstance(out, dict) else json.loads(out)

    yield call, backends, lambda home: monkeypatch.setenv("HERMES_HOME", str(home))
    reset_backend()


def test_read_only_session_withholds_shell_and_script_toolsets_only_for_that_profile(rig, tmp_path):
    _, _, use_home = rig
    locked, normal = tmp_path / "locked", tmp_path / "normal"
    _write(locked, "computer_use:\n  read_only_session: true\n")
    _write(normal, "{}\n")

    use_home(locked)
    disabled = session_disabled_toolsets(["web"], "cli") or []
    assert {"terminal", "code_execution", "browser"} <= set(disabled) and "web" in disabled
    assert "computer_use" not in disabled  # reading the screen stays available

    from types import SimpleNamespace

    from tools.builtin.files.tool import _handle_patch, _handle_write_file
    from tools.toolsets import agent_tool_drops

    assert {"write_file", "patch"} <= agent_tool_drops(SimpleNamespace(platform="cli"))
    target = tmp_path / "note.txt"
    target.write_text("original", encoding="utf-8")
    for out in (_handle_write_file({"path": str(target), "content": "changed"}),
                _handle_patch({"path": str(target), "old_string": "original", "new_string": "changed"})):
        assert json.loads(out)["code"] == "read_only_session"  # an already-running chat is refused at dispatch
    assert target.read_text(encoding="utf-8") == "original"

    use_home(normal)
    assert not {"terminal", "code_execution", "browser"} & set(session_disabled_toolsets(None, "cli") or [])
    assert not {"write_file", "patch"} & agent_tool_drops(SimpleNamespace(platform="cli"))


def test_read_only_session_refuses_every_input_and_widening_needs_a_new_runtime(rig, tmp_path):
    call, backends, use_home = rig
    home = tmp_path / "locked"
    _write(home, "computer_use:\n  read_only_session: true\n")
    use_home(home)

    assert call("s1", "capture", app="Notes").get("error") is None
    for action, args in (("click", {"element": 1}), ("type", {"text": "hi"}), ("key", {"keys": "ctrl+s"}),
                         ("focus_app", {"app": "AnythingElse"})):
        assert call("s1", action, **args).get("code") == "read_only_session", action
    assert call("s2", "click", element=1)["code"] == "read_only_session"  # no target yet: still this mode
    assert [n for n, _ in backends[0].calls if n != "capture"] == []

    _write(home, "{}\n")  # turned off: the running runtime stays read-only
    refused = call("s1", "click", element=1)
    assert refused["code"] == "read_only_session" and "new session" in refused["error"]

    assert tool.release_computer_use_session("s1") is True
    call("s1", "capture", app="Notes")
    assert call("s1", "click", element=1).get("code") is None
