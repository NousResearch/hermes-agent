"""Per-profile app access: ``computer_use.app_access: {<app>: read}`` lets the agent see an app but never drive it.

The boundary is enforced in Hermes's own computer_use dispatch (not a UI hint): every input action aimed at a
read-only app is refused before the approval prompt and before the backend sees it, and an input action with no
known target fails closed while any read-only rule exists. Narrowing applies to the running session at once;
widening only takes effect on a new computer-use runtime (released session), so a config edit cannot loosen a
session that was started under a read-only rule. Rules live in each profile's own config.yaml.
"""

import json

import pytest

from tests.computer_use_fakes import NoopBackend, reset_backend
from tools.computer_use import tool


class _TargetingBackend(NoopBackend):
    """Keeps the sticky target like the real backend: capture(app=) / focus_app set it."""

    _last_app = None

    def capture(self, mode=None, app=None, **kw):
        self._last_app = app or self._last_app
        return NoopBackend.capture(self, mode=mode, app=app, **kw)


def _write_rules(home, rules):
    home.mkdir(parents=True, exist_ok=True)
    body = "computer_use:\n  app_access:\n" + "".join(f"    {app}: {mode}\n" for app, mode in rules.items()) if rules else "{}\n"
    (home / "config.yaml").write_text(body, encoding="utf-8")


@pytest.fixture
def rig(tmp_path, monkeypatch):
    backends, approvals = [], []

    def _new(mode):
        backends.append(_TargetingBackend())
        return backends[-1]

    reset_backend()
    monkeypatch.setattr(tool, "_new_backend", _new)
    monkeypatch.setattr(tool, "_request_approval", lambda action, args: approvals.append(action))

    def call(sid, action, **args):
        out = tool.handle_computer_use({"action": action, **args}, session_id=sid)
        return out if isinstance(out, dict) else json.loads(out)

    def use_home(home):
        monkeypatch.setenv("HERMES_HOME", str(home))

    yield call, backends, approvals, use_home
    reset_backend()


def _input_calls(backend):
    return [name for name, _ in backend.calls if name != "capture"]


def test_read_only_app_can_be_seen_but_not_driven(rig, tmp_path):
    call, backends, approvals, use_home = rig
    home = tmp_path / "a"
    _write_rules(home, {"Notes": "read", "Mail": "write"})  # an unsupported mode fails closed to read
    use_home(home)

    assert call("s1", "capture", app="Notes").get("error") is None
    for action, args in (("click", {"element": 1}), ("type", {"text": "hi"}), ("key", {"keys": "cmd+n"}),
                         ("set_value", {"value": "x", "element": 2}), ("scroll", {"direction": "down"}),
                         ("drag", {"from_coordinate": [1, 1], "to_coordinate": [5, 5]})):
        out = call("s1", action, **args)
        assert out.get("code") == "app_read_only", (action, out)
    assert call("s1", "focus_app", app="Notes")["code"] == "app_read_only"
    assert call("s1", "focus_app", app="Mail")["code"] == "app_read_only"
    assert _input_calls(backends[0]) == [] and approvals == []  # refused before the prompt and the backend

    assert call("s1", "capture", app="TextEdit").get("error") is None
    assert call("s1", "click", element=1).get("code") is None
    assert _input_calls(backends[0]) == ["click"]

    # No known target yet: refuse rather than guess which app the input lands in.
    assert call("s2", "click", element=1)["code"] == "app_read_only"


def test_widening_needs_new_runtime_and_profiles_keep_their_own_rules(rig, tmp_path):
    call, _, _, use_home = rig
    a, b = tmp_path / "a", tmp_path / "b"
    _write_rules(a, {})
    _write_rules(b, {"Notes": "read"})

    use_home(a)
    call("s1", "capture", app="Notes")
    assert call("s1", "click", element=1).get("code") is None

    _write_rules(a, {"Notes": "read"})  # narrowing applies to the running session immediately
    assert call("s1", "click", element=1)["code"] == "app_read_only"

    _write_rules(a, {"Notes": "interact"})  # widening does not loosen the running runtime
    refused = call("s1", "click", element=1)
    assert refused["code"] == "app_read_only" and "new" in refused["error"].lower()

    assert tool.release_computer_use_session("s1") is True  # a new runtime picks up the wider rule
    call("s1", "capture", app="Notes")
    assert call("s1", "click", element=1).get("code") is None

    use_home(b)  # the other profile keeps its own read-only rule
    call("s9", "capture", app="Notes")
    assert call("s9", "click", element=1)["code"] == "app_read_only"
