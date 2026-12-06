"""A ``/model`` naming the route the session already runs is a no-op (#161595).

Desktop sent ``slash.exec /model <current> --provider <current>`` before a new chat's first prompt: the
first slash command of a session forks the slash worker (a whole HermesCLI: plugin discovery, MCP
servers) and the live mirror then revalidated the unchanged model against the provider API, so the
first prompt waited seconds for nothing. A real switch (another model, or the same model name on
another provider) still runs through the worker and the mirror.
"""

from types import SimpleNamespace

import pytest

from tui_gateway import server


def _run(monkeypatch, session, command):
    ran = {"worker": [], "mirror": []}

    class _Worker:
        def __init__(self, *a, **k):
            self.stderr_tail = []

        def run(self, cmd):
            ran["worker"].append(cmd)
            return "switched"

        def close(self):
            pass

    from hermes_cli import config
    monkeypatch.setattr(config, "load_config", lambda: {"model": {"default": "m1", "provider": "p1"}})
    monkeypatch.setattr(server, "_sessions", {"sid": session})
    monkeypatch.setattr(server, "_sess_nowait", lambda params, rid: (session, None))
    monkeypatch.setattr(server, "_SlashWorker", _Worker)
    monkeypatch.setattr(server, "_profile_skill_command", lambda *a: False)
    monkeypatch.setattr(server, "_dispatch_plugin_in_profile_scope", lambda *a: None)
    monkeypatch.setattr(server, "_mirror_slash_side_effects", lambda sid, s, cmd: ran["mirror"].append(cmd) or "")
    resp = server._methods["slash.exec"](1, {"session_id": "sid", "command": command})
    assert "error" not in resp, resp
    return ran, resp["result"]


def _session(agent=None, override=None):
    return {"session_key": "k", "agent": agent, "model_override": override, "profile_home": None, "running": False}


@pytest.mark.parametrize("session", [
    _session(agent=SimpleNamespace(model="m1", provider="p1", base_url="u", api_key="k", api_mode="chat")),
    _session(override={"model": "m1", "provider": "p1"}),  # agent still building on the create-time pick
], ids=["live-agent", "not-built-yet"])
@pytest.mark.parametrize("command", ["/model m1 --provider p1", "/model m1"])
def test_same_route_model_pick_skips_worker_and_revalidation(monkeypatch, session, command):
    ran, result = _run(monkeypatch, session, command)

    assert ran == {"worker": [], "mirror": []}
    assert "m1" in result["output"]
    assert session["model_override"]["model"] == "m1"  # still pinned, as the switch would pin it


@pytest.mark.parametrize("command", [
    "/model m2 --provider p1",   # another model
    "/model m1 --provider p2",   # the same model name on another provider
    "/model m1 --global",        # persists the default: a real write
])
def test_a_real_switch_still_runs_worker_and_mirror(monkeypatch, command):
    agent = SimpleNamespace(model="m1", provider="p1", base_url="u", api_key="k", api_mode="chat")

    ran, _ = _run(monkeypatch, _session(agent=agent), command)

    assert ran == {"worker": [command], "mirror": [command]}


def test_config_set_same_route_skips_the_switch(monkeypatch):
    """The picker's ``config.set model`` shares the no-op: no ``switch_model`` revalidation either."""
    from hermes_cli import config
    agent = SimpleNamespace(model="m1", provider="p1", base_url="u", api_key="k", api_mode="chat")
    session = _session(agent=agent)
    switched = []
    monkeypatch.setattr(config, "load_config", lambda: {"model": {"default": "m1", "provider": "p1"}})
    monkeypatch.setattr(server, "_sessions", {"sid": session})
    monkeypatch.setattr(server, "_apply_model_switch", lambda *a, **k: switched.append(a) or {"value": "x", "warning": ""})

    resp = server._methods["config.set"](1, {"session_id": "sid", "key": "model", "value": "m1 --provider p1"})

    assert resp["result"]["value"] == "m1" and switched == []
