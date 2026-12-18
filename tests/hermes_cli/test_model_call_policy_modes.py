"""``plugins.model_call_policy``: a policy outage is never recorded as a denial, and shadow mode
never changes execution. Replays deny / invalid response / raise / timeout under each mode through
the real plugin dispatcher (bounded worker, fail-closed set)."""

from __future__ import annotations

import threading

import pytest

from hermes_cli import middleware
from hermes_cli.middleware import ModelCallBlocked, gate_model_call
from hermes_cli.plugins import PluginManager

_HANG = threading.Event()


def _deny(**_kw):
    return {"action": "block", "message": "denied by rule"}


def _invalid(**_kw):
    return {"verdict": "nope"}


def _boom(**_kw):
    raise RuntimeError("policy service down")


def _hang(**_kw):
    _HANG.wait(5.0)


CASES = {"deny": _deny, "invalid": _invalid, "raise": _boom, "timeout": _hang}


@pytest.fixture()
def policy_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("hermes_cli.plugins._resolve_hook_callback_timeout", lambda: 0.2)
    middleware.reset_model_call_policy_outcomes()

    def install(callback, mode_cfg: str = ""):
        (home / "config.yaml").write_text(f"plugins:\n  model_call_policy: {{{mode_cfg}}}\n" if mode_cfg else "{}\n")
        mgr = PluginManager()
        mgr._discovered = True
        mgr._hooks["pre_model_call_policy"] = [callback]
        mgr._hooks["pre_tool_call"] = [callback]
        monkeypatch.setattr("hermes_cli.plugins.get_plugin_manager", lambda: mgr)
        return mgr

    yield install
    _HANG.set()
    _HANG.clear()


def _gate(request_id="req-1"):
    gate_model_call({"messages": [{"role": "user", "content": "x"}]}, api_request_id=request_id)


# (mode config, case) -> (blocks?, recorded outcome)
MATRIX = [
    ("", "deny", True, "denied:blocked"),
    ("", "invalid", True, "unavailable:blocked"),
    ("", "raise", True, "unavailable:blocked"),
    ("", "timeout", True, "unavailable:blocked"),
    ("on_unavailable: allow", "deny", True, "denied:blocked"),
    ("on_unavailable: allow", "invalid", False, "unavailable:skipped"),
    ("on_unavailable: allow", "raise", False, "unavailable:skipped"),
    ("on_unavailable: allow", "timeout", False, "unavailable:skipped"),
    ("mode: shadow", "deny", False, "denied:skipped"),
    ("mode: shadow", "invalid", False, "unavailable:skipped"),
    ("mode: shadow", "raise", False, "unavailable:skipped"),
    ("mode: shadow", "timeout", False, "unavailable:skipped"),
]


@pytest.mark.parametrize(("mode_cfg", "case", "blocks", "outcome"), MATRIX)
def test_outage_is_never_a_denial_and_shadow_never_blocks(policy_home, mode_cfg, case, blocks, outcome):
    policy_home(CASES[case], mode_cfg)
    if blocks:
        with pytest.raises(ModelCallBlocked) as caught:
            _gate()
        assert caught.value.unavailable is (outcome.startswith("unavailable"))
    else:
        _gate()
    recorded = middleware.model_call_policy_outcomes()
    assert recorded == {outcome: 1}
    verdict, action = outcome.split(":")
    [record] = middleware.recent_model_call_policy_outcomes()
    assert (record["api_request_id"], record["outcome"], record["action"]) == ("req-1", verdict, action)


@pytest.mark.parametrize("mode_cfg", ["mode: shadow", "on_unavailable: allow"])
def test_relaxed_model_policy_never_relaxes_the_mandatory_tool_gate(policy_home, mode_cfg):
    mgr = policy_home(_boom, mode_cfg)
    _gate()  # the model request goes ahead under the opt-in mode
    tool_results = mgr.invoke_hook("pre_tool_call", tool_name="terminal", args={}, task_id="t")
    assert tool_results and tool_results[0]["action"] == "block"  # pre_tool_call still fails closed
