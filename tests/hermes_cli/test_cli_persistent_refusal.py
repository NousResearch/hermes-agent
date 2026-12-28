"""After a refused Persistent turn the CLI window shows and keeps the chat's ordinary effort."""
from types import SimpleNamespace

import pytest

from hermes_cli.cli_model_switch_mixin import _follow_refused_persistent

REFUSED = {"failed": True, "failure_reason": "persistent_rejected"}


def _cli(restored):
    return SimpleNamespace(model="gpt-6.3-astra", reasoning_config={"enabled": True, "effort": "persistent"},
                           _reasoning_user_set=True, agent=SimpleNamespace(restore_reasoning=restored.append))


def test_window_level_becomes_the_profiles_effort(monkeypatch):
    import cli as cli_module
    monkeypatch.setattr(cli_module, "CLI_CONFIG", {"agent": {"reasoning_effort": "high"}})
    restored = []
    window = _cli(restored)
    _follow_refused_persistent(window, REFUSED)
    assert window.reasoning_config == {"enabled": True, "effort": "high"}
    # Not re-committed by the next agent rebuild, and the live stand-in agent agrees without a session write.
    assert window._reasoning_user_set is False and restored == [{"enabled": True, "effort": "high"}]


def test_a_profile_that_says_persistent_leaves_the_window_at_the_default(monkeypatch):
    import cli as cli_module
    monkeypatch.setattr(cli_module, "CLI_CONFIG", {"agent": {"reasoning_effort": "persistent"}})
    window = _cli([])
    window.agent = None  # the agent may already be retired
    _follow_refused_persistent(window, REFUSED)
    assert window.reasoning_config is None


@pytest.mark.parametrize("result", [None, {}, {"failed": True, "failure_reason": "format_error"},
                                    {"failed": True, "failure_reason": "timeout"}, {"failed": False}])
def test_any_other_outcome_keeps_the_window_level(result):
    restored = []
    window = _cli(restored)
    _follow_refused_persistent(window, result)
    assert window.reasoning_config == {"enabled": True, "effort": "persistent"}
    assert window._reasoning_user_set is True and restored == []


def test_a_refused_one_turn_level_keeps_the_windows_own_level(monkeypatch):
    """``/model X --once --reasoning persistent`` on a chat pinned to another level: by the time the
    refusal is followed the one-turn restore has put the window's own level back, and it stays."""
    import cli as cli_module
    monkeypatch.setattr(cli_module, "CLI_CONFIG", {"agent": {"reasoning_effort": "high"}})
    restored = []
    window = _cli(restored)
    window.reasoning_config = {"enabled": True, "effort": "low"}
    _follow_refused_persistent(window, REFUSED)
    assert window.reasoning_config == {"enabled": True, "effort": "low"}
    assert window._reasoning_user_set is True and restored == []
    window.reasoning_config = None  # an unset level is not Persistent either
    _follow_refused_persistent(window, REFUSED)
    assert window.reasoning_config is None and restored == []
