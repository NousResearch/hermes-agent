"""A model pick inside a chat keeps the window's Persistent selection, as the session keeps it, and
``/reasoning`` names the effort the picked model is sent."""
from types import SimpleNamespace

import pytest

from hermes_cli.cli_commands_mixin import CLICommandsMixin
from hermes_cli.cli_model_switch_mixin import _resolve_cli_reasoning

PERSISTENT = {"enabled": True, "effort": "persistent"}
HIGH = {"enabled": True, "effort": "high"}


@pytest.fixture(autouse=True)
def profile_high(monkeypatch):
    import cli as cli_module
    import hermes_cli.config as config
    monkeypatch.setattr(cli_module, "CLI_CONFIG", {"agent": {"reasoning_effort": "high"}})
    monkeypatch.setattr(config, "load_config_readonly", lambda: {"agent": {"reasoning_effort": "high"}})


def _window(reasoning, user_set=False, model="gpt-6.2-sol"):
    return SimpleNamespace(model=model, reasoning_config=reasoning, _reasoning_user_set=user_set)


def test_a_model_pick_keeps_a_committed_persistent_selection():
    window = _window(dict(PERSISTENT))
    _resolve_cli_reasoning(window, keep_persistent=True)
    assert window.reasoning_config == PERSISTENT and window._reasoning_user_set is False


def test_a_new_or_resumed_session_takes_the_profiles_effort():
    window = _window(dict(PERSISTENT))
    _resolve_cli_reasoning(window)
    assert window.reasoning_config == HIGH and window._reasoning_user_set is False


def test_a_model_pick_re_resolves_every_other_level_and_an_uncommitted_pick():
    window = _window({"enabled": True, "effort": "xhigh"})
    _resolve_cli_reasoning(window, keep_persistent=True)
    assert window.reasoning_config == HIGH
    pending = _window(dict(PERSISTENT), user_set=True)  # typed, not yet committed to the session
    _resolve_cli_reasoning(pending, keep_persistent=True)
    assert pending.reasoning_config == HIGH and pending._reasoning_user_set is False
    off = _window({"enabled": False, "effort": "persistent"})
    _resolve_cli_reasoning(off, keep_persistent=True)
    assert off.reasoning_config == HIGH


class _Window(CLICommandsMixin):
    def __init__(self, model):
        self.provider, self.model, self.base_url = "openai-codex", model, None
        self.reasoning_config, self.show_reasoning, self.reasoning_full = dict(PERSISTENT), False, False
        self.agent = SimpleNamespace(api_mode="codex_responses")


def _reasoning_line(model):
    from unittest.mock import patch
    with patch("cli._cprint") as cprint:
        _Window(model)._handle_reasoning_command("/reasoning")
    return " ".join(str(call.args[0]) for call in cprint.call_args_list)


def test_reasoning_prints_what_the_picked_model_is_sent():
    assert "persistent (sends high on this route)" in _reasoning_line("gpt-6.2-sol")
    back = _reasoning_line("gpt-6.3-astra")
    assert "persistent" in back and "sends" not in back
