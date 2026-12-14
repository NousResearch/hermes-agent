"""``/model`` takes provider, model and runtime as separate choices.

``/model --runtime <runtime>`` picks this session's runtime and keeps its provider and model; ``auto`` drops the pick
so the profile's ``model.openai_runtime`` decides; the profile toggle is the explicit ``--runtime <word> --global``.
A route the runtime cannot run is refused and nothing changes (provider, login and billing are never switched for
it). Real ``switch_model`` (under ``codex_runtime_switch.switch_with_runtime``) and runtime resolution over a temp ``HERMES_HOME``; only model validation, the model
catalog and the ``codex --version`` probe are stand-ins.
"""

import pytest

from hermes_cli import codex_runtime_switch as crs
from hermes_cli.config import load_config, save_config
from hermes_cli.model_switch import parse_model_switch_args
from hermes_cli.runtime_provider import RuntimeSelectionError, apply_runtime_choice, resolve_runtime_provider


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setattr("hermes_cli.models_validate.validate_requested_model",
                        lambda *a, **k: {"accepted": True, "persist": True, "recognized": True, "message": None})
    monkeypatch.setattr("hermes_cli.model_switch.get_model_info", lambda *a, **k: None)
    monkeypatch.setattr("hermes_cli.model_switch.get_model_capabilities", lambda *a, **k: None)
    monkeypatch.setattr(crs, "check_codex_binary_ok", lambda *a, **k: (True, "codex-cli 0.147.0"))


def _profile(openai_runtime=None):
    cfg = load_config()
    cfg["model"] = {"provider": "openai", "default": "gpt-5.5",
                    **({"openai_runtime": openai_runtime} if openai_runtime else {})}
    save_config(cfg)


def _switch(raw_input="", **kw):
    kw.setdefault("current_provider", "openai")
    return crs.switch_with_runtime(raw_input=raw_input, current_model="gpt-5.5", current_api_key="sk-test-openai", **kw)


@pytest.mark.parametrize(("args", "toggle", "runtime", "scope", "error"), [
    ("--runtime", "", "", "default", False),  # show the profile toggle's state
    ("--runtime codex_app_server --global", "codex_app_server", "codex_app_server", "session", True),
    ("--global --runtime auto", "auto", "auto", "session", True),
    ("--runtime codex", None, "codex", "session", False),
    ("--runtime hermes --session", None, "hermes", "session", False),
    ("gpt-5.4 --runtime codex_app_server", None, "codex_app_server", "session", False),
    ("--provider openai --runtime auto", None, "auto", "session", False),
    ("gpt-5.4 --runtime codex --global", None, "codex", "session", True),
    ("gpt-5.4 --runtime codex --once", None, "codex", "once", True),
    ("--runtime claude-code", None, "claude-code", "session", True),
])
def test_the_toggle_is_only_the_explicit_global_form(args, toggle, runtime, scope, error):
    request = parse_model_switch_args(args)
    assert crs.runtime_flag_args(args) == toggle
    if toggle is None:  # /model's own parser takes every other form
        assert (request.runtime, request.scope, bool(request.errors)) == (runtime, scope, error)


def test_a_runtime_alone_keeps_provider_and_model_for_this_session_only():
    _profile()
    result = _switch(runtime="codex")
    assert result.success, result.error_message
    assert (result.new_model, result.target_provider) == ("gpt-5.5", "openai")
    assert (result.api_mode, result.runtime, result.is_global) == ("codex_app_server", "codex_app_server", False)
    assert "openai_runtime" not in load_config()["model"]  # nothing written to the profile


def test_hermes_overrides_the_profile_toggle_for_the_session_and_auto_returns_to_it():
    _profile("codex_app_server")
    assert _switch().api_mode == "codex_app_server"  # the profile toggle, as before
    hermes = _switch(runtime="hermes", current_runtime="codex_app_server")
    assert (hermes.api_mode, hermes.runtime) == ("codex_responses", "hermes")
    auto = _switch(runtime="auto", current_runtime="hermes")
    assert (auto.api_mode, auto.runtime) == ("codex_app_server", "")


def test_the_sessions_runtime_rides_a_model_pick_that_can_run_on_it():
    _profile()
    result = _switch("gpt-5.4", current_runtime="codex_app_server")
    assert (result.new_model, result.api_mode, result.runtime) == ("gpt-5.4", "codex_app_server", "codex_app_server")


def test_a_pick_its_runtime_cannot_run_lands_without_it_and_says_so():
    _profile()
    result = _switch("openai/gpt-5.4", explicit_provider="openrouter", current_runtime="codex_app_server")
    assert result.success and result.target_provider == "openrouter"
    assert result.runtime == "" and result.api_mode != "codex_app_server"
    assert "runtime codex_app_server cannot run openrouter" in result.warning_message


def test_an_explicit_runtime_the_route_cannot_run_is_refused_and_nothing_changes():
    _profile()
    result = _switch("openai/gpt-5.4", explicit_provider="openrouter", runtime="codex_app_server")
    assert not result.success
    assert "runtime codex_app_server cannot run provider 'openrouter'" in result.error_message
    assert "Nothing was changed" in result.error_message


def test_a_runtime_word_nothing_registers_is_refused_and_nothing_changes():
    _profile()
    result = _switch(runtime="claude-code")
    assert not result.success and result.error_message == crs.RUNTIME_FLAG_ERROR_TEXT["bad_runtime"]
    assert "openai_runtime" not in load_config()["model"]


def test_a_missing_codex_cli_refuses_the_pick(monkeypatch):
    _profile()
    monkeypatch.setattr(crs, "check_codex_binary_ok", lambda *a, **k: (False, "codex CLI not found at 'codex'"))
    result = _switch(runtime="codex_app_server")
    assert not result.success and "codex CLI not found" in result.error_message


def test_a_global_pick_follows_the_profiles_runtime():
    _profile()
    result = _switch("gpt-5.4", is_global=True, current_runtime="codex_app_server")
    assert result.success and result.runtime == "" and result.api_mode != "codex_app_server"
    assert "--global pick follows the profile's runtime" in result.warning_message


def test_resolution_applies_a_sessions_runtime_over_the_profile():
    """The gateway re-resolves a rehydrated session override with its saved runtime."""
    _profile("codex_app_server")
    assert resolve_runtime_provider(requested="openai")["api_mode"] == "codex_app_server"
    assert resolve_runtime_provider(requested="openai", runtime="hermes")["api_mode"] == "codex_responses"
    _profile()
    assert resolve_runtime_provider(requested="openai", runtime="codex")["api_mode"] == "codex_app_server"
    with pytest.raises(RuntimeSelectionError, match="cannot run provider 'openrouter'"):
        apply_runtime_choice("codex_app_server", provider="openrouter", api_mode="chat_completions",
                             requested_provider="openrouter")
    with pytest.raises(RuntimeSelectionError, match="unknown runtime"):
        apply_runtime_choice("claude-code", provider="openai", api_mode="codex_responses")


def test_a_gateway_session_keeps_its_runtime_across_a_restart():
    from gateway.run_turn_prepare import resolve_override_runtime_kwargs
    from gateway.session import sanitize_model_override
    _profile()
    saved = sanitize_model_override({"model": "gpt-5.5", "provider": "openai", "api_key": "sk-secret",
                                     "api_mode": "codex_app_server", "runtime": "codex_app_server"})
    assert saved == {"model": "gpt-5.5", "provider": "openai", "runtime": "codex_app_server"}  # no secret, no wire
    rehydrated = resolve_override_runtime_kwargs(saved["provider"], saved["model"], None,
                                                 runtime_choice=saved["runtime"])
    assert rehydrated["api_mode"] == "codex_app_server"
    assert resolve_override_runtime_kwargs("openai", "gpt-5.5", None)["api_mode"] == "codex_responses"


class _Agent:
    def __init__(self):
        self.swaps = []

    def switch_model(self, **kwargs):
        self.swaps.append((kwargs["new_model"], kwargs["new_provider"], kwargs["api_mode"]))


class _CLI:
    """The CLI fields a typed /model reads and stages (same stub shape as test_cli_model_once)."""
    model, provider, requested_provider = "gpt-5.5", "openai", "openai"
    api_key = _explicit_api_key = "sk-test-openai"
    base_url = _explicit_base_url = "https://api.openai.com/v1"
    api_mode, _explicit_runtime = "codex_responses", ""
    _pending_model_switch_note = _pending_one_turn_model_restore = None

    def __init__(self):
        self.agent = _Agent()

    def _confirm_expensive_model_switch(self, result):
        return True

    def _stage_and_swap_model(self, result, old_model):
        import cli as cli_mod
        return cli_mod.HermesCLI._stage_and_swap_model(self, result, old_model)

    def _confirm_and_apply_cli_model_switch(self, *args, **kwargs):
        import cli as cli_mod
        return cli_mod.HermesCLI._confirm_and_apply_cli_model_switch(self, *args, **kwargs)


def test_the_cli_holds_a_runtime_pick_for_its_session(monkeypatch):
    import cli as cli_mod
    from types import SimpleNamespace
    _profile()
    printed = []
    monkeypatch.setattr(cli_mod, "_cprint", lambda s="", *a, **k: printed.append(str(s)))
    monkeypatch.setattr("hermes_cli.inventory.load_picker_context", lambda: SimpleNamespace(
        user_providers=None, custom_providers=None,
        with_overrides=lambda **_: SimpleNamespace(user_providers=None, custom_providers=None)))
    monkeypatch.setattr("hermes_cli.model_switch.resolve_display_context_length", lambda *a, **k: None)
    cli = _CLI()
    cli._snapshot_model_runtime = cli_mod.HermesCLI._snapshot_model_runtime.__get__(cli)

    cli_mod.HermesCLI._handle_model_switch(cli, "/model --runtime codex")
    assert cli.agent.swaps[-1] == ("gpt-5.5", "openai", "codex_app_server")
    assert (cli._explicit_runtime, cli.api_mode) == ("codex_app_server", "codex_app_server")
    assert any("Runtime: codex_app_server (this session)" in line for line in printed)

    cli_mod.HermesCLI._handle_model_switch(cli, "/model gpt-5.4")  # a later model pick keeps the runtime
    assert cli.agent.swaps[-1] == ("gpt-5.4", "openai", "codex_app_server")

    cli_mod.HermesCLI._handle_model_switch(cli, "/model --runtime auto")
    assert cli.agent.swaps[-1] == ("gpt-5.4", "openai", "codex_responses") and cli._explicit_runtime == ""
    assert "openai_runtime" not in load_config()["model"]
