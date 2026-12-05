"""Regression tests for pre-first-turn /model context overrides."""

from types import SimpleNamespace

from hermes_cli import cli_model_switch_mixin as mixin


def _result(model="gpt-5.6-sol", provider="openai-codex"):
    return SimpleNamespace(
        new_model=model,
        target_provider=provider,
        provider_label="OpenAI Codex",
        base_url="https://chatgpt.com/backend-api/codex",
        api_key="",
        model_info=None,
        api_mode="codex_app_server",
        warning_message="",
    )


def _cli(config):
    return SimpleNamespace(
        config=config,
        agent=None,
        base_url="",
        api_key="",
        _pending_model_switch_note="",
    )


def _capture_config_context(monkeypatch, cli, result):
    seen = {}
    monkeypatch.setattr("cli._cprint", lambda *_a, **_k: None)

    def resolve(*_args, **kwargs):
        seen["value"] = kwargs.get("config_context_length")
        return seen["value"] or 272_000

    monkeypatch.setattr("hermes_cli.model_switch.resolve_display_context_length", resolve)
    monkeypatch.setattr("agent.context_pin.context_window_suffix", lambda *_a, **_k: "")
    mixin._print_switch_summary(
        cli, result, "old-model", one_turn=False, strict_context=True
    )
    return seen["value"]


def test_matching_profile_context_is_used_before_agent_exists(monkeypatch):
    cli = _cli(
        {
            "model": {
                "default": "gpt-5.6-sol",
                "provider": "openai-codex",
                "context_length": 1_000_000,
            }
        }
    )

    assert _capture_config_context(monkeypatch, cli, _result()) == 1_000_000


def test_stale_profile_context_is_not_reused_for_another_model(monkeypatch):
    cli = _cli(
        {
            "model": {
                "default": "old-model",
                "provider": "openai-codex",
                "context_length": 256_000,
            }
        }
    )

    assert _capture_config_context(monkeypatch, cli, _result()) is None


def test_profile_context_is_not_reused_for_another_provider(monkeypatch):
    cli = _cli(
        {
            "model": {
                "default": "gpt-5.6-sol",
                "provider": "custom:other",
                "context_length": 256_000,
            }
        }
    )

    assert _capture_config_context(monkeypatch, cli, _result()) is None
