"""A retired configured Codex model is named at startup and in `hermes doctor`, with how to switch."""
from __future__ import annotations

import pytest


@pytest.mark.parametrize(("provider", "model", "retired"), [
    ("openai-codex", "gpt-5.5", True),
    ("chatgpt", "openai/gpt-5.4-900k", True),
    ("openai-codex", "openai:gpt-5.5", True),
    ("openai-api", "gpt-5.5", False),  # API keys are not affected by the ChatGPT-sign-in retirement
])
def test_retired_codex_primary_warns_at_startup_and_in_doctor(provider, model, retired, capsys):
    import hermes_cli.main as cli_main
    from hermes_constants import get_hermes_home
    from hermes_cli.doctor_config import _check_retired_primary_model

    config_path = get_hermes_home() / "config.yaml"
    config_path.write_text(f"model:\n  provider: {provider}\n  default: {model}\n", encoding="utf-8")
    before = config_path.read_text(encoding="utf-8-sig")

    cli_main._warn_retired_xai_models()
    startup = capsys.readouterr().err
    finding = _check_retired_primary_model(False)

    assert ("hermes model" in startup) is retired
    assert len(finding.manual_issues) == (1 if retired else 0)
    if retired:
        assert model in startup and "HTTP 400" in startup
        assert "hermes model" in finding.manual_issues[0]
    assert config_path.read_text(encoding="utf-8-sig") == before
