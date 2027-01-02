"""Places that name a saved credential show at most its first and last four characters, and nothing of a short one."""

import pytest

SHORT, LONG = "Zx9Qm2Lp", "Zx9Qm2Lp" + "7Rt4Wv8NbK3c"
BOTH_ENDS, TAIL = "Zx9Q...bK3c", "bK3c"


def _tools_setup(monkeypatch, secret):
    from hermes_cli import tools_config_providers as providers

    monkeypatch.setattr(providers, "get_env_value", lambda _key: secret)
    monkeypatch.setattr(providers, "_prompt", lambda *_a, **_k: "")
    providers._prompt_secret("SOME_API_KEY", "Key", "", "", reconfigure=True, url_label="URL")


def _model_setup(monkeypatch, secret):
    from hermes_cli import model_setup_flows

    monkeypatch.setattr("hermes_cli.auth.get_anthropic_key", lambda: secret)
    monkeypatch.setattr("agent.anthropic_credentials.read_claude_code_credentials", lambda: None)
    monkeypatch.setattr(model_setup_flows, "_prompt_auth_credentials_choice", lambda _title: "cancel")
    model_setup_flows._model_flow_anthropic({})


def _memory_setup(monkeypatch, secret):
    from hermes_cli import memory_setup

    monkeypatch.setenv("SOME_API_KEY", secret)
    monkeypatch.setattr(memory_setup, "_prompt", lambda text, **_k: print(text) or "")
    assert memory_setup._prompt_schema_fields(
        "mem", [{"key": "api_key", "secret": True, "env_var": "SOME_API_KEY"}], {}, {})


def _tui_config(monkeypatch, secret):
    from tui_gateway import server

    monkeypatch.setenv("HERMES_API_KEY", secret)
    return str(server._methods["config.show"]("rid", {})["result"]["sections"][0])


def _key_banner(_monkeypatch, secret):
    from agent.agent_init import _print_key_banner

    _print_key_banner(secret, "API key", warn_missing=True)


def _anthropic_401(_monkeypatch, secret):
    from agent.credential_source import anthropic_auth_method_lines

    print("\n".join(anthropic_auth_method_lines(secret)))


@pytest.mark.parametrize("show, short, long", [
    (_tools_setup, "configured (***)", f"configured ({BOTH_ENDS})"),
    (_model_setup, "credentials: *** ", f"credentials: {BOTH_ENDS} "),
    (_memory_setup, "(current: set,", f"(current: ...{TAIL},"),
    (_tui_config, "'****'", f"'****{TAIL}'"),
    (_key_banner, "API key appears invalid or missing", f"Using API key: {BOTH_ENDS}\n"),
    (_anthropic_401, "Token: (empty or short)", f"Token: {BOTH_ENDS}\n"),
])
def test_a_saved_secret_is_not_readable(monkeypatch, capsys, show, short, long):
    for secret, expected in ((SHORT, short), (LONG, long)):
        out = show(monkeypatch, secret) or capsys.readouterr().out
        assert expected in out
        assert secret[:5] not in out
