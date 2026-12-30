"""Places that name a saved credential show at most its first and last four characters, and nothing of a short one."""

import pytest

SHORT, LONG = "Zx9Qm2Lp", "Zx9Qm2Lp" + "7Rt4Wv8NbK3c"


def _tools_setup(monkeypatch, secret):
    from hermes_cli import tools_config_providers as providers

    monkeypatch.setattr(providers, "get_env_value", lambda _key: secret)
    monkeypatch.setattr(providers, "_prompt", lambda *_a, **_k: "")
    providers._prompt_secret("SOME_API_KEY", "Key", "", "", reconfigure=True, url_label="URL")


def _memory_setup(monkeypatch, secret):
    from hermes_cli import memory_setup

    monkeypatch.setenv("SOME_API_KEY", secret)
    monkeypatch.setattr(memory_setup, "_prompt", lambda text, **_k: print(text) or "")
    assert memory_setup._prompt_schema_fields(
        "mem", [{"key": "api_key", "secret": True, "env_var": "SOME_API_KEY"}], {}, {})


def _whatsapp_setup(monkeypatch, secret):
    from plugins.platforms.whatsapp_cloud import setup_wizard

    monkeypatch.setattr("hermes_cli.config.get_env_value", lambda _key: secret)
    monkeypatch.setattr("builtins.input", lambda *_a: "n")
    setup_wizard._step_verify_token()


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


@pytest.mark.parametrize("secret", [SHORT, LONG], ids=["short", "long"])
@pytest.mark.parametrize("show", [_tools_setup, _memory_setup, _whatsapp_setup, _tui_config, _key_banner, _anthropic_401])
def test_a_saved_secret_is_not_readable(monkeypatch, capsys, show, secret):
    out = show(monkeypatch, secret) or capsys.readouterr().out
    assert out.strip()
    shown = secret[:5], secret[-5:]
    assert not any(part in out for part in shown), out
    if secret == SHORT:
        assert secret[-4:] not in out, out
