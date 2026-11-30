"""The selected Codex provider gets its credential, not other Hermes secrets (#161821)."""

from unittest.mock import MagicMock

import json

import pytest

from agent.transports.codex_app_server import CodexAppServerClient
from agent.transports.codex_app_server_session import CodexAppServerSession
from hermes_constants import get_hermes_home


@pytest.mark.parametrize("key_name", ["HERMES_CUSTOM_DEMO_API_KEY", "HERMES_PROVIDER_DEMO_API_KEY"])
def test_selected_provider_credential_reaches_spawn(monkeypatch, key_name):
    home = get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(json.dumps({
        "providers": {"demo": {"base_url": "https://demo.invalid/v1", "key_env": key_name}},
    }), encoding="utf-8")
    monkeypatch.setenv(key_name, "selected-provider-test-key")
    monkeypatch.setenv("HERMES_CUSTOM_OTHER_API_KEY", "unrelated-test-key")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "unrelated-bot-token")
    popen = MagicMock()
    monkeypatch.setattr("agent.transports.codex_app_server.subprocess.Popen", popen)
    monkeypatch.setattr(CodexAppServerClient, "_read_stdout", lambda self: None)
    monkeypatch.setattr(CodexAppServerClient, "_read_stderr", lambda self: None)

    client = CodexAppServerClient(model_provider="demo")
    client._reader.join(timeout=5)
    client._stderr_reader.join(timeout=5)
    env = popen.call_args.kwargs["env"]
    assert env[key_name] == "selected-provider-test-key"
    assert "HERMES_CUSTOM_OTHER_API_KEY" not in env
    assert "TELEGRAM_BOT_TOKEN" not in env


def test_session_passes_provider_identity_without_secret_in_rpc(tmp_path):
    client = MagicMock()
    client.request.return_value = {"thread": {"id": "thread-test"}}
    factory = MagicMock(return_value=client)
    session = CodexAppServerSession(
        cwd=str(tmp_path), model_provider="demo", client_factory=factory,
    )
    assert session.ensure_started() == "thread-test"
    assert factory.call_args.kwargs["model_provider"] == "demo"
    assert client.request.call_args.args[1]["modelProvider"] == "demo"
    assert "env" not in client.request.call_args.args[1]
