"""The TTS readiness matrix lists the selected ``type: command`` provider.

Clients (Conduit iOS) gate "Test speaking" on ``GET /api/tools/toolsets/tts/config``. A working
``tts.providers.<id>`` command provider selected in ``tts.provider`` synthesized fine through
``/api/audio/speak`` but had no row and ``active_provider: null``, so it showed as not ready.
Readiness is configuration validity only: the command must never run or leak into the response.
"""

import pytest

import hermes_yaml as yaml

_COMMAND = "touch {output_path}.ran && secret-tts-binary --key sk-should-not-leak {output_path}"


@pytest.fixture()
def client(_isolate_hermes_home):
    starlette = pytest.importorskip("starlette.testclient")
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    test_client = starlette.TestClient(app)
    test_client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return test_client


def _write_tts(home, tts: dict) -> None:
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(yaml.safe_dump({"tts": tts}), encoding="utf-8")


def _command_tts(command: str = _COMMAND, provider: str = "openrouter-gemini") -> dict:
    return {"provider": provider,
            "providers": {"openrouter-gemini": {"type": "command", "command": command, "format": "wav"}}}


def _matrix(client, profile: str | None = None) -> dict:
    url = "/api/tools/toolsets/tts/config" + (f"?profile={profile}" if profile else "")
    resp = client.get(url)
    assert resp.status_code == 200
    return resp.json()


def test_selected_command_provider_gets_a_ready_active_row(client):
    from hermes_constants import get_hermes_home

    baseline = {p["name"]: p for p in _matrix(client)["providers"]}
    _write_tts(get_hermes_home(), _command_tts())

    data = _matrix(client)
    rows = [p for p in data["providers"] if p.get("tts_provider") == "openrouter-gemini"]
    assert len(rows) == 1
    row = rows[0]
    assert row["status"] == "ready" and row["is_active"] is True and row["env_vars"] == []
    assert data["active_provider"] == "openrouter-gemini"
    # Built-in rows are unchanged; only the one command row is added.
    builtins = {p["name"]: p for p in data["providers"] if p is not row}
    assert builtins.keys() == baseline.keys()
    assert {n: p["status"] for n, p in builtins.items()} == {n: p["status"] for n, p in baseline.items()}
    # The command is neither run nor disclosed.
    assert "secret-tts-binary" not in str(data) and "sk-should-not-leak" not in str(data)
    assert not list(get_hermes_home().rglob("*.ran"))


@pytest.mark.parametrize("tts", [
    _command_tts(command="   "),  # empty command is not a valid command provider
    _command_tts(provider="edge"),  # declared but not selected
    {"provider": "openrouter-gemini"},  # selected but never declared
    {"provider": "openai", "providers": {"openai": {"type": "command", "command": "x {output_path}"}}},
])
def test_no_command_row_for_inactive_or_invalid_providers(client, tts):
    from hermes_constants import get_hermes_home

    _write_tts(get_hermes_home(), tts)

    data = _matrix(client)
    names = {p["name"] for p in data["providers"]}
    assert tts["provider"] not in names and "openrouter-gemini" not in names  # built-ins use display names
    assert data["active_provider"] != tts["provider"]


def test_command_row_follows_the_requested_profile(client):
    from hermes_cli import profiles as profiles_mod
    from hermes_constants import get_hermes_home

    _write_tts(profiles_mod.get_profile_dir("worker"), _command_tts())
    _write_tts(get_hermes_home(), {"provider": "edge"})

    worker = _matrix(client, profile="worker")
    assert worker["active_provider"] == "openrouter-gemini"
    default = _matrix(client)
    assert not [p for p in default["providers"] if p.get("tts_provider") == "openrouter-gemini"]
    assert default["active_provider"] != "openrouter-gemini"
