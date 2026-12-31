"""setup.runtime_check names another provider only when the gateway would accept a turn on it now (#176266)."""
import asyncio
import base64
import json
import socket
import time
from types import SimpleNamespace

import pytest

from gateway.session_readiness import readiness

_KEY = "sk-or-v1-" + "a1b2c3d4" * 8
_DEEPSEEK = "sk-" + "d4c3b2a1" * 4
_DEAD_NOUS = {"access_token": "", "refresh_token": "",
              "last_auth_error": {"code": "invalid_grant", "relogin_required": True}}


def _codex(expires_in: float) -> dict:
    def part(value):
        return base64.urlsafe_b64encode(json.dumps(value).encode()).decode().rstrip("=")
    claims = {"exp": int(time.time() + expires_in), "https://api.openai.com/auth": {"chatgpt_account_id": "acct"}}
    return {"tokens": {"access_token": f"{part({'alg': 'none'})}.{part(claims)}.c2ln", "refresh_token": "rt"},
            "last_refresh": "2026-12-31T10:00:00Z", "auth_mode": "chatgpt"}


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "NOUS_API_KEY", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    (home / "config.yaml").write_text("model:\n  provider: nous\n  default: hermes-5\n", encoding="utf-8")
    _store(home)
    return home


def _store(home, **providers):
    (home / "auth.json").write_text(json.dumps({
        "version": 1, "active_provider": "nous", "credential_pool": {},
        "providers": {"nous": _DEAD_NOUS, **providers}}), encoding="utf-8")


@pytest.fixture
def check(home, monkeypatch):
    profile = str(home.resolve())
    authority = SimpleNamespace(profile_id=profile)
    actor = SimpleNamespace(capabilities={"session:create"}, profile_id=profile)
    dialled = []

    def refuse(_sock, address):
        dialled.append(address)
        raise OSError("no network in this test")

    def run(env=None, **params):
        if env is not None:
            (home / ".env").write_text(env, encoding="utf-8")
        with monkeypatch.context() as patch:
            patch.setattr(socket.socket, "connect", refuse)
            answer = asyncio.run(readiness(authority, actor, params, runtime=True))
        assert not dialled
        assert _KEY not in json.dumps(answer) and _DEEPSEEK not in json.dumps(answer)
        return answer
    return run


def test_a_dead_login_names_the_provider_that_still_works(check):
    answer = check(f"OPENROUTER_API_KEY={_KEY}\n")
    assert answer["ok"] is False
    assert (answer["provider"], answer["other_provider"], answer["other_provider_label"]) == (
        "nous", "openrouter", "OpenRouter")
    assert "other_provider" not in check(provider="nous")  # a check of one named provider stays about it


def test_a_removed_key_no_longer_counts_though_its_pool_row_is_still_there(check, home):
    from agent.credential_pool import load_pool
    (home / ".env").write_text(f"OPENROUTER_API_KEY={_KEY}\n", encoding="utf-8")
    assert load_pool("openrouter").select() is not None  # a turn ran on it: the row is saved
    assert json.loads((home / "auth.json").read_text(encoding="utf-8"))["credential_pool"]["openrouter"]
    assert "other_provider" not in check("")


def test_a_key_added_with_auth_add_counts_and_nothing_is_switched_to_it(check, home):
    from hermes_cli.auth_commands import auth_add_command
    auth_add_command(SimpleNamespace(provider="deepseek", auth_type="api-key", api_key=_DEEPSEEK, label="mine"))
    before = [(home / name).read_bytes() for name in ("config.yaml", "auth.json")]
    answer = check()
    assert (answer["ok"], answer["other_provider"]) == (False, "deepseek")
    assert [(home / name).read_bytes() for name in ("config.yaml", "auth.json")] == before


@pytest.mark.parametrize("env", ["", f"ELEVENLABS_API_KEY={_DEEPSEEK}\nVOICE_TOOLS_OPENAI_KEY={_DEEPSEEK}\n"])
def test_nous_alone_or_beside_speech_keys_still_leads_to_sign_in(check, env):
    assert "other_provider" not in check(env)


def test_a_sign_in_counts_only_while_it_can_be_used_without_renewing_it(check, home):
    _store(home, **{"openai-codex": _codex(864000)})
    assert check()["other_provider"] == "openai-codex"
    _store(home, **{"openai-codex": _codex(-3600)})
    assert "other_provider" not in check()


def test_a_provider_the_gateway_would_refuse_does_not_count(check, home):
    with (home / "config.yaml").open("a", encoding="utf-8") as config:
        config.write("providers:\n  deepseek:\n    enabled: false\n"
                     "  keyless:\n    base_url: http://127.0.0.1:9/v1\n")
    assert "other_provider" not in check(f"DEEPSEEK_API_KEY={_DEEPSEEK}\n")


def test_the_users_own_endpoint_with_a_key_counts(check, home):
    with (home / "config.yaml").open("a", encoding="utf-8") as config:
        config.write(f"providers:\n  lab:\n    base_url: https://lab.example/v1\n    api_key: {_DEEPSEEK}\n")
    assert check()["other_provider"] == "custom:lab"
