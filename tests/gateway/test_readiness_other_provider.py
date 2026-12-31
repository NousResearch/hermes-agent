"""setup.runtime_check names another connected provider when the chosen one lost its login (#176266)."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from gateway.session_readiness import readiness

_DEAD_NOUS = {"version": 1, "active_provider": "nous", "credential_pool": {}, "providers": {"nous": {
    "access_token": "", "refresh_token": "", "last_auth_error": {"code": "invalid_grant", "relogin_required": True}}}}


@pytest.fixture
def check(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "NOUS_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    (home / "config.yaml").write_text("model:\n  provider: nous\n  default: hermes-5\n", encoding="utf-8")
    (home / "auth.json").write_text(json.dumps(_DEAD_NOUS), encoding="utf-8")
    profile = str(home.resolve())
    authority = SimpleNamespace(profile_id=profile)
    actor = SimpleNamespace(capabilities={"session:create"}, profile_id=profile)

    def run(env="", **params):
        (home / ".env").write_text(env, encoding="utf-8")
        return asyncio.run(readiness(authority, actor, params, runtime=True))
    return run


def test_a_dead_login_names_the_provider_that_still_works(check):
    answer = check(f"OPENROUTER_API_KEY=sk-or-v1-{'a1b2c3d4' * 8}\n")
    assert answer["ok"] is False
    assert (answer["provider"], answer["other_provider"], answer["other_provider_label"]) == (
        "nous", "openrouter", "OpenRouter")


def test_nothing_else_connected_or_one_provider_asked_names_none(check):
    assert "other_provider" not in check()
    assert "other_provider" not in check(f"OPENROUTER_API_KEY=sk-or-v1-{'a1b2c3d4' * 8}\n", provider="nous")
