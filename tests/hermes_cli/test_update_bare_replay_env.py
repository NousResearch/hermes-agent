"""Regression (#169198): a bare gateway replay must not inherit transient proxy vars from the
updater's shell — env inheritance is for credentials, not network routing."""
from __future__ import annotations

from hermes_cli import update_cmd_posix_pause as pause


def test_bare_replay_env_strips_transient_proxy_vars(monkeypatch):
    monkeypatch.setattr(pause, "_replay_env", lambda home: {
        "HOME": home,
        "QQ_BOT_TOKEN": "secret-token",  # a credential: must survive the scrub
        "http_proxy": "http://127.0.0.1:17897",
        "https_proxy": "http://127.0.0.1:17897",
        "HTTP_PROXY": "http://127.0.0.1:17897",
        "HTTPS_PROXY": "http://127.0.0.1:17897",
        "ALL_PROXY": "http://127.0.0.1:17897",
        "NO_PROXY": "localhost",
        "no_proxy": "localhost",
        "HERMES_UPDATE_PAUSED": "1",
    })
    env = pause._bare_replay_env("/tmp/hermes-test-home")
    assert env.get("QQ_BOT_TOKEN") == "secret-token"
    for var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY",
                "ALL_PROXY", "NO_PROXY", "no_proxy"):
        assert var not in env
    assert "HERMES_UPDATE_PAUSED" not in env


def test_bare_replay_env_without_proxy_vars_is_unchanged(monkeypatch, capsys):
    monkeypatch.setattr(pause, "_replay_env", lambda home: {"HOME": home, "QQ_BOT_TOKEN": "t"})
    env = pause._bare_replay_env("/tmp/hermes-test-home")
    assert env.get("QQ_BOT_TOKEN") == "t"
    assert "stripped transient proxy" not in capsys.readouterr().out


def test_bare_replay_env_warns_when_it_strips(monkeypatch, capsys):
    monkeypatch.setattr(pause, "_replay_env", lambda home: {
        "HOME": home, "http_proxy": "http://127.0.0.1:17897"})
    pause._bare_replay_env("/tmp/hermes-test-home")
    out = capsys.readouterr().out
    assert "http_proxy" in out and "stripped transient proxy" in out
