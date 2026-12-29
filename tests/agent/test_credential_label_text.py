"""A credential's label taken from a login token is one plain line in ``hermes auth list``."""

import base64
import json
from types import SimpleNamespace

import pytest

from agent.credential_pool import label_from_token


def _jwt(**claims):
    body = base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=").decode()
    return f"h.{body}.s"


@pytest.mark.parametrize(("claim", "label"), [
    ("user@example.com", "user@example.com"),
    ("  J\u00fcrgen@b\u00fccher.example ", "J\u00fcrgen@b\u00fccher.example"),
    ("\x1b[2J\x1b]0;title\x07user@example.com", "user@example.com"),
    ("user@example.com\n  #2  other", "user@example.com #2 other"),
    ("user\u202e@\u2066example.com\x00", "user@example.com"),
    ("\u200e\u200f\u061cuser@example.com\u200b\ud800", "user@example.com"),
    ("a" * 500, "a" * 120),
])
def test_label_is_one_plain_line(claim, label):
    assert label_from_token(_jwt(email=claim), "fallback") == label


def test_a_claim_with_nothing_printable_falls_through():
    assert label_from_token(_jwt(email="\x1b[0m\x00", upn="user@corp.example"), "fallback") == "user@corp.example"
    assert label_from_token(_jwt(email="\u200b"), "fallback") == "fallback"


def test_auth_list_prints_the_plain_label(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    token = _jwt(email="\x1b[31muser@example.com\nopenrouter (9 credentials):")
    (tmp_path / "auth.json").write_text(json.dumps({"version": 1, "providers": {
        "openai-codex": {"tokens": {"access_token": token, "refresh_token": "rt-test"}}}}), encoding="utf-8")
    from hermes_cli.auth_commands import auth_list_command

    auth_list_command(SimpleNamespace(provider="openai-codex"))

    out = capsys.readouterr().out
    assert "\x1b" not in out
    assert "user@example.com openrouter (9 credentials):" in out
