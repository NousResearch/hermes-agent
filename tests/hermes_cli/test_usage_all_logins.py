"""Offline contract for the opt-in Codex pool report."""
import argparse
import json
from datetime import datetime

import httpx
import pytest

from agent import account_usage as usage
from hermes_cli import auth
from hermes_cli.subcommands.usage import build_usage_parser


def invoke(*flags):
    parser = argparse.ArgumentParser()
    build_usage_parser(parser.add_subparsers())
    args = parser.parse_args(["usage", *flags])
    return args.func(args)


FLAGS = ("--provider", "openai-codex", "--json", "--all-logins")


def test_login_binding_and_partial_failure(monkeypatch, capsys):
    rows = [dict(id=key, label="same", access_token=token, refresh_token="private")
            for key, token in zip(("bbbbbb", "cccccc", "dddddd", "aaaaaa"),
                                  ("second", "expired", "  ", "first"))]
    store = {"credential_pool": {"openai-codex": rows}}
    monkeypatch.setattr(auth, "_load_auth_store", lambda: store)
    monkeypatch.setattr(auth, "_load_global_auth_store", lambda: pytest.fail("global fallback"))
    monkeypatch.setattr(usage, "resolve_codex_runtime_credentials", lambda **kw: pytest.fail("resolved"))
    calls = []

    def get(url, headers, **kwargs):
        calls.append(headers["Authorization"])
        if calls[-1] == "Bearer expired":
            raise httpx.HTTPStatusError("private", request=httpx.Request("GET", url),
                                        response=httpx.Response(401))
        used = 0 if calls[-1] == "Bearer second" else 72
        return {"email": "private", "rate_limit": {"primary_window": {
            "used_percent": used, "limit_window_seconds": 604800, "reset_at": 1900000000}}}

    monkeypatch.setattr(usage, "_get_json", get)
    assert invoke(*FLAGS) == 0
    output = capsys.readouterr()
    assert not output.err
    doc = json.loads(output.out)
    assert set(doc) == {"provider", "accounts"} and doc["provider"] == "openai-codex"
    assert calls == ["Bearer second", "Bearer expired", "Bearer first"]
    assert [row["id"] for row in doc["accounts"]] == [row["id"] for row in rows]
    for row, used in zip(doc["accounts"], (0, None, None, 72)):
        if used is None:
            assert row == {"id": row["id"], "windows": [], "fetched_at": None, "status": "unavailable"}
            continue
        assert set(row) == {"id", "windows", "fetched_at", "status"}
        assert row["status"] == "ok"
        datetime.fromisoformat(row["fetched_at"])
        window, = row["windows"]
        assert datetime.fromisoformat(window.pop("resets_at")).timestamp() == 1900000000
        assert window == {"label": "Weekly", "used_percent": used, "scope": "account"}


@pytest.mark.parametrize("flags", [("--json",), ("--provider", "openai-codex"),
                                   ("--provider", "anthropic", "--json")])
def test_requires_explicit_route(flags, monkeypatch, capsys):
    monkeypatch.setattr(auth, "_load_auth_store", lambda: pytest.fail("read credentials"))
    assert invoke("--all-logins", *flags) == 2
    assert not capsys.readouterr().out


@pytest.mark.parametrize("window", [{}, {"used_percent": "NaN"}])
def test_unknown_is_not_zero(monkeypatch, capsys, window):
    row = {"id": "123abc", "access_token": "synthetic"}
    monkeypatch.setattr(auth, "_load_auth_store", lambda: {"credential_pool": {"openai-codex": [row]}})
    monkeypatch.setattr(usage, "_get_json", lambda *a, **k: {"rate_limit": {"primary_window": window}})
    assert invoke(*FLAGS) == 1
    assert json.loads(capsys.readouterr().out)["accounts"] == [
        {"id": "123abc", "status": "unavailable", "windows": [], "fetched_at": None}]


def test_empty_profile_does_not_inherit(monkeypatch, capsys):
    monkeypatch.setattr(auth, "_load_auth_store", dict)
    monkeypatch.setattr(auth, "_load_global_auth_store", lambda: pytest.fail("global fallback"))
    assert invoke(*FLAGS) == 1
    assert json.loads(capsys.readouterr().out) == {"provider": "openai-codex", "accounts": []}


def test_single_login_json_unchanged(monkeypatch, capsys):
    from hermes_cli import runtime_provider

    monkeypatch.setattr(runtime_provider, "resolve_requested_provider", lambda name: name)
    monkeypatch.setattr(usage, "fetch_account_usage", lambda *a, **kw: usage.AccountUsageSnapshot(
        provider="openai-codex", source="usage_api", fetched_at=datetime(2026, 1, 1)))
    assert invoke(*FLAGS[:-1]) == 0
    assert set(json.loads(capsys.readouterr().out)) == {
        "provider", "source", "title", "plan", "fetched_at", "windows", "details", "unavailable_reason"}

@pytest.mark.parametrize("stored", [None, "https://proxy.example.test/backend-api/codex"])
def test_custom_route_is_not_probed(monkeypatch, capsys, stored):
    from hermes_cli import auth_codex

    row = {"id": "123abc", "access_token": "synthetic", "base_url": stored}
    monkeypatch.setattr(auth, "_load_auth_store", lambda: {"credential_pool": {"openai-codex": [row]}})
    monkeypatch.setattr(auth_codex, "_codex_pool_route_base_url",
                        lambda base: auth_codex.DEFAULT_CODEX_BASE_URL if stored else "https://override.example.test")
    monkeypatch.setattr(usage, "_get_json", lambda *a, **kw: pytest.fail("wrong host"))
    assert invoke(*FLAGS) == 1
    assert json.loads(capsys.readouterr().out)["accounts"][0]["status"] == "unavailable"
