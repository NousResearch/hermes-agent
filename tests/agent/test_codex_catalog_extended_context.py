"""Codex ``-900k`` choices come from the account catalog's windows, not a per-model allowlist (#157241)."""

import base64
import json
import sys
from unittest.mock import patch

import pytest

import agent.model_metadata as mm
from hermes_cli import codex_models

CHATGPT = "https://chatgpt.com/backend-api/codex"
GATEWAY = "https://codex-gateway.example/v1"
FUTURE = "gpt-9-nova"  # a slug no Hermes table has ever heard of


def _jwt(subject: str) -> str:
    def enc(raw: bytes) -> str:
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()
    header = enc(b'{"alg":"RS256"}')
    return f"{header}.{enc(json.dumps({'sub': subject}).encode())}.sig"


class _Catalogs:
    """One fake ``/models`` per (credential, endpoint): what each account/route publishes."""

    def __init__(self, by_route):
        self.by_route = by_route

    def get(self, url, headers=None, **_kw):
        token = (headers or {}).get("Authorization", "").removeprefix("Bearer ")
        rows = next((rows for (tok, base), rows in self.by_route.items() if tok == token and url.startswith(base)), [])
        return type("Resp", (), {"status_code": 200, "json": lambda _self: {"models": rows}})()


@pytest.fixture
def catalogs(monkeypatch):
    monkeypatch.setattr(mm, "_codex_oauth_context_cache", {})
    monkeypatch.setattr(mm, "_codex_oauth_max_context_cache", {})

    def install(by_route):
        fake = _Catalogs(by_route)
        monkeypatch.setattr(mm.model_metadata_http, "get", fake.get)
        monkeypatch.setitem(sys.modules, "httpx", fake)
    return install


def _row(ctx, max_ctx, **extra):
    return {"slug": FUTURE, "context_window": ctx, "max_context_window": max_ctx, "priority": 1, **extra}


def _picker(token, base=CHATGPT):
    return codex_models._fetch_models_from_api(token, base_url=base)


def _budget(model, token, base=CHATGPT):
    return mm._resolve_codex_oauth_context_length_with_source(model, token, base)[0]


@pytest.mark.parametrize("max_ctx,window", [(700_000, 700_000), (1_200_000, 900_000)])
def test_unknown_slug_with_a_larger_catalog_max_gets_the_choice_and_its_window(catalogs, max_ctx, window):
    token = _jwt("account-a")
    catalogs({(token, CHATGPT): [_row(300_000, max_ctx)]})
    models = _picker(token)
    assert models[models.index(FUTURE) + 1] == f"{FUTURE}-900k"
    assert _budget(f"{FUTURE}-900k", token) == window  # min(900K verified cap, catalog max)
    assert _budget(FUTURE, token) == 300_000  # the base keeps its cheaper advertised window
    assert mm.strip_codex_context_variant_suffix(f"{FUTURE}-900k") == FUTURE  # the wire gets the bare slug


@pytest.mark.parametrize("row", [
    _row(300_000, 300_000), _row(300_000, 200_000), _row(300_000, None), _row(None, 700_000),
    _row(300_000, "872000"), _row(300_000, True), _row(-1, 700_000), _row(300_000, 700_000, visibility="hide"),
], ids=["equal", "smaller", "missing-max", "missing-ctx", "string", "bool", "negative", "hidden"])
def test_equal_missing_malformed_or_hidden_windows_offer_nothing_and_raise_nothing(catalogs, row):
    token = _jwt("account-a")
    catalogs({(token, CHATGPT): [row, {"slug": "gpt-6-sol", "context_window": 272_000, "priority": 2}]})
    assert f"{FUTURE}-900k" not in _picker(token)
    ctx = row["context_window"] if type(row["context_window"]) is int and row["context_window"] > 0 else None
    if row.get("visibility") != "hide":
        assert _budget(f"{FUTURE}-900k", token) == ctx


def test_another_account_or_endpoint_does_not_inherit_the_choice(catalogs):
    a, b = _jwt("account-a"), _jwt("account-b")
    catalogs({
        (a, CHATGPT): [_row(300_000, 700_000)],
        (b, CHATGPT): [_row(300_000, 300_000)],
        (a, GATEWAY): [_row(300_000, None)],
    })
    assert f"{FUTURE}-900k" in _picker(a)
    assert _budget(f"{FUTURE}-900k", a) == 700_000
    assert f"{FUTURE}-900k" not in _picker(b)
    assert _budget(f"{FUTURE}-900k", b) == 300_000
    assert f"{FUTURE}-900k" not in _picker(a, GATEWAY)
    assert _budget(f"{FUTURE}-900k", a, GATEWAY) == 300_000


def test_a_saved_allowlisted_pick_still_resolves_and_strips_offline(catalogs):
    catalogs({})
    assert mm.strip_codex_context_variant_suffix("gpt-6-sol-900k") == "gpt-6-sol"
    assert mm._resolve_codex_oauth_context_length_with_source("gpt-6-sol-900k") == (900_000, "fallback")
    assert "gpt-6-sol-900k" in codex_models._finalize_codex_models(["gpt-6-sol"])
    with patch.object(mm, "_catalog_extends", return_value=False):
        assert mm.strip_codex_context_variant_suffix(f"{FUTURE}-900k") == f"{FUTURE}-900k"


def test_the_shared_model_list_every_non_desktop_picker_reads_keeps_the_900k_rows(catalogs, monkeypatch, tmp_path):
    """CLI ``/model``, ``hermes model``, the TUI, messaging ``/model`` and ACP list ``-900k`` ids as models
    of their own; only the Desktop renderer folds them into a toggle."""
    token = _jwt("account-a")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    catalogs({(token, CHATGPT): [
        {"slug": "gpt-6.2-sol", "context_window": 500_000, "max_context_window": 872_000, "priority": 1},
        {"slug": "gpt-6-astra", "context_window": 272_000, "max_context_window": 272_000, "priority": 2},
    ]})
    models = codex_models.get_codex_model_ids(access_token=token, base_url=CHATGPT)
    assert models[models.index("gpt-6.2-sol") + 1] == "gpt-6.2-sol-900k"
    assert "gpt-6-astra-900k" not in models  # allowlisted, but this catalog publishes no larger window


def test_a_catalog_only_alias_is_stripped_on_the_wire_before_any_context_resolution(catalogs, monkeypatch):
    """A fresh process whose first use of ``X-900k`` is the wire (an auxiliary model) reads the stored login's
    catalog itself, so the bare slug goes out instead of an alias Codex rejects."""
    token = _jwt("account-a")
    catalogs({(token, GATEWAY): [_row(300_000, 700_000)]})
    asked = []
    real_get = mm.model_metadata_http.get
    monkeypatch.setattr(mm.model_metadata_http, "get", lambda url, **kw: asked.append(url) or real_get(url, **kw))
    # The stored login is bound to a gateway: its catalog is read there, and only there.
    monkeypatch.setattr("hermes_cli.auth_codex.resolve_codex_runtime_credentials",
                        lambda **_kw: {"api_key": token, "base_url": GATEWAY})
    assert mm.strip_codex_context_variant_suffix(f"{FUTURE}-900k") == FUTURE
    assert asked and all(url.startswith(GATEWAY) for url in asked)
