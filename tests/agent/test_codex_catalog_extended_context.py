"""Codex ``-900k`` choices come from the account's OWN catalog windows, not a per-model allowlist (#157241);
the wire strips the Hermes-only suffix without reading any catalog."""

import base64
import json
import sys
import time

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


A, B = _jwt("account-a"), _jwt("account-b")


class _Catalogs:
    """One fake ``/models`` per (credential, endpoint); ``down`` answers 503 everywhere."""

    def __init__(self, by_route):
        self.by_route, self.down = by_route, False

    def get(self, url, headers=None, **_kw):
        token = (headers or {}).get("Authorization", "").removeprefix("Bearer ")
        rows = next((rows for (tok, base), rows in self.by_route.items() if tok == token and url.startswith(base)), [])
        status = 503 if self.down else 200
        return type("Resp", (), {"status_code": status, "json": lambda _self: {"models": rows}})()


@pytest.fixture
def catalogs(monkeypatch):
    monkeypatch.setattr(mm, "_codex_oauth_context_cache", {})
    monkeypatch.setattr(mm, "_codex_oauth_max_context_cache", {})

    def install(by_route):
        fake = _Catalogs(by_route)
        monkeypatch.setattr(mm.model_metadata_http, "get", fake.get)
        monkeypatch.setitem(sys.modules, "httpx", fake)
        return fake
    return install


def _row(ctx, max_ctx, slug=FUTURE, **extra):
    return {"slug": slug, "context_window": ctx, "max_context_window": max_ctx, "priority": 1, **extra}


def _budget(model, token, base=CHATGPT):
    return mm._resolve_codex_oauth_context_length_with_source(model, token, base)[0]


# (case, this account's row, another account's row, offered, -900k budget for THIS account)
_TABLE = [
    ("extends", _row(300_000, 700_000), None, True, 700_000),
    ("extends past the cap", _row(300_000, 1_200_000), None, True, 900_000),
    ("equal", _row(300_000, 300_000), None, False, 300_000),
    ("smaller", _row(300_000, 200_000), None, False, 300_000),
    ("missing max", _row(300_000, None), None, False, 300_000),
    ("missing ctx", _row(None, 700_000), None, False, None),
    ("string", _row(300_000, "872000"), None, False, 300_000),
    ("bool", _row(300_000, True), None, False, 300_000),
    ("negative", _row(-1, 700_000), None, False, None),
    # A hidden row is never listed, but a typed pick still gets the window the catalog publishes for it.
    ("hidden", _row(300_000, 700_000, visibility="hide"), None, False, 700_000),
    # Another account's catalog extending the slug neither offers nor raises it for this one.
    ("only another account extends", _row(300_000, 300_000), _row(300_000, 700_000), False, 300_000),
    ("this account lacks the slug", None, _row(300_000, 700_000), False, None),
]


@pytest.mark.parametrize("own,other,offered,budget", [case[1:] for case in _TABLE], ids=[case[0] for case in _TABLE])
def test_the_own_account_catalog_decides_offering_and_budget(catalogs, monkeypatch, tmp_path, own, other, offered, budget):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    catalogs({
        (A, CHATGPT): [*([own] if own else []), _row(272_000, 872_000, slug="gpt-6.2-sol", priority=2)],
        (B, CHATGPT): [other] if other else [],
    })
    _budget(f"{FUTURE}-900k", B)  # account B's catalog is read in this process first
    models = codex_models.get_codex_model_ids(access_token=A, base_url=CHATGPT)  # what every non-Desktop picker lists
    assert (f"{FUTURE}-900k" in models) is offered
    assert models[models.index("gpt-6.2-sol") + 1] == "gpt-6.2-sol-900k"
    assert _budget(f"{FUTURE}-900k", A) == budget
    if own and type(own["context_window"]) is int and own["context_window"] > 0:
        assert _budget(FUTURE, A) == own["context_window"]  # the base keeps its cheaper advertised window
    assert f"{FUTURE}-900k" not in codex_models.get_codex_model_ids(access_token=A, base_url=GATEWAY)  # nor another endpoint


def test_the_wire_strips_the_alias_without_any_catalog_and_a_failed_refresh_keeps_the_budget(catalogs, monkeypatch):
    fake = catalogs({(A, CHATGPT): [_row(300_000, 700_000)]})
    # No catalog read yet in this process (an auxiliary model, say): the bare slug still goes out,
    # and nothing is fetched to decide it.
    assert mm.strip_codex_context_variant_suffix(f"{FUTURE}-900k") == FUTURE
    assert mm.strip_codex_context_variant_suffix(f"openai/{FUTURE}-900k") == f"openai/{FUTURE}"
    assert not mm._codex_oauth_context_cache
    assert _budget(f"{FUTURE}-900k", A) == 700_000
    fake.down = True
    later = time.time() + mm._CODEX_OAUTH_CONTEXT_CACHE_TTL + 1
    monkeypatch.setattr(mm.time, "time", lambda: later)
    assert _budget(f"{FUTURE}-900k", A) == 700_000  # a 503 after the TTL keeps the last known window
    assert mm.strip_codex_context_variant_suffix(f"{FUTURE}-900k") == FUTURE
    # A saved allowlisted pick resolves offline too.
    assert mm._resolve_codex_oauth_context_length_with_source("gpt-6-sol-900k") == (900_000, "fallback")
