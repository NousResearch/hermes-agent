"""Regression tests for the managed llama.cpp runtime's Authorization contract (#161684).

The pinned llama-server build Hermes supervises compares the WHOLE ``Authorization`` header to
its ``--api-key-file`` key; upstream llama.cpp strips a ``Bearer `` prefix before comparing
(``tools/server/server-http.cpp``). The OpenAI SDK's built-in auth header is always
``Authorization: Bearer <key>``, so every client Hermes resolves to the supervised runtime must
send the key as the RAW header value. The tests below pin the raw value on the real client
builders (primary child clients via ``create_openai_client``, auxiliary clients via
``_create_openai_client``) and on the managed-router urllib probes, and pin the boundaries
(foreign endpoints keep the SDK default; configured headers win; placeholders never ride the
header)."""

from unittest.mock import patch
import urllib.request

import pytest

from hermes_cli.local_runtime import auth
from hermes_cli.local_runtime import endpoint

_KEY = "test-only"
_BASE = "http://127.0.0.1:59999/v1"
_FOREIGN = "http://127.0.0.1:59998/v1"


@pytest.fixture
def supervised_state(monkeypatch):
    """Runtime state pointing at _BASE so the real predicate (endpoint._state_endpoint) answers."""
    monkeypatch.setattr(endpoint, "_state_endpoint",
                        lambda: {"base_url": _BASE, "api_key": _KEY})


def test_supervised_runtime_auth_sends_raw_key(supervised_state):
    assert auth.supervised_runtime_auth(_KEY, _BASE) == {"Authorization": _KEY}


def test_supervised_runtime_auth_tolerates_missing_v1_suffix(supervised_state):
    # A route's base_url may enter without the /v1 suffix the state carries; the same server.
    assert auth.supervised_runtime_auth(_KEY, "http://127.0.0.1:59999") == {"Authorization": _KEY}


def test_supervised_runtime_auth_foreign_endpoint_stays_empty(supervised_state):
    # An endpoint Hermes does not supervise keeps the SDK default (its builds accept Bearer).
    assert auth.supervised_runtime_auth(_KEY, _FOREIGN) == {}


def test_supervised_runtime_auth_no_state_is_empty(monkeypatch):
    monkeypatch.setattr(endpoint, "_state_endpoint", lambda: None)
    assert auth.supervised_runtime_auth(_KEY, _BASE) == {}


def test_supervised_runtime_auth_configured_headers_win(supervised_state):
    # A caller/user-configured Authorization header is never overridden.
    assert auth.supervised_runtime_auth(_KEY, _BASE,
                                        existing={"Authorization": "Bearer user-choice"}) == {}
    assert auth.supervised_runtime_auth(_KEY, _BASE,
                                        existing={"authorization": "raw-user"}) == {}


def test_supervised_runtime_auth_rejects_placeholder_and_multiline_keys(supervised_state):
    assert auth.supervised_runtime_auth("no-key-required", _BASE) == {}
    assert auth.supervised_runtime_auth("aws-sdk", _BASE) == {}
    assert auth.supervised_runtime_auth("", _BASE) == {}
    assert auth.supervised_runtime_auth(None, _BASE) == {}
    # A callable api_key (short-lived credential contract) is not a header value.
    assert auth.supervised_runtime_auth(lambda: _KEY, _BASE) == {}
    assert auth.supervised_runtime_auth("bad\nkey", _BASE) == {}


def test_managed_auth_headers_raw_value_and_legacy_fallback():
    assert auth.managed_auth_headers(_KEY) == {"Authorization": _KEY}
    # A degenerate (empty) state key keeps the legacy header shape: the same 401 as before,
    # never a half-valid raw empty header.
    assert auth.managed_auth_headers("") == {"Authorization": "Bearer "}


def test_managed_get_json_sends_raw_key(monkeypatch):
    captured: dict = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"ok": true}'

    def fake_urlopen(req, timeout=None):
        captured["req"] = req
        return _Resp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert endpoint.managed_get_json("http://127.0.0.1:59999", _KEY, "/props", 1) == {"ok": True}
    assert captured["req"].get_header("Authorization") == _KEY, (
        "managed_get_json must send the state key RAW (the pinned runtime build rejects the "
        "Bearer form on every route, #161684)")


def _make_agent():
    from run_agent import AIAgent

    return AIAgent(
        api_key="unrelated-key",
        base_url="https://openrouter.ai/api/v1",
        model="test/model",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )


def test_primary_client_builder_sends_raw_key_to_supervised_runtime(supervised_state):
    """A delegation child's client is built by create_openai_client (the single chokepoint for
    init, switch_model, recovery, restore and request-scoped construction); at the supervised
    base_url it must carry the RAW key, not the SDK's Bearer form."""
    agent = _make_agent()
    constructed: list = []

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            self._kwargs = kwargs
            constructed.append(self)

        def close(self):
            pass

    with patch("agent.process_bootstrap.OpenAI", _FakeOpenAI):
        agent._create_openai_client({"api_key": _KEY, "base_url": _BASE},
                                    reason="test", shared=True)
    headers = constructed[0]._kwargs.get("default_headers") or {}
    assert headers.get("Authorization") == _KEY, (
        "primary client at the supervised runtime must send the raw key (#161684)")


def test_primary_client_builder_foreign_endpoint_adds_no_header(supervised_state):
    agent = _make_agent()
    constructed: list = []

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            self._kwargs = kwargs
            constructed.append(self)

        def close(self):
            pass

    with patch("agent.process_bootstrap.OpenAI", _FakeOpenAI):
        agent._create_openai_client({"api_key": _KEY, "base_url": _FOREIGN},
                                    reason="test", shared=True)
    headers = constructed[0]._kwargs.get("default_headers") or {}
    assert "Authorization" not in headers, (
        "foreign endpoints keep the SDK's own Bearer auth; Hermes adds no header")


def test_auxiliary_client_builder_sends_raw_key_to_supervised_runtime(supervised_state):
    """Auxiliary requests (compression summaries, vision, ...) pinned at the supervised runtime
    fail with the same 401 today; the async rebuild inherits the sync client's headers, so the
    sync builder is the single aux seam."""
    import agent.auxiliary_client as ac

    constructed: list = []

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            self._kwargs = kwargs
            constructed.append(self)

    with patch.object(ac, "OpenAI", _FakeOpenAI):
        ac._create_openai_client(api_key=_KEY, base_url=_BASE)
    headers = constructed[0]._kwargs.get("default_headers") or {}
    assert headers.get("Authorization") == _KEY
