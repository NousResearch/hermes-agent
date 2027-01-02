"""Regression tests for the custom-endpoint slow-catalog budget on #134735.

A ``custom:`` provider whose authed ``/v1/models`` takes ~8s TTFB (per-key
entitlement catalog built server-side) deterministically vanished from every
picker surface and failed add-model validation: each entry point held a 5s
budget, the ``provider_models_cache.json`` row was never written, and the
cache-only GUI reads could never see the endpoint. The full discovery path now
uses ``CUSTOM_ENDPOINT_PROBE_TIMEOUT`` (15s); the picker's fast first paint
stays at 1.5s.
"""

import pytest

from hermes_cli.model_switch import list_authenticated_providers
from hermes_cli.models_validate import CUSTOM_ENDPOINT_PROBE_TIMEOUT, validate_requested_model


@pytest.fixture(autouse=True)
def _no_builtin_catalog_fetches(monkeypatch):
    """Keep the row builder independent of provider credentials and network."""
    monkeypatch.setattr("hermes_cli.models.cached_provider_model_ids", lambda *_a, **_kw: [])
    monkeypatch.setattr("hermes_cli.models.provider_model_ids", lambda *_a, **_kw: [])
    monkeypatch.setattr("hermes_cli.models.fetch_api_models", lambda *_a, **_kw: None)
    monkeypatch.setattr("hermes_cli.models_local.fetch_ollama_local_models", lambda *_a, **_kw: None)


def _current_custom_rows(monkeypatch, fake_live, **extra):
    monkeypatch.setattr("hermes_cli.model_switch_providers._fetch_picker_live_models", fake_live)
    return list_authenticated_providers(
        current_provider="custom", current_base_url="http://127.0.0.1:9999/v1",
        current_model="kept-model", probe_custom_providers=False,
        probe_current_custom_provider=True, for_picker=True, **extra)


def _custom_row(rows):
    return next(r for r in rows if r["slug"] == "custom")


def test_full_budget_covers_slow_catalogs(monkeypatch):
    """A catalog answering past the old 5s full budget (~8s TTFB) stays discoverable."""

    def _fake_live(_api_key, _api_url, _native_provider, _preserve, headers=None,
                   timeout=5.0, api_mode=None, **_kw):
        return ["slow-catalog-model"] if timeout >= CUSTOM_ENDPOINT_PROBE_TIMEOUT else None

    row = _custom_row(_current_custom_rows(monkeypatch, _fake_live, fast_custom_probe=False))

    assert "slow-catalog-model" in row["models"]


def test_fast_probe_budget_stays_snappy(monkeypatch):
    """The picker's fast first paint keeps its 1.5s budget (slow catalogs warm via the full path)."""
    seen = {}

    def _fake_live(_api_key, _api_url, _native_provider, _preserve, headers=None,
                   timeout=5.0, api_mode=None, **_kw):
        seen.setdefault("timeout", timeout)  # the background load follows with the full budget

    row = _custom_row(_current_custom_rows(monkeypatch, _fake_live, fast_custom_probe=True))

    assert seen["timeout"] == 1.5
    assert row["models"] == ["kept-model"]


def test_add_model_validation_uses_the_full_budget(monkeypatch):
    """``Add custom model`` validation must not inherit probe_api_models' 5s default."""
    seen = {}

    def _fake_probe(_api_key, base_url, timeout=5.0, **_kw):
        seen["timeout"] = timeout
        return {"models": ["slow-catalog-model"], "probed_url": f"{base_url}/models"}

    monkeypatch.setattr("hermes_cli.models.probe_api_models", _fake_probe)
    verdict = validate_requested_model(
        "slow-catalog-model", "custom", api_key="sk-test",
        base_url="https://slow-gateway.example.com/v1")

    assert seen["timeout"] == CUSTOM_ENDPOINT_PROBE_TIMEOUT
    assert verdict["accepted"] is True


def test_chat_picker_shows_a_slow_catalog_on_the_next_open(monkeypatch):
    """Chat ``/model`` gives up after 1.5s; the full list then loads off-thread for the next open."""
    import http.server
    import json
    import threading

    from hermes_cli import models, models_cache_lock
    from tests.waiting import wait_until

    answer = threading.Event()  # the server stays silent until the fast attempt has given up

    class Slow(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            answer.wait(timeout=30)
            body = json.dumps({"data": [{"id": "slow-a"}, {"id": "slow-b"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except OSError:
                pass  # the fast attempt hung up

        def log_message(self, *_args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    # The module fixture stubs the generic fetch; this test drives the real one.
    monkeypatch.setattr(models, "fetch_api_models", lambda key, base, **kw: models.probe_api_models(
        key, base, timeout=kw["timeout"])["models"])

    def open_picker():
        return _custom_row(list_authenticated_providers(
            current_provider="custom", current_base_url=url, current_model="slow-a",
            probe_custom_providers=False, probe_current_custom_provider=True, for_picker=True))["models"]

    try:
        assert open_picker() == ["slow-a"]
        answer.set()
        wait_until(lambda: not models_cache_lock._swr_refresh_inflight, timeout=20, what="full list loaded")
        assert open_picker() == ["slow-a", "slow-b"]

        # An expired list is served at once; its background refresh gets the full budget too.
        budgets = []
        monkeypatch.setattr(models, "fetch_api_models",
                            lambda *_a, **kw: budgets.append(kw["timeout"]) or ["slow-a", "slow-c"])
        monkeypatch.setitem(models.cached_fetch_api_models.__kwdefaults__, "ttl_seconds", 0)
        assert open_picker() == ["slow-a", "slow-b"]
        wait_until(lambda: not models_cache_lock._swr_refresh_inflight, timeout=20, what="expired list refreshed")
        assert budgets == [CUSTOM_ENDPOINT_PROBE_TIMEOUT]
    finally:
        answer.set()
        server.shutdown()
        models._probe_neg_cache.clear()


def test_dead_endpoints_do_not_each_get_the_full_wait(monkeypatch):
    """A sleeping Ollama host shares one wait across its two lists, and on Refresh Models an endpoint
    nobody is using gets the short wait, then the full one in the background."""
    from types import SimpleNamespace

    from hermes_cli import model_switch_providers as msp, models, models_local

    clock, waits = [0.0], []

    def dead(*_args, timeout, **_kwargs):
        waits.append(timeout)
        clock[0] += timeout

    monkeypatch.setattr(msp, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(models_local, "fetch_ollama_local_models", dead)
    monkeypatch.setattr(models_local, "should_use_ollama_native_catalog", lambda *_a, **_k: True)
    monkeypatch.setattr(models, "fetch_api_models", dead)
    msp._fetch_picker_live_models(
        "k", "http://asleep:11434/v1", "ollama", False, timeout=CUSTOM_ENDPOINT_PROBE_TIMEOUT, cache=False)
    assert waits == [5.0, CUSTOM_ENDPOINT_PROBE_TIMEOUT - 5.0]

    waits.clear()
    monkeypatch.setattr(models_local, "should_use_ollama_native_catalog", lambda *_a, **_k: False)
    monkeypatch.setattr(models, "_spawn_swr_refresh", lambda _key, fetch: fetch())
    list_authenticated_providers(
        current_provider="openrouter", user_providers={"other": {"base_url": "http://asleep:9000/v1", "api_key": "k"}},
        refresh=True)
    assert waits == [5.0, CUSTOM_ENDPOINT_PROBE_TIMEOUT]
