"""``model.options`` is a READ path: opening the picker must not wait on a provider catalog probe.

A normal open (``refresh=False``) used to run live ``/v1/models`` fetches inline — a cold cache
serialized every authed provider and one degraded provider (hanging endpoint, failed auth probe)
held the whole picker for as long as its probe took (#114215). The open now serves cached/curated
rows and refreshes them off-thread; only an explicit refresh (``refresh=True``, the "Refresh
Models" action) is allowed to block on probes.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time

import pytest

import hermes_cli.models as models_mod
from hermes_cli.inventory import build_model_options_payload, load_picker_context
from hermes_cli.config import save_config
from tests.waiting import wait_until

_DEAD_PROVIDER = "deepseek"


def _picker_env(monkeypatch, tmp_path, *, hung=None):
    """One authed provider visible to the picker, no real network, isolated model-id cache.

    ``hung`` is a slug whose probe blocks on the returned event — a stand-in for a degraded
    provider. Returns ``(live_calls, release_event)``; ``live_calls`` records every live probe.
    """
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    release = threading.Event()
    live_calls: list[str] = []

    def fake_provider_model_ids(provider, *, force_refresh=False):
        live_calls.append(provider)
        if provider == hung:
            release.wait(30)
        return ["live-model"]

    monkeypatch.setattr(models_mod, "provider_model_ids", fake_provider_model_ids)
    monkeypatch.setattr(
        "agent.models_dev.fetch_models_dev",
        lambda *a, **k: {_DEAD_PROVIDER: {"env": ["DEEPSEEK_API_KEY"], "name": "DeepSeek"}},
    )
    monkeypatch.setattr("agent.models_dev.PROVIDER_TO_MODELS_DEV", {_DEAD_PROVIDER: _DEAD_PROVIDER})
    monkeypatch.setattr("hermes_cli.providers.HERMES_OVERLAYS", {})
    return live_calls, release


def _drain_background_warms(timeout=10.0) -> None:
    """Let spawned catalog warms finish so a tmp HERMES_HOME can be torn down with no writers left."""
    from hermes_cli import models_cache_lock
    deadline = time.time() + timeout
    while time.time() < deadline and models_cache_lock._refresh_inflight:
        time.sleep(0.02)


def _row(payload, slug):
    return next((row for row in payload["providers"] if row["slug"] == slug), None)


def test_degraded_provider_cannot_stall_the_open(monkeypatch, tmp_path):
    """One provider whose probe hangs must not hold the picker: the payload comes back while the
    probe is still in flight, the row still renders from its curated list, and the probe runs
    off the read path. (Pre-fix this assertion only ever ran after the probe returned.)"""
    live_calls, release = _picker_env(monkeypatch, tmp_path, hung=_DEAD_PROVIDER)
    box: dict = {}

    def _open():
        box["payload"] = build_model_options_payload(load_picker_context())

    opener = threading.Thread(target=_open, daemon=True)
    opener.start()
    opener.join(timeout=15)
    returned_while_hung = "payload" in box
    release.set()  # never leave the probe hanging, whatever the outcome
    opener.join(timeout=15)
    _drain_background_warms()

    assert returned_while_hung, "the open waited on a degraded provider's catalog probe"
    row = _row(box["payload"], _DEAD_PROVIDER)
    assert row is not None and row["models"], "the degraded row must still render from curated"
    assert "live-model" not in row["models"]
    assert _DEAD_PROVIDER in live_calls, "the degraded provider is still probed — off the read path"


def test_explicit_refresh_still_probes_providers(monkeypatch, tmp_path):
    """``refresh=True`` is the explicit "Refresh Models" action: it is allowed to run live probes."""
    live_calls, _ = _picker_env(monkeypatch, tmp_path)

    payload = build_model_options_payload(load_picker_context(), refresh=True)

    assert _DEAD_PROVIDER in live_calls, "an explicit refresh must still probe provider catalogs"
    assert "live-model" in _row(payload, _DEAD_PROVIDER)["models"]
    _drain_background_warms()


@pytest.mark.parametrize("endpoint_kind", ["named", "bare"])
def test_current_custom_catalog_warms_for_nonblocking_messaging_picker(
    monkeypatch, tmp_path, endpoint_kind
):
    """The messaging picker warms its current custom endpoint without inline probes."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", dict)
    monkeypatch.setattr("agent.models_dev.PROVIDER_TO_MODELS_DEV", {})
    monkeypatch.setattr("hermes_cli.providers.HERMES_OVERLAYS", {})
    from hermes_cli import model_switch_providers

    refresh_started = threading.Event()
    release_refresh = threading.Event()
    refresh_calls = []

    def fetch_picker_catalog(*_args, **kwargs):
        refresh_calls.append((threading.current_thread().name, kwargs.get("cache")))
        refresh_started.set()
        assert release_refresh.wait(timeout=15), "catalog test did not release its refresh"
        return ["remote-model-a", "remote-model-b"]

    monkeypatch.setattr(
        model_switch_providers, "_fetch_picker_live_models", fetch_picker_catalog
    )
    if endpoint_kind == "named":
        current_provider = "mylocal"
        user_providers = {
            current_provider: {
                "name": "My Local",
                "base_url": "https://catalog.example/v1",
                "api_key": "fixture-key",
            },
        }
    else:
        current_provider = "custom"
        user_providers = {}
        save_config({
            "model": {
                "default": "current-model",
                "provider": current_provider,
                "base_url": "https://catalog.example/v1",
                "api_key": "fixture-key",
            },
        })

    def list_providers():
        return model_switch_providers.list_picker_providers(
            current_provider=current_provider,
            current_base_url="https://catalog.example/v1",
            current_model="current-model",
            user_providers=user_providers,
            custom_providers=[],
            include_moa=False,
            probe_custom_providers=False,
            probe_current_custom_provider=False,
            non_blocking_catalogs=True,
        )

    picker_returned = threading.Event()
    result = {}

    def open_picker():
        result["rows"] = list_providers()
        picker_returned.set()

    opener = threading.Thread(target=open_picker, daemon=True)
    try:
        opener.start()
        started_while_opening = refresh_started.wait(timeout=10)
        returned_while_refresh_blocked = picker_returned.wait(timeout=5)
    finally:
        release_refresh.set()
        if opener.ident is not None:
            opener.join(timeout=10)

    assert not opener.is_alive(), "picker thread did not finish after the refresh was released"
    assert started_while_opening, "the current custom provider's cold catalog was not warmed"
    assert returned_while_refresh_blocked, "the messaging picker waited for the current endpoint"
    assert len(refresh_calls) == 1
    assert refresh_calls[0][0].startswith("model-cache-swr-")
    assert refresh_calls[0][1] is False
    first_row = next(row for row in result["rows"] if row["slug"] == current_provider)
    assert first_row["is_current"] is True
    assert first_row["models"] == ["current-model"]

    from hermes_cli import models_cache_lock
    wait_until(lambda: not models_cache_lock._refresh_inflight, what="current catalog refresh finished")

    refreshed_row = next(row for row in list_providers() if row["slug"] == current_provider)
    assert "remote-model-a" in refreshed_row["models"]
    assert "remote-model-b" in refreshed_row["models"]


def test_cold_custom_catalog_warms_after_nonblocking_picker_open(monkeypatch, tmp_path):
    """A permitted cold custom catalog refreshes in the background for the next open."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", dict)
    monkeypatch.setattr("agent.models_dev.PROVIDER_TO_MODELS_DEV", {})
    monkeypatch.setattr("hermes_cli.providers.HERMES_OVERLAYS", {})
    from hermes_cli import model_switch_providers
    probe_calls = []
    original_fetch_picker = model_switch_providers._fetch_picker_live_models

    def capture_fetch_picker(*args, **kwargs):
        probe_calls.append((threading.current_thread().name, kwargs.get("cache", True)))
        return original_fetch_picker(*args, **kwargs)

    monkeypatch.setattr(model_switch_providers, "_fetch_picker_live_models", capture_fetch_picker)
    probe_started = threading.Event()
    release_probe = threading.Event()

    class CatalogHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            probe_started.set()
            assert release_probe.wait(timeout=15), "catalog test did not release its probe"
            body = json.dumps({
                "data": [
                    {"id": "remote-model-a", "object": "model"},
                    {"id": "remote-model-b", "object": "model"},
                ]
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), CatalogHandler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    endpoint = f"http://127.0.0.1:{server.server_port}/v1"
    opened = threading.Event()
    result = {}

    def open_picker():
        result["payload"] = build_model_options_payload(load_picker_context())
        opened.set()

    opener = None
    try:
        save_config({
            "model": {"default": "current-model", "provider": "nous"},
            "custom_providers": [{
                "name": "Test catalog",
                "base_url": endpoint,
                "api_key": "fixture-key",
                "model": "configured-fallback",
                "models": {"configured-fallback": {"context_length": 4096}},
            }],
        })
        opener = threading.Thread(target=open_picker, daemon=True)
        opener.start()
        reached_endpoint = probe_started.wait(timeout=10)
        returned_while_probe_blocked = opened.wait(timeout=5)
        refresh_calls = list(probe_calls)
    finally:
        release_probe.set()
        if opener is not None and opener.ident is not None:
            opener.join(timeout=10)
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=5)

    assert reached_endpoint, "the permitted cache miss did not start its background refresh"
    assert returned_while_probe_blocked, ("the picker waited for the custom endpoint", refresh_calls)
    assert len(refresh_calls) == 1 and refresh_calls[0][0].startswith("model-cache-swr-")
    assert refresh_calls[0][1] is False
    first_row = next(
        row for row in result["payload"]["providers"] if row.get("api_url") == endpoint
    )
    assert first_row["models"] == ["configured-fallback"]
    from hermes_cli import models_cache_lock
    wait_until(lambda: not models_cache_lock._refresh_inflight, what="custom catalog refresh finished")

    second_payload = build_model_options_payload(load_picker_context())
    second_row = next(
        row for row in second_payload["providers"] if row.get("api_url") == endpoint
    )
    assert second_row["models"] == ["remote-model-a", "remote-model-b"]
