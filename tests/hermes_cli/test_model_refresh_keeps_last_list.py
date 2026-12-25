"""An explicit model refresh asks every provider again without losing the lists of those it can't reach.

It used to delete the whole cache before asking, so a stopped endpoint lost its models until it came back.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from hermes_cli import model_catalog, models
from hermes_cli.model_switch_providers import list_authenticated_providers
from hermes_cli.models_catalog_static import CuratedFallbackModels


class _Endpoint:
    """A local OpenAI-style endpoint whose models and health a test can change."""

    def __init__(self, name, *model_ids):
        self.name, self.models, self.up, self.requests = name, list(model_ids), True, 0
        endpoint = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                endpoint.requests += 1
                found = endpoint.up and self.path == "/v1/models"
                body = json.dumps({"data": [{"id": m} for m in endpoint.models]} if found else {}).encode()
                self.send_response(200 if found else 503)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def entry(self, key="key"):
        url = f"http://127.0.0.1:{self.server.server_port}/v1"
        return {"name": self.name, "base_url": url, "api_key": key, "model": "declared"}

    def stop(self):
        if self.thread.is_alive():
            self.server.shutdown()
            self.thread.join()
            self.server.server_close()


@pytest.fixture
def endpoints(monkeypatch):
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", lambda *a, **k: {})
    monkeypatch.setattr(model_catalog, "get_catalog", lambda **k: {})
    monkeypatch.setattr(models, "_spawn_swr_refresh", lambda *a, **k: None)
    made = [_Endpoint("Lab", "lab-1", "lab-2"), _Endpoint("Desk", "desk-1")]
    yield made
    for endpoint in made:
        endpoint.stop()


def _open(*entries, refresh=False, probe=None):
    """The model list per custom endpoint, as the Desktop picker asks for it."""
    rows = list_authenticated_providers(
        custom_providers=list(entries), refresh=refresh, non_blocking_catalogs=not refresh,
        probe_custom_providers=refresh if probe is None else probe)
    return {row["name"]: row["models"] for row in rows if row.get("is_user_defined")}


@pytest.mark.parametrize("stopped", [True, False], ids=["stopped", "answering-503"])
def test_an_unreachable_endpoint_keeps_its_models(endpoints, stopped):
    lab, desk = endpoints
    entries = lab.entry(), desk.entry()
    before = _open(*entries, refresh=True)
    assert {"lab-1", "lab-2"} <= set(before["Lab"])

    lab.up, desk.models = False, ["desk-2"]
    if stopped:
        lab.stop()
    after = _open(*entries, refresh=True)
    assert after["Lab"] == before["Lab"]
    assert "desk-2" in after["Desk"] and "desk-1" not in after["Desk"]
    assert _open(*entries) == after  # reopening reads the cache only


def test_a_recovered_endpoint_is_asked_again(endpoints):
    lab, _ = endpoints
    _open(lab.entry(), refresh=True)
    lab.up = False
    _open(lab.entry(), refresh=True)
    lab.up, lab.models = True, ["lab-3"]
    models._probe_neg_cache.clear()

    assert "lab-3" in _open(lab.entry(), refresh=True)["Lab"]
    asked = lab.requests
    assert "lab-3" in _open(lab.entry(), probe=True)["Lab"]
    assert lab.requests == asked  # the new list is an ordinary fresh row again


def test_an_endpoint_that_reports_no_models_loses_its_old_list(endpoints):
    lab, _ = endpoints
    _open(lab.entry(), refresh=True)
    lab.models = []

    assert not {"lab-1", "lab-2"} & set(_open(lab.entry(), refresh=True)["Lab"])
    assert not {"lab-1", "lab-2"} & set(_open(lab.entry())["Lab"])


def test_a_list_is_never_kept_for_different_credentials(endpoints):
    lab, _ = endpoints
    _open(lab.entry("first"), refresh=True)
    lab.up = False

    assert not {"lab-1", "lab-2"} & set(_open(lab.entry("second"), refresh=True)["Lab"])


def test_refresh_without_probes_does_not_shrink_the_list(endpoints):
    """The chat ``/model --refresh`` listing refreshes first and then reads saved endpoints from the cache."""
    lab, _ = endpoints
    before = _open(lab.entry(), refresh=True)
    model_catalog.refresh_catalogs()

    assert _open(lab.entry()) == before


@pytest.mark.parametrize("live, expected", [
    (["acct-2"], ["acct-2"]),
    (CuratedFallbackModels(["curated"]), ["acct-1"]),
    ([], ["acct-1"]),
], ids=["answered", "curated-fallback", "nothing"])
def test_built_in_provider_is_asked_live_and_falls_back_to_its_last_list(monkeypatch, live, expected):
    monkeypatch.setattr(models, "_credential_fingerprint", lambda provider: "fp")
    models._save_provider_models_cache({"anthropic": models._cache_entry("fp", ["acct-1"])})
    asked = []
    monkeypatch.setattr(models, "provider_model_ids", lambda provider, **k: asked.append(provider) or live)

    assert models.cached_provider_model_ids("anthropic") == ["acct-1"] and not asked
    models.clear_provider_models_cache()
    assert models.cached_provider_model_ids("anthropic") == expected
    assert asked == ["anthropic"]


def test_refresh_forgets_placeholders_and_empty_lists():
    entry = models._cache_entry
    models._save_provider_models_cache({
        "real": entry("fp", ["m"]), "placeholder": {**entry("fp", ["m"]), "fallback": True},
        "empty": entry("fp", []), "broken": "?"})
    models.clear_provider_models_cache()

    assert list(models._load_provider_models_cache()) == ["real"]


@pytest.mark.parametrize("online", [True, False])
def test_openrouter_goes_live_and_keeps_its_saved_list_when_offline(monkeypatch, online):
    monkeypatch.setattr(model_catalog, "manifest_written_at", lambda: 1.0)
    monkeypatch.setattr(model_catalog, "get_curated_openrouter_models", lambda: [("vendor/new", "")])
    item = {"id": "vendor/new", "supported_parameters": ["tools"]}
    calls = []
    monkeypatch.setattr(models, "_fetch_live_catalog_index",
                        lambda *a: calls.append(1) or (([item], {"vendor/new": item}) if online else None))
    models._write_openrouter_catalog_disk([("vendor/saved", "")], 1.0)

    assert models.model_ids() == ["vendor/saved"] and not calls
    models.clear_provider_models_cache()
    assert models.model_ids() == (["vendor/new"] if online else ["vendor/saved"])
    assert calls
