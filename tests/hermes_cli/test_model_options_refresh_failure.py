"""An explicit refresh says when providers it asked for their models did not answer (#169200).

A failed listing leaves the saved or curated rows in place, so the picker cannot tell from the rows
alone that a server is off."""

import http.server
import json
import threading

import pytest

import hermes_cli.models as models_mod
from hermes_cli.inventory import build_model_options_payload, load_picker_context

DEAD = "http://127.0.0.1:9/v1"


@pytest.fixture
def server():
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            found = self.path.endswith("/models")
            body = json.dumps({"data": [{"id": "live-model"}]} if found else {}).encode()
            self.send_response(200 if found else 404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1"
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A profile with only the endpoints a test writes: no built-in provider, no manifest request."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", lambda *a, **k: {})
    monkeypatch.setattr("hermes_cli.providers.HERMES_OVERLAYS", {})
    monkeypatch.setattr("hermes_cli.models.CANONICAL_PROVIDERS", [])

    def write(**providers):
        config = {"model_catalog": {"enabled": False}, "providers": providers}
        (tmp_path / "config.yaml").write_text(json.dumps(config), encoding="utf-8")

    return write


def _refresh(**kwargs):
    return build_model_options_payload(load_picker_context(), explicit_only=True, refresh=True, **kwargs)


def test_the_only_server_is_off(home):
    home(studio={"base_url": DEAD, "model": "saved-model"})
    payload = _refresh()

    assert payload["refresh_failure"] == "all"
    assert [row["models"] for row in payload["providers"] if row["slug"] == "studio"] == [["saved-model"]]


def test_one_of_two_servers_is_off(home, server):
    home(studio={"base_url": DEAD, "model": "saved-model"}, office={"base_url": server, "model": "live-model"})
    assert _refresh()["refresh_failure"] == "some"


def test_every_server_answers(home, server):
    home(office={"base_url": server, "model": "live-model"})
    assert "refresh_failure" not in _refresh()


@pytest.mark.parametrize("pinned", [
    {"discover_models": False},
    {"models": ["saved-model"]},  # an allowlist without a key is not asked
])
def test_a_provider_that_is_not_asked_does_not_count(home, server, pinned):
    home(studio={"base_url": DEAD, "model": "saved-model", **pinned}, office={"base_url": server, "model": "live-model"})
    assert "refresh_failure" not in _refresh()


def test_opening_the_picker_reports_nothing(home):
    home(studio={"base_url": DEAD, "model": "saved-model"})
    assert "refresh_failure" not in build_model_options_payload(load_picker_context(), explicit_only=True)


@pytest.mark.parametrize(("live", "failure"), [(None, "all"), (["deepseek-chat"], None)])
def test_a_built_in_provider_behind_its_curated_list(home, monkeypatch, live, failure):
    """Its curated models are listed either way; only the request knows."""
    from providers import get_provider_profile

    home()
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setattr("agent.models_dev.fetch_models_dev",
                        lambda *a, **k: {"deepseek": {"env": ["DEEPSEEK_API_KEY"], "name": "DeepSeek"}})
    monkeypatch.setattr("agent.models_dev.PROVIDER_TO_MODELS_DEV", {"deepseek": "deepseek"})
    monkeypatch.setattr(type(get_provider_profile("deepseek")), "fetch_models", lambda self, **kwargs: live)
    models_mod.clear_provider_models_cache()
    payload = _refresh()

    assert any(row["slug"] == "deepseek" and row["models"] for row in payload["providers"])
    assert payload.get("refresh_failure") == failure
