"""An explicit refresh marks the user's own servers that were asked for their models and are off (#169200).

A failed listing leaves the saved rows in place, so the picker cannot tell from the rows alone. The mark ends up
in a sentence with the server's name, so a row that was skipped, refused, slow or hosted never gets one."""

import http.server
import json
import threading
import time

import pytest

import hermes_cli.models as models_mod
from hermes_cli.inventory import build_model_options_payload, load_picker_context

DEAD = "http://127.0.0.1:9/v1"


@pytest.fixture
def server():
    """``/v1`` lists a model, ``/empty`` lists none, ``/slow`` never answers; ``/locked`` and Ollama's tags want a key."""
    done = threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            reply = {"/v1/models": {"data": [{"id": "live-model"}]}, "/empty/models": {"data": []},
                     "/slow/models": {"data": [{"id": "live-model"}]}, "/api/tags": {"models": [{"name": "qwen3:8b"}]}}
            status = 200 if self.path in reply else 404
            if self.path.startswith(("/locked", "/api/tags")) and not self.headers.get("Authorization"):
                status = 401
            if self.path.startswith("/slow"):
                done.wait(30)
            body = json.dumps(reply.get(self.path, {}) if status == 200 else {}).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except OSError:  # the slow case: the client has left
                pass

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    done.set()
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A profile with only what a test writes; no request leaves this machine."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", lambda *a, **k: {})
    models_mod._probe_neg_cache.clear()

    def write(model=None, catalog=None, custom=None, **providers):
        config = {"model": model or {}, "model_catalog": catalog or {"enabled": False}, "providers": providers,
                  "custom_providers": custom or []}
        (tmp_path / "config.yaml").write_text(json.dumps(config), encoding="utf-8")

    return write


def _unreachable(**kwargs):
    kwargs = {"explicit_only": True, "refresh": True, **kwargs}
    return [row["name"] for row in build_model_options_payload(load_picker_context(), **kwargs)["providers"]
            if row.get("unreachable")]


def test_only_the_server_that_is_off_is_named(home, server):
    home(studio={"base_url": DEAD, "model": "saved-model"}, office={"base_url": f"{server}/v1", "model": "live-model"})
    assert _unreachable() == ["studio"]


def test_a_server_that_just_timed_out_is_asked_again(home):
    """Opening the picker asks the current server first; the pause after a timeout must not silence the refresh."""
    home(studio={"base_url": DEAD, "model": "saved-model"})
    models_mod._probe_neg_cache[models_mod._probe_neg_key(DEAD)] = time.monotonic()
    assert _unreachable() == ["studio"]


def test_lm_studio_is_named_when_its_own_address_is_off(home, server, monkeypatch):
    current = {"provider": "lmstudio", "default": "saved-model"}
    monkeypatch.setenv("LM_BASE_URL", DEAD)
    home(model=current)
    assert _unreachable() == ["LM Studio"]
    # Its row comes from the configured address; the default one is asked too and does not matter.
    home(model=current, lmstudio={"base_url": f"{server}/v1"})
    assert _unreachable() == []


@pytest.mark.parametrize("path", ["locked", "empty", "missing", "slow"])
def test_a_server_that_was_reached_is_not_named(home, server, monkeypatch, path):
    monkeypatch.setattr("hermes_cli.model_switch_providers._DEAD_ENDPOINT_WAIT_S", 0.3)
    home(studio={"base_url": f"{server}/{path}", "model": "saved-model"})
    assert _unreachable() == []


@pytest.mark.parametrize("skipped", [
    {"discover_models": False},
    {"models": ["saved-model"]},  # an allowlist without a key is not asked
])
def test_a_server_that_is_not_asked_is_not_named(home, skipped):
    home(studio={"base_url": DEAD, "model": "saved-model", **skipped})
    assert _unreachable() == []


def test_a_disabled_server_is_not_named(home):
    home(custom=[{"name": "studio", "base_url": DEAD, "model": "saved-model"}], **{"custom:studio": {"enabled": False}})
    assert _unreachable() == []


def test_a_pinned_ollama_that_wants_a_key_is_not_named(home, server, monkeypatch):
    monkeypatch.setattr("hermes_cli.models_local._OLLAMA_DEFAULT_PORT", int(server.rsplit(":", 1)[1]))
    home(studio={"base_url": f"{server}/v1", "api_key": "test-key", "models": ["qwen3:8b"]})
    assert _unreachable() == []


def test_codex_behind_a_relay_is_not_named(home, tmp_path):
    """Its listing is skipped there; nothing is sent."""
    tokens = {"access_token": "test-token", "refresh_token": "test-refresh"}
    (tmp_path / "auth.json").write_text(json.dumps({"providers": {"openai-codex": {"tokens": tokens}}}), encoding="utf-8")
    home(model={"provider": "openai-codex", "default": "gpt-5.5", "base_url": DEAD})
    assert _unreachable() == []


@pytest.mark.parametrize(("slug", "key", "url"), [
    ("deepseek", "DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL"), ("ollama-cloud", "OLLAMA_API_KEY", "OLLAMA_BASE_URL")])
def test_hosted_providers_are_not_named(home, monkeypatch, slug, key, url):
    monkeypatch.setenv(key, "test-key")
    monkeypatch.setenv(url, DEAD)
    home(model={"provider": slug, "default": "saved-model"}, catalog={"url": f"{DEAD}/catalog.json"})
    payload = build_model_options_payload(load_picker_context(), refresh=True, include_unconfigured=True)
    assert slug in [row["slug"] for row in payload["providers"]]
    assert not any(row.get("unreachable") for row in payload["providers"])
