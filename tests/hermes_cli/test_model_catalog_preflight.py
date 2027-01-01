"""Exercise /model against a loopback catalog and OpenRouter endpoint."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from gateway.run import GatewayRunner


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    from hermes_cli import model_catalog, models

    state = {"models": ["vendor/a"], "etag": '"v1"', "requests": [], "available": "ab"}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/openrouter/models":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"data": [
                    {"id": f"vendor/{c}", "supported_parameters": ["tools"]} for c in state["available"]]}).encode())
                return
            if state.get("moved") and self.path != "/moved.json":
                self.send_response(302)
                self.send_header("Location", f"http://localhost:{self.server.server_port}/moved.json")
                self.end_headers()
                return
            if hold := state.get("hold"):
                hold.wait(5)
            sent = self.headers.get("If-None-Match")
            status = 304 if sent == state["etag"] else 200
            state["requests"].append((sent, status))
            self.send_response(status)
            self.send_header("ETag", state["etag"])
            self.end_headers()
            if status == 200:
                rows = {"models": [{"id": mid} for mid in state["models"]]}
                body = {"version": 1, "providers": {"nous": rows, "openrouter": rows}}
                self.wfile.write(json.dumps(body).encode())

        def log_message(self, *_args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_port}"
    (tmp_path / "config.yaml").write_text(f"model_catalog:\n  url: {url}/model-catalog.json\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(models, "_OPENROUTER_CATALOG_URL", f"{url}/openrouter/models")
    model_catalog.reset_cache()
    yield state
    httpd.shutdown()
    httpd.server_close()
    model_catalog.reset_cache()


@pytest.fixture
def clock(monkeypatch):
    """Moves the catalog's wall clock forward; file mtimes stay on the real one."""
    from hermes_cli import model_catalog
    offset = [0.0]
    monkeypatch.setattr(model_catalog, "time",
                        SimpleNamespace(time=lambda: time.time() + offset[0], monotonic=time.monotonic))
    return lambda seconds: offset.__setitem__(0, offset[0] + seconds)


def _join_background_refreshes() -> None:
    for thread in threading.enumerate():
        if thread.name in ("model-catalog-swr", "model-cache-swr-openrouter"):
            thread.join(10)


def _open_picker() -> list[str]:
    """What a /model open reads: the catalog, served at once, with any background revalidation let finish."""
    from hermes_cli import model_catalog
    ids = model_catalog.get_curated_nous_models() or []
    _join_background_refreshes()
    return ids


PAST_TTL = 21 * 60


def test_stale_opens_keep_the_list_on_304_and_use_the_new_list_and_etag_after_200(catalog, clock):
    assert _open_picker() == ["vendor/a"]
    clock(PAST_TTL)
    assert _open_picker() == ["vendor/a"]
    assert _open_picker() == ["vendor/a"]
    assert catalog["requests"] == [(None, 200), ('"v1"', 304)]

    catalog.update(models=["vendor/a", "vendor/b"], etag='"v2"')
    clock(PAST_TTL)
    _open_picker()
    assert _open_picker() == ["vendor/a", "vendor/b"]
    clock(PAST_TTL)
    _open_picker()
    assert catalog["requests"][2:] == [('"v1"', 200), ('"v2"', 304)]


def test_a_catalog_url_that_redirects_to_another_origin_is_still_revalidated_by_etag(catalog, clock):
    catalog["moved"] = True  # 127.0.0.1 -> localhost: another origin
    assert _open_picker() == ["vendor/a"]
    clock(PAST_TTL)
    assert _open_picker() == ["vendor/a"]
    assert catalog["requests"] == [(None, 200), ('"v1"', 304)]


def test_an_open_picker_rereading_after_a_manifest_change_gets_the_new_openrouter_models(catalog, clock, monkeypatch):
    from hermes_cli import model_catalog
    from hermes_cli.inventory import build_model_options_payload, build_models_payload, load_picker_context

    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    monkeypatch.setattr("agent.account_usage_cache.refresh_account_usage_async", lambda *a, **kw: None)
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", lambda *a, **kw: {"openrouter": {"env": ["OPENROUTER_API_KEY"]}})
    ctx = load_picker_context().with_overrides(current_provider="openrouter")

    def openrouter_row() -> list[str]:
        rows = build_model_options_payload(ctx)["providers"]
        _join_background_refreshes()
        return next(row["models"] for row in rows if row["slug"] == "openrouter")

    openrouter_row()
    assert openrouter_row() == ["vendor/a"]
    catalog.update(models=["vendor/a", "vendor/b"], etag='"v2"')

    clock(PAST_TTL)
    _open_picker()
    openrouter_row()

    assert openrouter_row() == ["vendor/a", "vendor/b"]

    written = model_catalog.manifest_written_at()
    catalog["etag"] = '"redeployed"'
    clock(PAST_TTL)
    _open_picker()
    assert model_catalog.manifest_written_at() == written
    clock(PAST_TTL)
    _open_picker()
    assert catalog["requests"][-1] == ('"redeployed"', 304)

    monkeypatch.setattr("hermes_cli.models.time", model_catalog.time)
    catalog["available"] = "b"
    rows = build_models_payload(ctx, for_picker=True)["providers"]
    shown = next(row["models"] for row in rows if row["slug"] == "openrouter")
    _join_background_refreshes()
    assert (shown, openrouter_row()) == (["vendor/a", "vendor/b"], ["vendor/b"])


def test_the_cli_preflight_shows_a_quick_answer_and_draws_within_its_wait_when_the_host_is_slow(catalog, clock):
    """The classic CLI picker cannot redraw, so a stale open waits for the conditional request, but
    only up to ``wait``: a slower answer lands for the next open."""
    from hermes_cli import model_catalog
    _open_picker()
    catalog.update(models=["vendor/a", "vendor/b"], etag='"v2"')
    clock(PAST_TTL)
    model_catalog.revalidate_if_stale(wait=5)
    assert model_catalog.get_curated_nous_models() == ["vendor/a", "vendor/b"]

    catalog.update(models=["vendor/c"], etag='"v3"', hold=threading.Event())
    clock(PAST_TTL)
    started = time.monotonic()
    model_catalog.revalidate_if_stale(wait=0.3)
    waited = time.monotonic() - started
    shown = model_catalog.get_curated_nous_models()
    catalog["hold"].set()
    _join_background_refreshes()

    assert waited < 2
    assert shown == ["vendor/a", "vendor/b"]
    assert _open_picker() == ["vendor/c"]


def test_a_new_list_written_in_the_same_clock_tick_is_shown(catalog, clock):
    """A file's mtime moves in steps of some milliseconds, so two writes can carry the same one."""
    from hermes_cli import model_catalog
    _open_picker()
    path = model_catalog._cache_path()
    first = path.stat()
    catalog.update(models=["vendor/a", "vendor/b"], etag='"v2"')
    clock(PAST_TTL)
    model_catalog.revalidate_if_stale(wait=5)
    os.utime(path, ns=(first.st_atime_ns, first.st_mtime_ns))

    assert model_catalog.get_curated_nous_models() == ["vendor/a", "vendor/b"]


@pytest.mark.asyncio
async def test_an_idle_gateway_makes_no_catalog_requests(catalog, monkeypatch):
    """Let startup watchers wake once, then drain any work they started without a picker open."""
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._running = True
    runner._failed_platforms = {}
    factories: list = []
    monkeypatch.setattr(runner, "_spawn_supervised", lambda factory, name, **_kw: factories.append(factory),
                        raising=False)
    monkeypatch.setattr(runner, "_spawn_reconnect_watcher", lambda **_kw: None, raising=False)
    monkeypatch.setattr(runner, "_scale_to_zero_should_arm", lambda: False, raising=False)
    runner._start_spawn_background_watchers()

    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda _delay, result=None: real_sleep(0, result))
    tasks = [asyncio.ensure_future(factory()) for factory in factories]
    # The first turn reaches the startup delay. The second can dispatch work to a thread.
    await real_sleep(0)
    await real_sleep(0)
    runner._running = False
    await asyncio.gather(*tasks, return_exceptions=True)

    assert catalog["requests"] == []
