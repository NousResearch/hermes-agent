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
                state["openrouter_hits"] = state.get("openrouter_hits", 0) + 1
                if state.get("openrouter_down"):
                    self.send_response(503)
                    self.end_headers()
                    return
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"data": [
                    {"id": f"vendor/{c}", "supported_parameters": ["tools"]} for c in state["available"]]}).encode())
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

    manifest = model_catalog._cache_path()
    written = manifest.stat().st_mtime_ns
    catalog["etag"] = '"redeployed"'
    clock(PAST_TTL)
    _open_picker()
    assert manifest.stat().st_mtime_ns == written
    clock(PAST_TTL)
    _open_picker()
    assert catalog["requests"][-1] == ('"redeployed"', 304)

    monkeypatch.setattr("hermes_cli.models.time", model_catalog.time)
    catalog["available"] = "b"
    rows = build_models_payload(ctx, for_picker=True)["providers"]
    shown = next(row["models"] for row in rows if row["slug"] == "openrouter")
    _join_background_refreshes()
    assert (shown, openrouter_row()) == (["vendor/a", "vendor/b"], ["vendor/b"])


def test_a_manifest_replaced_within_one_timestamp_tick_reaches_both_model_lists(catalog, clock):
    """Two writes can share an mtime on a coarse filesystem clock, so only the content tells them apart."""
    from hermes_cli import model_catalog, models

    def shown() -> tuple[list[str], list[str]]:
        openrouter = [mid for mid, _ in models.fetch_openrouter_models()]
        return model_catalog.get_curated_nous_models() or [], openrouter

    assert shown() == (["vendor/a"], ["vendor/a"])
    manifest = model_catalog._cache_path()
    first = manifest.stat()

    catalog.update(models=["vendor/a", "vendor/b"], etag='"v2"')
    clock(PAST_TTL)
    model_catalog.revalidate_if_stale(wait=60)
    assert "vendor/b" in manifest.read_text(encoding="utf-8")
    os.utime(manifest, ns=(first.st_atime_ns, first.st_mtime_ns))

    assert shown() == (["vendor/a", "vendor/b"], ["vendor/a", "vendor/b"])


def test_an_openrouter_list_built_while_the_manifest_is_replaced_records_the_manifest_it_came_from(
        catalog, monkeypatch):
    """Another process can replace the manifest after its rows are read but before the list is saved."""
    from hermes_cli import model_catalog, models

    assert model_catalog.get_curated_nous_models() == ["vendor/a"]
    rows = {"models": [{"id": "vendor/b"}]}
    real_read = model_catalog._read_disk_cache
    replaced = []

    def read_then_replace():
        copy = real_read()
        if not replaced:
            replaced.append(model_catalog._write_disk_cache({"version": 1, "providers": {"nous": rows, "openrouter": rows}}))
        return copy

    monkeypatch.setattr(model_catalog, "_read_disk_cache", read_then_replace)
    built = [mid for mid, _ in models.fetch_openrouter_models()]
    monkeypatch.setattr(model_catalog, "_read_disk_cache", real_read)

    assert (built, replaced) == (["vendor/a"], [None])
    assert [mid for mid, _ in models.fetch_openrouter_models()] == ["vendor/b"]


@pytest.mark.parametrize("condition", ["disabled", "corrupt"])
def test_openrouter_reuses_a_bundled_list_until_a_manifest_is_available(catalog, monkeypatch, condition):
    from hermes_cli import model_catalog, models

    assert model_catalog.get_curated_nous_models() == ["vendor/a"]
    path = model_catalog._cache_path()
    original = path.read_bytes()
    cfg = model_catalog._load_catalog_config()
    monkeypatch.setattr(model_catalog, "_load_catalog_config", lambda: cfg)
    if condition == "disabled":
        cfg["enabled"] = False
    else:
        path.write_bytes(b"{")
        model_catalog._note_fetch_result("manifest", cfg["url"], False)
    monkeypatch.setattr(models, "OPENROUTER_MODELS", [("vendor/b", "recommended")])
    for _ in range(3):
        assert [mid for mid, _ in models.fetch_openrouter_models()] == ["vendor/b"]
    assert catalog["openrouter_hits"] == 1
    cfg["enabled"] = True
    path.write_bytes(original)
    assert [mid for mid, _ in models.fetch_openrouter_models()] == ["vendor/a"]
    assert catalog["openrouter_hits"] == 2


@pytest.mark.parametrize("available", [None, "", "b"])
def test_a_pre_upgrade_list_backs_off_per_profile_without_usable_live_rows(catalog, tmp_path, available):
    from hermes_cli import model_catalog, models
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    other = tmp_path / "profiles" / "B"
    other.mkdir(parents=True)
    (other / "config.yaml").write_text((tmp_path / "config.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    catalog.update(openrouter_down=available is None, available=available)

    def three_reads(home) -> tuple[list[list[str]], int]:
        token = set_hermes_home_override(home)
        try:
            assert model_catalog.get_curated_nous_models() == ["vendor/a"]
            path = models._openrouter_catalog_disk_path()
            path.write_text(json.dumps({"fetched_at": time.time(), "manifest_at": 1.0,
                                        "curated": [["vendor/a", "recommended"]]}), encoding="utf-8")
            return [models.model_ids() for _ in range(3)], catalog.get("openrouter_hits", 0)
        finally:
            reset_hermes_home_override(token)

    assert three_reads(tmp_path) == ([["vendor/a"]] * 3, 1)
    assert three_reads(other) == ([["vendor/a"]] * 3, 2)


@pytest.mark.parametrize("outage", [False, True])
def test_a_replaced_manifest_retries_at_once_after_a_disjoint_live_list_but_not_an_outage(catalog, outage):
    """A live list missing every selected row only delays retries of that selection."""
    from hermes_cli import model_catalog, models

    def select(mid: str) -> None:
        rows = {"models": [{"id": mid}]}
        model_catalog._write_disk_cache({"version": 1, "providers": {"nous": rows, "openrouter": rows}})

    assert model_catalog.get_curated_nous_models() == ["vendor/a"]
    assert models.model_ids() == ["vendor/a"]
    catalog.update(available="c", openrouter_down=outage)
    select("vendor/b")
    assert [models.model_ids() for _ in range(3)] == [["vendor/a"]] * 3
    assert catalog["openrouter_hits"] == 2
    select("vendor/c")
    assert [models.model_ids() for _ in range(2)] == [["vendor/a" if outage else "vendor/c"]] * 2
    assert catalog["openrouter_hits"] == (2 if outage else 3)
    catalog["openrouter_down"] = False
    assert models.model_ids(force_refresh=True) == ["vendor/c"]
    assert catalog["openrouter_hits"] == (3 if outage else 4)


def test_the_cli_preflight_shows_a_quick_answer_and_draws_within_its_wait_when_the_host_is_slow(catalog, clock):
    """The classic CLI picker cannot redraw, so a stale open waits for the conditional request, but
    only up to ``wait``: a slower answer lands for the next open."""
    from hermes_cli import model_catalog
    _open_picker()
    catalog.update(models=["vendor/a", "vendor/b"], etag='"v2"')
    clock(PAST_TTL)
    model_catalog.revalidate_if_stale(wait=60)  # returns as soon as the refresh lands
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
