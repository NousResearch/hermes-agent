"""An explicit model refresh asks every provider again without losing the lists of those it can't reach.

It used to delete the whole cache before asking, so a stopped endpoint lost its models until it came back.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from hermes_cli import model_catalog, models, models_local
from hermes_cli.model_switch_providers import list_authenticated_providers
from hermes_cli.models_catalog_static import CuratedFallbackModels
from providers import get_provider_profile


class _Endpoint:
    """A local OpenAI-style endpoint whose models and health a test can change."""

    def __init__(self, name, *model_ids):
        self.name, self.models, self.up, self.requests = name, list(model_ids), True, 0
        self.body = None  # sent with status 200 instead of a model list
        endpoint = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                endpoint.requests += 1
                found = endpoint.up and self.path == "/v1/models"
                body = json.dumps({"data": [{"id": m} for m in endpoint.models]} if found else {}).encode()
                body = body if endpoint.body is None else endpoint.body
                self.send_response(200 if found or endpoint.body is not None else 503)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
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
def clock(monkeypatch):
    class Clock:
        offset, real = 0.0, staticmethod(time.time)

        def advance(self, seconds):
            self.offset += seconds

    made = Clock()
    monkeypatch.setattr(time, "time", lambda: made.real() + made.offset)
    return made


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


def _ask(endpoint, refresh=False):
    """One endpoint's list as the pickers read it, without building every other provider's row."""
    if refresh:
        models.clear_provider_models_cache()
    entry = endpoint.entry()
    return models.cached_fetch_api_models(entry["api_key"], entry["base_url"])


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


@pytest.mark.parametrize("body", [b'{"error": "loading"}', b"{}", b'{"data": null}', b"[]", b"<html>"])
def test_a_reply_without_a_model_list_is_not_an_empty_endpoint(endpoints, body):
    lab, _ = endpoints
    assert _ask(lab, refresh=True) == ["lab-1", "lab-2"]
    lab.body = body

    assert _ask(lab, refresh=True) == ["lab-1", "lab-2"]
    assert _ask(lab) == ["lab-1", "lab-2"]


def test_an_endpoint_that_just_failed_is_not_asked_on_every_open(endpoints, clock):
    lab, _ = endpoints
    kept = _ask(lab, refresh=True)
    lab.up = False
    _ask(lab, refresh=True)
    asked = lab.requests

    assert _ask(lab) == kept and lab.requests == asked
    clock.advance(61)
    assert _ask(lab) == kept and lab.requests > asked
    asked = lab.requests
    _ask(lab, refresh=True)
    assert lab.requests > asked  # an explicit refresh never waits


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


@pytest.mark.parametrize("provider", ["anthropic", "ollama"])
def test_built_in_provider_that_just_failed_is_not_asked_on_every_read(monkeypatch, clock, provider):
    monkeypatch.setattr(models, "_credential_fingerprint", lambda provider: "fp")
    monkeypatch.setattr(models, "_ollama_native_probe_reachable", lambda: False)
    models._save_provider_models_cache({provider: models._cache_entry("fp", ["acct-1"])})
    asked, background = [], []
    answer = []
    monkeypatch.setattr(models, "provider_model_ids", lambda provider, **k: asked.append(provider) or list(answer))
    monkeypatch.setattr(models, "_spawn_swr_refresh", lambda *a, **k: background.append(a))
    models.clear_provider_models_cache()

    # The parallel prefetch asks with force_refresh; the picker's own read follows it.
    assert models.cached_provider_model_ids(provider, force_refresh=True) == ["acct-1"]
    assert models.cached_provider_model_ids(provider) == ["acct-1"]
    assert models.cached_provider_model_ids(provider, non_blocking=True) == ["acct-1"]
    assert len(asked) == 1 and not background

    clock.advance(61)
    models.cached_provider_model_ids(provider)
    assert len(asked) == 2
    models.clear_provider_models_cache()
    answer[:] = ["acct-2"]
    assert models.cached_provider_model_ids(provider) == ["acct-2"] and len(asked) == 3


def test_a_failed_background_check_also_waits_before_the_next(monkeypatch):
    monkeypatch.setattr(models, "_credential_fingerprint", lambda provider: "fp")
    models._save_provider_models_cache({"anthropic": models._cache_entry("fp", ["acct-1"])})
    asked = []
    monkeypatch.setattr(models, "provider_model_ids", lambda provider, **k: asked.append(provider) or [])
    models.clear_provider_models_cache()

    for _ in range(2):
        assert models.cached_provider_model_ids("anthropic", non_blocking=True) == ["acct-1"]
        for thread in threading.enumerate():
            if thread.name == "model-cache-swr-anthropic":
                thread.join(timeout=30)
    assert asked == ["anthropic"]


def test_a_late_failure_does_not_touch_a_list_answered_meanwhile():
    answered = models._cache_entry("fp", ["new"])
    models._save_provider_models_cache({"anthropic": answered})
    models.defer_recheck("anthropic", {**answered, "recheck": "earlier"})
    assert models._load_provider_models_cache()["anthropic"] == answered


@pytest.mark.parametrize("provider", ["nous", "alibaba", "deepseek", "xai", "ollama-cloud"])
@pytest.mark.parametrize("relay", [False, True], ids=["direct", "relay"])
def test_an_offline_provider_never_replaces_its_list_with_the_built_in_one(monkeypatch, provider, relay):
    def offline(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr("agent.models_dev.list_agentic_models", lambda provider: ["from-models-dev"])
    monkeypatch.setattr(models, "_credential_fingerprint", lambda provider: "fp")
    monkeypatch.setattr(models, "_api_key_credentials", lambda provider: ("key", "https://vendor.invalid/v1"))
    monkeypatch.setattr(models, "_configured_relay_base_url",
                        lambda *a, **k: "https://relay.invalid/v1" if relay else "")
    monkeypatch.setattr("hermes_cli.auth.resolve_nous_runtime_credentials", offline)
    monkeypatch.setattr(models, "fetch_api_models", offline if provider != "ollama-cloud" else lambda *a, **k: None)
    if profile := get_provider_profile(provider):
        monkeypatch.setattr(type(profile), "fetch_models", offline)
    models._save_provider_models_cache({provider: models._cache_entry("fp", ["live-only"])})
    models.clear_provider_models_cache()

    assert models.cached_provider_model_ids(provider) == ["live-only"]
    assert models._load_provider_models_cache()[provider]["recheck"]  # still due a live answer
    assert models.cached_provider_model_ids(provider) == ["live-only"]


def test_a_provider_without_a_live_source_serves_its_own_list_as_the_real_one(monkeypatch):
    profile = SimpleNamespace(supports_model_listing=False, auth_type="api_key", static_models=("only",))
    monkeypatch.setattr("providers.get_provider_profile", lambda name: profile)
    rows = models._static_catalog("made-up", None)
    assert rows == ["only"] and not isinstance(rows, CuratedFallbackModels)


def test_account_only_models_stay_listed_until_the_provider_answers(monkeypatch, clock):
    monkeypatch.setattr(models, "_credential_fingerprint", lambda provider: "fp")
    monkeypatch.setattr(models, "_model_requires_account_discovery", lambda provider, model: model == "gated")
    monkeypatch.setattr(models, "_spawn_swr_refresh", lambda *a, **k: None)
    answer = CuratedFallbackModels(["open"])
    monkeypatch.setattr(models, "provider_model_ids", lambda provider, **k: answer)
    models._save_provider_models_cache({"openai-codex": models._cache_entry("fp", ["open", "gated"])})
    models.clear_provider_models_cache()

    assert models.cached_provider_model_ids("openai-codex", non_blocking=True) == ["open", "gated"]
    assert models.cached_provider_model_ids("openai-codex", force_refresh=True) == ["open"]
    clock.advance(61)
    for _ in range(2):  # the failed check, then the kept list
        assert models.cached_provider_model_ids("openai-codex") == ["open", "gated"]
    clock.advance(61)
    answer = ["open"]
    assert models.cached_provider_model_ids("openai-codex") == ["open"]


def test_refresh_forgets_placeholders_and_empty_lists():
    entry = models._cache_entry
    models._save_provider_models_cache({
        "real": entry("fp", ["m"]), "placeholder": {**entry("fp", ["m"]), "fallback": True},
        "empty": entry("fp", []), "broken": "?"})
    models.clear_provider_models_cache()

    assert list(models._load_provider_models_cache()) == ["real"]


@pytest.mark.parametrize("online", [True, False])
def test_openrouter_goes_live_and_keeps_its_saved_list_when_offline(monkeypatch, clock, online):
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
    assert len(calls) == 1
    if not online:
        models._save_provider_models_cache({"openrouter": {**models._cache_entry("fp", ["saved-row"]), "recheck": True}})
        monkeypatch.setattr(models, "_credential_fingerprint", lambda provider: "fp")
        assert models.model_ids() == ["vendor/saved"]
        assert models.cached_provider_model_ids("openrouter") == ["saved-row"]
        assert len(calls) == 1  # not asked again on every open
        clock.advance(61)
        models.model_ids()
        assert len(calls) == 2


def test_a_refresh_forgets_a_recent_timeout(endpoints, monkeypatch):
    lab, _ = endpoints
    _ask(lab, refresh=True)
    real = models._get_json
    monkeypatch.setattr(models, "_get_json", lambda *a, **k: (_ for _ in ()).throw(TimeoutError()))
    _ask(lab, refresh=True)
    assert models._probe_neg_cache
    monkeypatch.setattr(models, "_get_json", real)
    lab.models = ["lab-3"]

    assert _ask(lab, refresh=True) == ["lab-3"]


@pytest.mark.parametrize("background", [False, True])
def test_a_check_from_before_the_refresh_cannot_make_it_wait(monkeypatch, background):
    """The older check times out after the refresh: the refreshed list is still due an answer right away."""
    monkeypatch.setattr(models, "_credential_fingerprint", lambda provider: "fp")
    models._save_provider_models_cache({"anthropic": models._cache_entry("fp", ["old"])})
    models.clear_provider_models_cache()

    def fails_after_a_refresh(provider, **kwargs):
        models.clear_provider_models_cache()
        return []

    monkeypatch.setattr(models, "provider_model_ids", fails_after_a_refresh)
    assert models.cached_provider_model_ids("anthropic", non_blocking=background) == ["old"]
    for thread in threading.enumerate():
        if thread.name == "model-cache-swr-anthropic":
            thread.join(timeout=30)
    monkeypatch.setattr(models, "provider_model_ids", lambda provider, **k: ["new"])
    assert models.cached_provider_model_ids("anthropic") == ["new"]


def test_an_endpoint_timing_out_across_a_refresh_is_asked_again(endpoints, monkeypatch):
    lab, _ = endpoints
    _ask(lab, refresh=True)
    real = models._get_json

    def times_out_after_a_refresh(*args, **kwargs):
        models.clear_provider_models_cache()
        raise TimeoutError

    monkeypatch.setattr(models, "_get_json", times_out_after_a_refresh)
    assert _ask(lab, refresh=True) == ["lab-1", "lab-2"]
    monkeypatch.setattr(models, "_get_json", real)
    lab.models = ["lab-3"]
    assert _ask(lab) == ["lab-3"]


def test_openrouter_check_from_before_the_refresh_cannot_make_it_wait(monkeypatch):
    monkeypatch.setattr(model_catalog, "manifest_written_at", lambda: 1.0)
    monkeypatch.setattr(model_catalog, "get_curated_openrouter_models", lambda: [("vendor/new", "")])
    models._write_openrouter_catalog_disk([("vendor/saved", "")], 1.0)
    models.clear_provider_models_cache()
    monkeypatch.setattr(models, "_fetch_live_catalog_index", lambda *a: models.clear_provider_models_cache())
    assert models.model_ids() == ["vendor/saved"]

    item = {"id": "vendor/new", "supported_parameters": ["tools"]}
    monkeypatch.setattr(models, "_fetch_live_catalog_index", lambda *a: ([item], {"vendor/new": item}))
    assert models.model_ids() == ["vendor/new"]


def test_ollama_probe_from_before_the_refresh_is_not_remembered(monkeypatch):
    def fails(req, **kwargs):
        models.clear_provider_models_cache()
        raise OSError("offline")

    models_local.forget_ollama_probes()
    monkeypatch.setattr(models, "_urlopen_model_catalog_request", fails)
    assert models_local.probe_ollama_local_models("http://127.0.0.1:9") is None
    assert not models_local._OLLAMA_LOCAL_PROBE_FAILURE_CACHE


@pytest.mark.parametrize("provider, base_url, relay, has_listing", [
    ("minimax", "", "", False),
    ("minimax", "https://api.minimax.io/v1", "", True),
    ("minimax-cn", "", "", False),
    ("minimax-cn", "https://api.minimaxi.com/v1", "", False),
    ("minimax-cn", "", "https://api.minimaxi.com/v1", False),
    ("minimax-cn", "", "https://relay.invalid/v1", True),
    ("tencent-tokenhub", "", "", False),
    ("tencent-tokenhub", "", "https://relay.invalid/v1", True),
    ("deepseek", "", "", True),
])
def test_a_refresh_brings_new_built_in_models_where_there_is_no_live_list(
        monkeypatch, provider, base_url, relay, has_listing):
    """Only an endpoint that lists its models and didn't answer keeps the older saved list."""
    monkeypatch.setattr(models, "_credential_fingerprint", lambda provider: "fp")
    monkeypatch.setattr(models, "_api_key_credentials", lambda provider: ("key", base_url))
    monkeypatch.setattr(models, "_configured_relay_base_url", lambda *a, **k: relay)
    monkeypatch.setattr("agent.models_dev.list_agentic_models", lambda provider: [])
    profile = get_provider_profile(provider)
    monkeypatch.setattr(type(profile), "fetch_models", lambda self, **k: None)
    monkeypatch.setattr(models, "static_catalog", lambda provider: ["built-in", "new"])
    models._save_provider_models_cache({provider: models._cache_entry("fp", ["built-in"])})
    models.clear_provider_models_cache()

    expected = ["built-in"] if has_listing else ["built-in", "new"]
    for _ in range(2):  # the refresh, then reopening the picker
        assert models.cached_provider_model_ids(provider) == expected
    assert bool(models._load_provider_models_cache()[provider].get("recheck")) is has_listing


@pytest.mark.parametrize("late", [[], ["old"]])
def test_a_late_custom_answer_cannot_remove_or_replace_a_newer_catalog(late):
    def ask(fetch):
        return models.cached_fetch_api_models(
            "key", "https://custom.invalid", force_refresh=True, fetch_models=fetch)

    assert ask(lambda: ["saved"]) == ["saved"]
    models.clear_provider_models_cache()

    def slow_answer():
        assert ask(lambda: ["new"]) == ["new"]
        return late

    ask(slow_answer)
    assert models.cached_fetch_api_models("key", "https://custom.invalid", cache_only=True) == ["new"]


@pytest.mark.parametrize("clear", [False, True])
def test_openrouter_refresh_and_clear_serialize_with_concurrent_writers(monkeypatch, clear):
    from hermes_cli import models_cache_lock as locks
    from contextlib import nullcontext
    from tests.lock_contention import watch_file_lock_contention
    from tests.waiting import wait_until

    path = models._openrouter_catalog_disk_path()
    models._write_openrouter_catalog_disk([("vendor/old", "")], 1.0)
    models.clear_provider_models_cache()
    saved = models._read_json_cache(path)
    read_json = models._read_json_cache
    loaded, release = threading.Event(), threading.Event()
    contended = watch_file_lock_contention(monkeypatch)
    # Processes share only the on-disk lock. The in-process lock would serialize
    # even writes to unrelated paths and hide an unlocked OpenRouter clear.
    monkeypatch.setattr(locks, "_thread_lock", nullcontext())

    def pause_reader(file, **kwargs):
        row = read_json(file, **kwargs)
        if file == path and threading.current_thread() is reader:
            loaded.set()
            release.wait(10)
        return row

    monkeypatch.setattr(models, "_read_json_cache", pause_reader)
    if clear:
        reader = threading.Thread(target=locks.defer_openrouter_recheck, args=(saved,))
        second = threading.Thread(target=models.clear_provider_models_cache, args=("openrouter",))
    else:
        reader = threading.Thread(target=models.clear_provider_models_cache)
        second = threading.Thread(target=models._write_openrouter_catalog_disk, args=([("vendor/new", "")], 2.0))
    reader.start()
    try:
        assert loaded.wait(10)
        second.start()
        wait_until(lambda: not second.is_alive() or contended.is_set(),
                   what="the concurrent writer finished or waited for the lock")
    finally:
        release.set()
        reader.join(10)
        if second.ident is not None:
            second.join(10)
    assert not reader.is_alive() and not second.is_alive()
    if clear:
        assert not path.exists()
    else:
        assert read_json(path)["curated"] == [["vendor/new", ""]]


def test_openrouter_live_answer_does_not_revive_a_cleared_catalog(monkeypatch):
    monkeypatch.setattr(model_catalog, "manifest_written_at", lambda: 1.0)
    monkeypatch.setattr(model_catalog, "get_curated_openrouter_models", lambda: [("vendor/old", "")])
    models._write_openrouter_catalog_disk([("vendor/old", "")], 1.0)

    def cleared_during_fetch(*args):
        models.clear_provider_models_cache("openrouter")
        item = {"id": "vendor/old", "supported_parameters": ["tools"]}
        return [item], {"vendor/old": item}

    monkeypatch.setattr(models, "_fetch_live_catalog_index", cleared_during_fetch)
    models.fetch_openrouter_models(force_refresh=True)
    assert not models._openrouter_catalog_disk_path().exists()


@pytest.mark.parametrize("intervening, expected", [
    ("hints", ["verified"]), ("newer", ["newer"]), ("other-account", ["other"]), ("cleared", None),
])
def test_late_codex_catalog_only_overtakes_its_own_picker_hints(intervening, expected):
    key = "openai-codex"
    before = models._live_result_entry("account", CuratedFallbackModels(["old"]), None, at=1)
    models._store_cache_entry(key, before)
    current = {
        "hints": models._live_result_entry("account", CuratedFallbackModels(["hint"]), None, at=2),
        "newer": models._cache_entry("account", ["newer"]),
        "other-account": models._live_result_entry("other", CuratedFallbackModels(["other"]), None),
        "cleared": None,
    }[intervening]
    models._store_cache_entry(key, current)
    models._store_cache_entry(key, models._cache_entry("account", ["verified"]), observed=before)
    assert models._load_provider_models_cache().get(key, {}).get("models") == expected
