"""Refresh-path prefetch for user-provider endpoints (regression for #123793).

``/model`` with ``refresh=True`` wiped ``provider_models_cache.json`` and the section-3/4 laps
then made one blocking HTTPS round-trip per endpoint group (31 configured endpoints -> ~2
minutes). ``list_authenticated_providers`` now groups both sections up front and warms every
probeable group's cache row in one parallel pool; the laps read warm. These tests pin the
contract: one live fetch per cache identity, really concurrent, written to the CALLING profile's
cache, with the lap's own probe budget, and never for rows the lap would not render.
"""

import json
import threading

import hermes_cli.providers as providers_mod
from hermes_cli.model_switch import list_authenticated_providers


def _picker_stubs(monkeypatch, fetch_api_models):
    """A models.dev-free picker whose only live path is ``fetch_api_models``: built-in catalogs
    are stubbed so a key in the ambient environment never reaches the network."""
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", dict)
    monkeypatch.setattr(providers_mod, "HERMES_OVERLAYS", {})
    monkeypatch.setattr("hermes_cli.models.fetch_api_models", fetch_api_models)
    monkeypatch.setattr("hermes_cli.models.cached_provider_model_ids", lambda *_a, **_kw: [])
    monkeypatch.setattr("hermes_cli.models.provider_model_ids", lambda *_a, **_kw: [])
    monkeypatch.setattr("hermes_cli.models_local.fetch_ollama_local_models", lambda *_a, **_kw: None)


def test_refresh_warms_user_provider_endpoints_in_parallel(monkeypatch):
    """One live fetch per endpoint, all in flight at once, full catalogs on the rows.

    Every worker must be inside the fake fetch at the same time: the barrier only opens when
    all endpoints are probed concurrently (a serial lap breaks it, nothing sleeps)."""
    from hermes_cli.models import _load_provider_models_cache

    endpoints = {f"https://ep-{i}.example.com/v1": [f"m{i}-{j}" for j in range(3)] for i in range(6)}
    state = {"live_fetches": 0, "max_concurrency": 0, "active": 0}
    lock = threading.Lock()
    all_probing = threading.Barrier(len(endpoints), timeout=10)

    # Patch the INNERMOST live fetch so the real cache machinery runs: the prefetch workers'
    # fetches and the lap's warm hits both flow through cached_fetch_api_models.
    def _fake_fetch_api_models(api_key, base_url, timeout=5.0, api_mode=None, headers=None):
        with lock:
            state["live_fetches"] += 1
            state["active"] += 1
        try:
            all_probing.wait()
            with lock:
                state["max_concurrency"] = max(state["max_concurrency"], state["active"])
            return list(endpoints[str(base_url)])
        finally:
            with lock:
                state["active"] -= 1

    _picker_stubs(monkeypatch, _fake_fetch_api_models)
    user_providers = {
        f"prov-{i}": {"name": f"Prov {i}", "base_url": url, "api_key": f"sk-test-{i}"}
        for i, url in enumerate(endpoints)
    }
    rows = list_authenticated_providers(current_provider="prov-0", user_providers=user_providers, refresh=True)

    assert state["live_fetches"] == len(endpoints), (
        f"expected one live fetch per endpoint (warm lap), got {state['live_fetches']}")
    assert state["max_concurrency"] == len(endpoints), "endpoint probes did not run in parallel"
    for i, url in enumerate(endpoints):
        row = next(r for r in rows if r["slug"] == f"prov-{i}")
        assert row["models"] == endpoints[url]
        assert row["total_models"] == len(endpoints[url])
    # Every endpoint landed in the disk cache under the key the no-probe paths read.
    warmed = [k for k in _load_provider_models_cache() if str(k).startswith("custom:https://ep-")]
    assert len(warmed) == len(endpoints)


def test_refresh_prefetch_writes_the_routed_profiles_cache(monkeypatch, tmp_path):
    """The pool threads run in the caller's profile scope.

    The Hermes home override is a contextvar and a pool thread starts with an EMPTY context:
    an unbound worker resolves ``get_hermes_home()`` to the launch profile and files a routed
    profile's catalogs in ITS ``provider_models_cache.json``."""
    from agent.secret_scope import set_multiplex_active
    from hermes_constants import (
        get_process_hermes_home, reset_hermes_home_override, set_hermes_home_override)

    endpoints = {f"https://ep-{i}.example.com/v1": [f"m{i}"] for i in range(2)}
    _picker_stubs(monkeypatch, lambda api_key, base_url, timeout=5.0, api_mode=None, headers=None: list(
        endpoints[str(base_url)]))
    launch_cache = get_process_hermes_home() / "provider_models_cache.json"
    launch_before = launch_cache.read_bytes() if launch_cache.exists() else None
    profile_b = tmp_path / "profile-b"
    profile_b.mkdir()

    set_multiplex_active(True)
    try:
        token = set_hermes_home_override(profile_b)
        try:
            list_authenticated_providers(
                current_provider="prov-0",
                user_providers={f"prov-{i}": {"base_url": url, "api_key": f"sk-{i}"}
                                for i, url in enumerate(endpoints)},
                refresh=True)
        finally:
            reset_hermes_home_override(token)
    finally:
        set_multiplex_active(False)

    routed = json.loads((profile_b / "provider_models_cache.json").read_text(encoding="utf-8"))
    warmed = {k.split("#", 1)[0] for k in routed if k.startswith("custom:https://ep-")}
    assert warmed == {f"custom:{url}" for url in endpoints}
    launch_after = launch_cache.read_bytes() if launch_cache.exists() else None
    assert launch_after == launch_before, "a routed profile's catalogs landed in the launch cache"


def test_refresh_prefetch_uses_the_laps_probe_budget_per_row(monkeypatch):
    """The prefetch never gives an endpoint less time than the lap's own probe would.

    A hardcoded shorter budget times out a slow-but-working CURRENT endpoint and the host
    negative cache then skips the lap's full-budget probe: the row loses its live catalog."""
    from hermes_cli.model_switch_providers import _DEAD_ENDPOINT_WAIT_S
    from hermes_cli.models_validate import CUSTOM_ENDPOINT_PROBE_TIMEOUT

    endpoints = {"https://current.example.com/v1": ["cur-1"], "https://other.example.com/v1": ["oth-1"]}
    budgets: dict[str, float] = {}

    def _fake_fetch_api_models(api_key, base_url, timeout=5.0, api_mode=None, headers=None):
        budgets[str(base_url)] = timeout
        return list(endpoints[str(base_url)])

    _picker_stubs(monkeypatch, _fake_fetch_api_models)
    rows = list_authenticated_providers(
        current_provider="prov-current",
        user_providers={"prov-current": {"base_url": "https://current.example.com/v1", "api_key": "sk-1"},
                        "prov-other": {"base_url": "https://other.example.com/v1", "api_key": "sk-2"}},
        refresh=True)

    assert budgets == {"https://current.example.com/v1": CUSTOM_ENDPOINT_PROBE_TIMEOUT,
                       "https://other.example.com/v1": _DEAD_ENDPOINT_WAIT_S}
    assert {r["slug"]: r["models"] for r in rows if r["slug"].startswith("prov-")} == {
        "prov-current": ["cur-1"], "prov-other": ["oth-1"]}


def test_refresh_prefetch_skips_hidden_rows_and_dedupes_shared_endpoints(monkeypatch):
    """Only rows the lap would render are probed, once per cache identity.

    A ``custom_providers`` entry whose (name, endpoint) pair section 3 already rendered is a
    hidden shadow row; two entries with different display prefixes on one URL+credential are
    two rows but ONE cache entry. Neither may generate an extra request."""
    endpoints = {
        "https://ep-x.example.com/v1": ["x-1"], "https://ep-y.example.com/v1": ["y-1", "y-2"],
        "https://ep-z.example.com/v1": ["z-1"]}
    fetches: list[str] = []

    def _fake_fetch_api_models(api_key, base_url, timeout=5.0, api_mode=None, headers=None):
        fetches.append(str(base_url))
        return list(endpoints[str(base_url)])

    _picker_stubs(monkeypatch, _fake_fetch_api_models)
    rows = list_authenticated_providers(
        current_provider="prov-x",
        user_providers={"prov-x": {"name": "Prov X", "base_url": "https://ep-x.example.com/v1",
                                   "api_key": "kx"}},
        custom_providers=[
            # Same (name, endpoint) pair as the section-3 row under another credential: the lap
            # hides it, so its own cache identity must never be probed.
            {"name": "Prov X", "base_url": "https://ep-x.example.com/v1", "api_key": "kx-other", "model": "x-9"},
            # Two display prefixes, one URL+credential: one cache identity.
            {"name": "Shared A", "base_url": "https://ep-y.example.com/v1", "api_key": "ky", "model": "y-a"},
            {"name": "Shared B", "base_url": "https://ep-y.example.com/v1", "api_key": "ky", "model": "y-b"},
            {"name": "Solo", "base_url": "https://ep-z.example.com/v1", "api_key": "kz", "model": "z-9"},
        ],
        refresh=True)

    assert sorted(fetches) == sorted(endpoints), f"one live fetch per cache identity, got {fetches}"
    assert fetches.count("https://ep-x.example.com/v1") == 1
    by_slug = {r["slug"]: r["models"] for r in rows}
    assert by_slug["prov-x"] == ["x-1"]  # the hidden shadow row added nothing, not even its model
    assert by_slug["custom:shared-a"] == ["y-1", "y-2"] and by_slug["custom:shared-b"] == ["y-1", "y-2"]
    assert by_slug["custom:solo"] == ["z-1"]
