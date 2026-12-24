"""Tests for the Z.AI / GLM proxy upstream adapter — hermetic: no network, no real keys."""

from __future__ import annotations

import asyncio
import hashlib
import json
from typing import Any
from unittest.mock import patch

import pytest

from agent.credential_pool import PooledCredential
from hermes_cli.proxy.adapters import ADAPTERS, get_adapter
from hermes_cli.proxy.adapters.zai import ZaiAdapter

aiohttp = pytest.importorskip("aiohttp")
from aiohttp import web

from hermes_cli.proxy.server import create_app

# ---------------------------------------------------------------------------
# Hermetic environment
#
# CI clears API keys; each test additionally pins HERMES_HOME at a temp home so
# neither the profile .env nor auth.json of the running account can leak in, and
# clears the detection module's process-global probe caches for order-independence.
# ---------------------------------------------------------------------------

_KEY_VARS = ("GLM_API_KEY", "ZAI_API_KEY", "Z_AI_API_KEY")
_TEST_KEY = "glm-test-key"
_MANUAL_KEY = "yacc-manual-live-key"
_DEAD_ENV_KEY = "dead-env-key"


def _isolate(monkeypatch: pytest.MonkeyPatch, tmp_path) -> str:
    """Empty hermetic HERMES_HOME without any zai key or base URL override."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for var in (*_KEY_VARS, "GLM_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    from hermes_cli import auth_zai_kimi

    auth_zai_kimi._zai_probe_failed_until.clear()
    auth_zai_kimi._zai_unpersisted_endpoints.clear()
    auth_zai_kimi._zai_probe_outcomes.clear()
    auth_zai_kimi._zai_probe_locks.clear()
    return str(tmp_path)


def _write_auth_store(
    hermes_home,
    *,
    zai_state: dict[str, Any] | None = None,
    pool_entries: list[dict[str, Any]] | None = None,
) -> None:
    """Write an auth.json with the given zai provider state / credential pool."""
    store: dict[str, Any] = {"version": 1, "providers": {}}
    if zai_state is not None:
        store["providers"]["zai"] = zai_state
    if pool_entries is not None:
        store["credential_pool"] = {"zai": pool_entries}
    (hermes_home / "auth.json").write_text(json.dumps(store))


def _manual_entry(**overrides: Any) -> dict[str, Any]:
    """A live manual api_key pool entry (the `hermes auth add zai` shape)."""
    entry: dict[str, Any] = {
        "id": "zai-manual",
        "label": "yacckey",
        "auth_type": "api_key",
        "priority": 0,
        "source": "manual",
        "access_token": _MANUAL_KEY,
    }
    entry.update(overrides)
    return entry


def _key_hash(api_key: str) -> str:
    return hashlib.sha256(api_key.encode()).hexdigest()[:16]


def _no_probes(*_args, **_kwargs):
    raise AssertionError("network probe must not run in this test")


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def test_zai_adapter_registered_under_its_own_key():
    assert ADAPTERS["zai"] is ZaiAdapter
    adapter = get_adapter("zai")
    assert adapter.name == "zai"
    assert adapter.display_name == "Z.AI / GLM"
    # Same OpenAI-compatible surface as the other adapters' upstreams, relative to /v1.
    assert adapter.allowed_paths == frozenset(
        {"/chat/completions", "/completions", "/embeddings", "/models"}
    )
    assert get_adapter("ZAI").name == "zai"  # the CLI normalizes case like for every provider


# ---------------------------------------------------------------------------
# is_authenticated — pool availability (may probe endpoint detection when an
# env-seeded key has neither GLM_BASE_URL nor a cached detection)
# ---------------------------------------------------------------------------


def test_is_authenticated_is_pool_based_and_never_touches_the_network(tmp_path, monkeypatch):
    _isolate(monkeypatch, tmp_path)
    with (
        patch("hermes_cli.auth_zai_kimi.detect_cached_zai_base_url", side_effect=_no_probes),
        patch("hermes_cli.auth.detect_zai_endpoint", side_effect=_no_probes),
    ):
        assert not ZaiAdapter().is_authenticated()
        _write_auth_store(tmp_path, pool_entries=[_manual_entry()])
        assert ZaiAdapter().is_authenticated()


def test_env_seeded_key_authenticates_without_any_auth_json(tmp_path, monkeypatch):
    """A plain `hermes auth add zai` setup (env key, never-opened pool) works: the env key
    enters the pool as a seeded entry, so no separate env fallback is needed."""
    _isolate(monkeypatch, tmp_path)
    monkeypatch.setenv("GLM_API_KEY", _TEST_KEY)
    monkeypatch.setenv("GLM_BASE_URL", "https://override.example/v4")
    adapter = ZaiAdapter()
    assert adapter.is_authenticated()
    cred = adapter.get_credential()
    assert cred.bearer == _TEST_KEY
    assert cred.base_url == "https://override.example/v4"


def test_env_seeded_key_without_glm_base_url_resolves_through_the_shared_detection(
    tmp_path, monkeypatch
):
    """The one network-dependent corner, made explicit: an env-seeded key with neither
    GLM_BASE_URL nor a cached detection resolves its endpoint through the same detection
    chain the agent's seeding uses — so `is_authenticated` (and thus `proxy start`'s
    up-front gate and `/health`) may probe, exactly like the agent main path can."""
    home = tmp_path / "home"
    home.mkdir()
    _isolate(monkeypatch, home)
    monkeypatch.setenv("GLM_API_KEY", _TEST_KEY)
    seen: list[tuple[str, str]] = []

    def _detect(api_key, default):
        seen.append((api_key, default))
        return "https://api.z.ai/api/coding/paas/v4"

    adapter = ZaiAdapter()
    with patch("hermes_cli.auth_zai_kimi.detect_cached_zai_base_url", side_effect=_detect):
        assert adapter.is_authenticated()
        cred = adapter.get_credential()
    # Detection may run once per load_pool/_base_url resolution (the real helper persists
    # its first success to auth.json, so later resolutions hit the cache — the stub here
    # does not). The contract under test is argument parity: every resolution of this key
    # goes through the shared chain with the env key and the registry default.
    assert set(seen) == {(_TEST_KEY, "https://api.z.ai/api/paas/v4")}
    assert cred.base_url == "https://api.z.ai/api/coding/paas/v4"
    assert cred.bearer == _TEST_KEY


def test_manual_pool_entry_outranks_the_env_seeded_key(tmp_path, monkeypatch):
    """Priority decides, not the env-var chain: a live manual entry (priority 0) serves even
    when an env-seeded key (priority 1) exists — the proxy serves what the agent serves."""
    _isolate(monkeypatch, tmp_path)
    monkeypatch.setenv("GLM_API_KEY", _DEAD_ENV_KEY)
    monkeypatch.setenv("GLM_BASE_URL", "https://override.example/v4")
    _write_auth_store(tmp_path, pool_entries=[_manual_entry()])
    cred = ZaiAdapter().get_credential()
    assert cred.bearer == _MANUAL_KEY


def test_dead_pool_entry_is_not_available(tmp_path, monkeypatch):
    _isolate(monkeypatch, tmp_path)
    monkeypatch.setenv("GLM_BASE_URL", "https://override.example/v4")
    _write_auth_store(
        tmp_path,
        pool_entries=[_manual_entry(last_status="dead", last_error_reason="token_invalidated")],
    )
    adapter = ZaiAdapter()
    assert not adapter.is_authenticated()
    with pytest.raises(RuntimeError, match="No available"):
        adapter.get_credential()


# ---------------------------------------------------------------------------
# get_credential: key precedence + base URL chain
# ---------------------------------------------------------------------------


def test_glm_base_url_override_wins_without_any_detection(tmp_path, monkeypatch):
    _isolate(monkeypatch, tmp_path)
    _write_auth_store(tmp_path, pool_entries=[_manual_entry(access_token=_TEST_KEY)])
    monkeypatch.setenv("GLM_BASE_URL", "https://gateway.example/v4/")  # trailing slash is normalized
    with patch("hermes_cli.auth_zai_kimi.detect_cached_zai_base_url", side_effect=_no_probes):
        cred = ZaiAdapter().get_credential()
    assert cred.base_url == "https://gateway.example/v4"
    assert cred.bearer == _TEST_KEY
    assert cred.token_type == "Bearer"
    assert not cred.bearer.startswith("Bearer ")


def test_glm_base_url_in_dotenv_beats_a_stale_value_from_the_parent_shell(tmp_path, monkeypatch):
    """Same precedence as the agent's chain (get_env_prefer_dotenv): a deliberate
    ~/.hermes/.env edit overrides a stale GLM_BASE_URL inherited from the parent shell —
    one mixed env source cannot split one key across endpoints between proxy and agent."""
    home = tmp_path / "home"
    home.mkdir()
    _isolate(monkeypatch, home)
    _write_auth_store(home, pool_entries=[_manual_entry(access_token=_TEST_KEY)])
    monkeypatch.setenv("GLM_BASE_URL", "https://stale-parent-shell.example/v4")
    (home / ".env").write_text("GLM_BASE_URL=https://dotenv-edit.example/v4\n")
    with patch("hermes_cli.auth_zai_kimi.detect_cached_zai_base_url", side_effect=_no_probes):
        cred = ZaiAdapter().get_credential()
    assert cred.base_url == "https://dotenv-edit.example/v4"


def test_reuses_detected_endpoint_from_auth_json_without_probing(tmp_path, monkeypatch):
    """The agent's persisted coding-plan endpoint must be reused verbatim: proxy and main path
    resolve the same endpoint for one key, and a cache hit never probes."""
    home = tmp_path / "home"
    home.mkdir()
    _isolate(monkeypatch, home)
    _write_auth_store(
        home,
        zai_state={
            "detected_endpoint": {
                "base_url": "https://api.z.ai/api/coding/paas/v4",
                "endpoint_id": "coding-global",
                "model": "glm-5.3",
                "label": "Global (Coding Plan)",
                "key_hash": _key_hash(_TEST_KEY),
                "probe_order": "coding-first",
            },
        },
        pool_entries=[_manual_entry(access_token=_TEST_KEY)],
    )
    with patch("hermes_cli.auth.detect_zai_endpoint", side_effect=_no_probes):
        cred = ZaiAdapter().get_credential()
    assert cred.base_url == "https://api.z.ai/api/coding/paas/v4"


def test_failed_detection_falls_back_to_the_registry_default(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    _isolate(monkeypatch, home)
    _write_auth_store(home, pool_entries=[_manual_entry(access_token=_TEST_KEY)])
    with patch("hermes_cli.auth.detect_zai_endpoint", return_value=None):
        cred = ZaiAdapter().get_credential()
    assert cred.base_url == "https://api.z.ai/api/paas/v4"


def test_detected_endpoint_is_persisted_the_way_the_agent_persists_it(tmp_path, monkeypatch):
    """A probe the adapter triggers lands in providers.zai.detected_endpoint — the shared cache
    the agent's main path reads, so the next resolution agrees."""
    home = tmp_path / "home"
    home.mkdir()
    _isolate(monkeypatch, home)
    _write_auth_store(home, pool_entries=[_manual_entry(access_token=_TEST_KEY)])
    winner = {
        "id": "coding-global",
        "base_url": "https://api.z.ai/api/coding/paas/v4",
        "model": "glm-5.3",
        "label": "Global (Coding Plan)",
    }
    with patch("hermes_cli.auth.detect_zai_endpoint", return_value=winner):
        assert ZaiAdapter().get_credential().base_url == winner["base_url"]
    persisted = json.loads((home / "auth.json").read_text())["providers"]["zai"]["detected_endpoint"]
    assert persisted["base_url"] == winner["base_url"]
    assert persisted["key_hash"] == _key_hash(_TEST_KEY)


def test_get_credential_raises_runtime_error_without_any_credentials(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    _isolate(monkeypatch, home)
    monkeypatch.setenv("ZAI_API_KEY", "zai-secret-value")
    monkeypatch.delenv("ZAI_API_KEY")  # gone again: nothing anywhere
    with pytest.raises(RuntimeError) as excinfo:
        ZaiAdapter().get_credential()
    assert "hermes auth add zai" in str(excinfo.value)
    assert "zai-secret-value" not in str(excinfo.value)


def test_pool_entry_without_a_key_raises_a_readd_hint(tmp_path, monkeypatch):
    """Belt-and-suspenders at the wire boundary: whatever select() hands back, an empty
    bearer never gets attached (the pool's own selection already filters empty rows)."""
    _isolate(monkeypatch, tmp_path)
    monkeypatch.setenv("GLM_BASE_URL", "https://override.example/v4")
    adapter = ZaiAdapter()
    empty_entry = PooledCredential.from_dict("zai", _manual_entry(access_token="   "))

    class _StubPool:
        def select(self):
            return empty_entry

    with patch.object(adapter, "_load_pool", return_value=_StubPool()):
        with pytest.raises(RuntimeError, match="Re-add"):
            adapter.get_credential()


def test_static_key_has_no_retry_credential(tmp_path, monkeypatch):
    """No refresh, no rotation: an upstream 401/429 flows to the client (the server retries once
    only when an adapter hands it an alternate credential)."""
    _isolate(monkeypatch, tmp_path)
    _write_auth_store(tmp_path, pool_entries=[_manual_entry(access_token=_TEST_KEY)])
    monkeypatch.setenv("GLM_BASE_URL", "https://override.example/v4")
    adapter = ZaiAdapter()
    cred = adapter.get_credential()
    for status in (401, 429):
        assert adapter.get_retry_credential(failed_credential=cred, status_code=status) is None


def test_auth_hint_points_at_the_zai_login():
    assert ZaiAdapter().auth_hint == "hermes auth add zai"


# ---------------------------------------------------------------------------
# E2E: real proxy app + real ZaiAdapter against a fake upstream (ephemeral ports)
# ---------------------------------------------------------------------------

PROXY_TOKEN = "proxy-caller-token"
PROXY_AUTH = {"Authorization": f"Bearer {PROXY_TOKEN}"}


async def _start_runner(app: web.Application):
    """Spin up an aiohttp app on an ephemeral localhost port. Returns (runner, base_url)."""
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, host="127.0.0.1", port=0)
    await site.start()
    sockets = list(site._server.sockets)  # type: ignore[union-attr]
    port = sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}"


def test_proxy_forwards_with_the_zai_credential_and_strips_the_callers_token(tmp_path, monkeypatch):
    """The upstream sees only the adapter's resolved credential; the caller's proxy token and
    client-sent Authorization copies never reach it."""
    _isolate(monkeypatch, tmp_path)
    _write_auth_store(tmp_path, pool_entries=[_manual_entry()])

    async def run():
        seen: list[dict[str, str]] = []

        async def upstream(request):
            seen.append({k.lower(): v for k, v in request.headers.items()})
            return web.json_response({"echoed": True, "model_seen": "upstream"})

        upstream_app = web.Application()
        upstream_app.router.add_route("*", "/v1/chat/completions", upstream)
        upstream_runner, upstream_base = await _start_runner(upstream_app)
        monkeypatch.setenv("GLM_BASE_URL", f"{upstream_base}/v1")  # override: no detection, no network
        proxy_runner, proxy_base = await _start_runner(create_app(ZaiAdapter(), proxy_token=PROXY_TOKEN))
        try:
            async with aiohttp.ClientSession(headers=PROXY_AUTH) as session:
                async with session.post(
                    f"{proxy_base}/v1/chat/completions", json={"model": "glm-5.2"}
                ) as resp:
                    assert resp.status == 200
                    assert (await resp.json())["echoed"] is True
        finally:
            await proxy_runner.cleanup()
            await upstream_runner.cleanup()

        assert [h["authorization"] for h in seen] == [f"Bearer {_MANUAL_KEY}"]
        for headers in seen:
            assert PROXY_TOKEN not in headers.values()

    asyncio.run(run())


def test_proxy_streams_zai_sse_through_and_appends_done_once(tmp_path, monkeypatch):
    """GLM-style SSE passes through verbatim; the server appends the [DONE] sentinel exactly once
    when the upstream omits it."""
    _isolate(monkeypatch, tmp_path)
    _write_auth_store(tmp_path, pool_entries=[_manual_entry(access_token=_TEST_KEY)])

    async def run():
        frames = [
            b'data: {"choices":[{"delta":{"content":"GLM_OK"}}]}\n\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',
        ]

        async def sse(request):
            _ = await request.read()
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            for chunk in frames:
                await resp.write(chunk)
            await resp.write_eof()
            return resp

        upstream_app = web.Application()
        upstream_app.router.add_route("*", "/v1/chat/completions", sse)
        upstream_runner, upstream_base = await _start_runner(upstream_app)
        monkeypatch.setenv("GLM_BASE_URL", f"{upstream_base}/v1")
        proxy_runner, proxy_base = await _start_runner(create_app(ZaiAdapter(), proxy_token=PROXY_TOKEN))
        try:
            async with aiohttp.ClientSession(headers=PROXY_AUTH) as session:
                async with session.post(
                    f"{proxy_base}/v1/chat/completions", json={"model": "glm-5.2", "stream": True}
                ) as resp:
                    body = (await resp.read()).decode("utf-8")
        finally:
            await proxy_runner.cleanup()
            await upstream_runner.cleanup()

        for chunk in frames:
            assert chunk.decode("utf-8").strip() in body
        assert body.count("data: [DONE]") == 1
        assert body.rstrip().endswith("data: [DONE]")

    asyncio.run(run())
