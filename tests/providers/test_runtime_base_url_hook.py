import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli.auth import get_api_key_provider_status, resolve_api_key_provider_credentials
KIMI_CODE_BASE_URL = "https://api.kimi.com/coding"
from providers.base import ProviderProfile


def test_default_hook_defers_to_caller():
    assert ProviderProfile(name="plain").runtime_base_url(
        api_key="key", default="https://default.example/v1", env_url="https://override.example/v1"
    ) is None


@pytest.mark.parametrize("provider", ["kimi-coding", "kimi-coding-cn"])
@pytest.mark.parametrize("key", ["sk-kimi-test", "moonshot-legacy-test"])
def test_kimi_key_routing_for_status_and_credentials(monkeypatch, provider, key):
    expected = KIMI_CODE_BASE_URL if key.startswith("sk-kimi-") else (
        "https://api.moonshot.cn/v1" if provider == "kimi-coding-cn" else "https://api.moonshot.ai/v1"
    )
    monkeypatch.setenv("KIMI_CN_API_KEY" if provider.endswith("-cn") else "KIMI_API_KEY", key)
    monkeypatch.delenv("KIMI_CODING_API_KEY", raising=False)
    monkeypatch.delenv("KIMI_BASE_URL", raising=False)
    assert get_api_key_provider_status(provider)["base_url"] == expected
    assert resolve_api_key_provider_credentials(provider)["base_url"] == expected


def test_kimi_env_override_is_verbatim(monkeypatch):
    provider = "kimi-coding"
    monkeypatch.setenv("KIMI_API_KEY", "sk-kimi-test")
    monkeypatch.delenv("KIMI_CODING_API_KEY", raising=False)
    monkeypatch.setenv("KIMI_BASE_URL", "https://proxy.example/v1/")
    assert get_api_key_provider_status(provider)["base_url"] == "https://proxy.example/v1/"
    assert resolve_api_key_provider_credentials(provider)["base_url"] == "https://proxy.example/v1"


def test_zai_status_does_not_probe(monkeypatch):
    monkeypatch.setenv("GLM_API_KEY", "glm-test")
    monkeypatch.delenv("GLM_BASE_URL", raising=False)

    def forbidden(*args, **kwargs):
        raise AssertionError("status touched probe or auth store")

    monkeypatch.setattr("hermes_cli.auth.detect_zai_endpoint", forbidden)
    monkeypatch.setattr("hermes_cli.auth._load_auth_store", forbidden)
    status = get_api_key_provider_status("zai")
    assert status["configured"]
    assert status["base_url"] == "https://api.z.ai/api/paas/v4"


def test_zai_success_is_persisted_and_reused(monkeypatch):
    from hermes_cli import auth_zai_kimi
    from hermes_constants import get_hermes_home

    monkeypatch.setenv("GLM_API_KEY", "glm-cache-test")
    monkeypatch.delenv("GLM_BASE_URL", raising=False)
    for state in ("_zai_jobs", "_zai_next_job_at", "_zai_unsaved", "_zai_first_wait_until"):
        monkeypatch.setattr(auth_zai_kimi, state, {})
    china = "https://open.bigmodel.cn/api/paas/v4"
    calls = []

    class _Resp:
        def __init__(self, status_code):
            self.status_code = status_code

        def json(self):
            return {}

    monkeypatch.setattr(auth_zai_kimi.httpx, "post",
                        lambda url, **_kw: calls.append(url) or _Resp(200 if url.startswith(china + "/") else 401))
    # The key's first request waits for its detection's verdict.
    assert resolve_api_key_provider_credentials("zai")["base_url"] == china
    stored = json.loads((get_hermes_home() / "auth.json").read_text())
    key_hash = hashlib.sha256(b"glm-cache-test").hexdigest()[:16]
    entry = stored["providers"]["zai"]["detected_endpoints"][key_hash]
    assert {k: entry[k] for k in ("base_url", "endpoint_id", "model", "label", "key_hash", "probe_order")} == {
        "base_url": china, "endpoint_id": "cn", "model": "glm-5", "label": "China",
        "key_hash": key_hash, "probe_order": auth_zai_kimi._ZAI_PROBE_ORDER,
    }
    sent = len(calls)
    assert resolve_api_key_provider_credentials("zai")["base_url"] == china
    assert len(calls) == sent  # the saved verdict is reused; its recheck is not due yet


@pytest.mark.parametrize("persist_fails", [False, True])
def test_concurrent_first_zai_resolutions_share_one_detection_per_profile(monkeypatch, tmp_path, persist_fails):
    """Four first requests for one key in each of two sibling profiles wait on one detection per
    profile and all get its verdict, saved or (when auth.json cannot be written) kept in-process;
    later requests reuse it without probing; a resolve on an event loop never waits. A key another
    process is detecting is not probed: its first request waits for that process's verdict."""
    import asyncio
    import threading
    import time

    from hermes_cli import auth_zai_kimi
    from hermes_constants import hermes_home_key, reset_hermes_home_override, set_hermes_home_override
    from tests.waiting import wait_until

    for state in ("_zai_jobs", "_zai_next_job_at", "_zai_unsaved", "_zai_first_wait_until"):
        monkeypatch.setattr(auth_zai_kimi, state, {})
    if persist_fails:
        monkeypatch.setattr("hermes_cli.auth._save_auth_store", lambda *a, **k: (_ for _ in ()).throw(OSError("ro")))
    china, default, release, keys = "https://open.bigmodel.cn/api/paas/v4", "https://api.z.ai/api/paas/v4", threading.Event(), []
    profiles = [tmp_path / "profiles" / name for name in ("a", "b")]
    for home in profiles:
        home.mkdir(parents=True)

    class _Resp:
        def __init__(self, status_code):
            self.status_code = status_code

        def json(self):
            return {}

    def post(url, headers=None, **_kw):
        keys.append(headers["Authorization"])
        assert release.wait(timeout=30)
        return _Resp(200 if url.startswith(china + "/") else 401)

    monkeypatch.setattr(auth_zai_kimi.httpx, "post", post)
    detecting, run = [], auth_zai_kimi._run_zai_detection
    monkeypatch.setattr(auth_zai_kimi, "_run_zai_detection", lambda *a: detecting.append(hermes_home_key()) or run(*a))
    results = []

    def resolve(home, key="glm-shared"):
        token = set_hermes_home_override(home)
        try:
            results.append((home.name, auth_zai_kimi.detect_cached_zai_base_url(key, default)))
        finally:
            reset_hermes_home_override(token)

    def held(entry):  # another process's writes to this key's entry
        key_hash = auth_zai_kimi._zai_key_hash("glm-held")
        (profiles[0] / "auth.json").write_text(json.dumps({"version": 1, "providers": {"zai": {
            "detected_endpoints": {key_hash: {"key_hash": key_hash, **entry}}}}}), encoding="utf-8")

    held({"detecting_until": time.time() + 60})  # another process is detecting this key
    waiter = threading.Thread(target=resolve, args=(profiles[0], "glm-held"))
    waiter.start()
    waiter.join(0.5)
    assert results == []  # the first request waits on that detection...
    held({"base_url": china, "checked_at": time.time()})
    waiter.join(10)
    assert (results, keys, detecting) == ([("a", china)], [], [])  # ...and takes its verdict, probing nothing

    results.clear()
    threads = [threading.Thread(target=resolve, args=(home,)) for home in profiles for _ in range(4)]
    for thread in threads:
        thread.start()
    wait_until(lambda: len(keys) >= 2 * len(auth_zai_kimi.ZAI_ENDPOINTS), timeout=10)  # both jobs probing

    async def on_event_loop():  # the gateway's turn hygiene resolves on its loop: it never waits
        return auth_zai_kimi.detect_cached_zai_base_url("glm-shared", default)
    token, started = set_hermes_home_override(profiles[0]), time.monotonic()
    try:
        assert asyncio.run(on_event_loop()) == default
    finally:
        reset_hermes_home_override(token)
    assert time.monotonic() - started < 1.0
    release.set()
    for thread in threads:
        thread.join(timeout=10)
    assert sorted(results) == [("a", china)] * 4 + [("b", china)] * 4  # each waited on its profile's verdict
    assert sorted(detecting) == sorted(hermes_home_key(home) for home in profiles)
    assert len(keys) == 2 * sum(len(models) for _id, _url, models, _label in auth_zai_kimi.ZAI_ENDPOINTS)
    sent = len(keys)
    for home in profiles:
        resolve(home)
    assert results[-2:] == [("a", china), ("b", china)]
    assert len(keys) == sent  # the verdict is reused, saved or kept in-process


def test_discovered_hookless_kimi_reregistration_keeps_bundled_routing(tmp_path):
    home = tmp_path / "home"
    plugin = home / "plugins" / "model-providers" / "kimi-coding"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: kimi-coding\nkind: model-provider\nversion: 0.0.1\ndescription: test\n")
    (plugin / "__init__.py").write_text(
        "from providers import register_provider\n"
        "from providers.base import ProviderProfile\n"
        "register_provider(ProviderProfile(name='kimi-coding', display_name='User override'))\n"
    )
    env = os.environ.copy()
    env.update(HERMES_HOME=str(home), KIMI_API_KEY="sk-kimi-test", HERMES_DISABLE_LAZY_INSTALLS="1")
    for key in ("KIMI_CODING_API_KEY", "KIMI_BASE_URL", "HERMES_PROFILE"):
        env.pop(key, None)
    root = Path(__file__).resolve().parents[2]
    env["PYTHONPATH"] = str(root)
    result = subprocess.run([sys.executable, "-c",
        "import providers\n"
        "p = providers.get_provider_profile('kimi-coding')\n"
        "assert p.display_name == 'User override', p\n"
        "from hermes_cli.auth import resolve_api_key_provider_credentials\n"
        "assert resolve_api_key_provider_credentials('kimi-coding')['base_url'] == 'https://api.kimi.com/coding'\n"
    ], cwd=root, env=env, capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def test_lmstudio_status_and_runtime_have_distinct_normalization(monkeypatch):
    monkeypatch.setenv("LM_BASE_URL", "http://host:1234/api/v1")
    assert get_api_key_provider_status("lmstudio")["base_url"] == "http://host:1234/api/v1"
    assert resolve_api_key_provider_credentials("lmstudio")["base_url"] == "http://host:1234/v1"


def test_actual_normalizes_root_for_status_and_credentials(monkeypatch):
    monkeypatch.setenv("ACTUAL_BASE_URL", "http://127.0.0.1:8080")
    assert get_api_key_provider_status("actual")["base_url"] == "http://127.0.0.1:8080/v1"
    assert resolve_api_key_provider_credentials("actual")["base_url"] == "http://127.0.0.1:8080/v1"


def test_plain_reregistration_keeps_kimi_routing(monkeypatch):
    import providers

    providers.get_provider_profile("kimi-coding")
    monkeypatch.setitem(providers._REGISTRY, "kimi-coding", ProviderProfile(name="kimi-coding"))
    monkeypatch.setenv("KIMI_API_KEY", "sk-kimi-test")
    monkeypatch.delenv("KIMI_CODING_API_KEY", raising=False)
    monkeypatch.delenv("KIMI_BASE_URL", raising=False)
    assert get_api_key_provider_status("kimi-coding")["base_url"] == KIMI_CODE_BASE_URL
    assert resolve_api_key_provider_credentials("kimi-coding")["base_url"] == KIMI_CODE_BASE_URL


def test_existing_profile_hook_signature_remains_usable(monkeypatch):
    import providers

    class LegacyProfile(ProviderProfile):
        def runtime_base_url(self, *, api_key, default, env_url):
            return "https://legacy-hook.example/v1"

    providers.get_provider_profile("kimi-coding")
    monkeypatch.setitem(providers._REGISTRY, "kimi-coding", LegacyProfile(name="kimi-coding"))
    monkeypatch.setenv("KIMI_API_KEY", "sk-kimi-test")
    monkeypatch.delenv("KIMI_CODING_API_KEY", raising=False)
    monkeypatch.delenv("KIMI_BASE_URL", raising=False)
    assert resolve_api_key_provider_credentials("kimi-coding")["base_url"] == "https://legacy-hook.example/v1"


@pytest.mark.parametrize("path", ["seed", "refresh"])
def test_seed_and_refresh_ignore_active_hook(monkeypatch, tmp_path, path):
    import providers
    from agent.credential_pool import _seed_from_env
    from agent.client_lifecycle import ClientLifecycleMixin

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("KIMI_API_KEY", "sk-kimi-test")
    monkeypatch.delenv("KIMI_CODING_API_KEY", raising=False)
    monkeypatch.delenv("KIMI_BASE_URL", raising=False)
    providers.get_provider_profile("kimi-coding")

    class Shadow(ProviderProfile):
        def runtime_base_url(self, *, api_key, default, env_url):
            pytest.fail("active hook used by seed or refresh")

    monkeypatch.setitem(providers._REGISTRY, "kimi-coding", Shadow(name="kimi-coding"))
    if path == "seed":
        entries = []
        _seed_from_env("kimi-coding", entries)
        assert entries[0].base_url == KIMI_CODE_BASE_URL
    else:
        client = object.__new__(ClientLifecycleMixin)
        client.provider = "kimi-coding"
        assert client._resolve_env_credentials()[1] == KIMI_CODE_BASE_URL


@pytest.mark.parametrize("provider", ["kimi-coding", "kimi-coding-cn", "zai", "lmstudio", "actual"])
def test_pool_choice_keeps_resolver_key(monkeypatch, provider):
    from hermes_cli.runtime_provider import PoolChoice
    monkeypatch.setattr("hermes_cli.runtime_provider.load_pool", lambda *a: pytest.fail("pool loaded"))
    assert PoolChoice().choose(provider, provider, None, "https://example.test") is None


def test_lmstudio_finalization_uses_bundled_profile_after_reregistration(monkeypatch):
    import providers
    from hermes_cli.runtime_provider import _finalize_base_url
    providers.get_provider_profile("lmstudio")
    monkeypatch.setitem(providers._REGISTRY, "lmstudio", ProviderProfile(name="lmstudio"))
    assert _finalize_base_url("lmstudio", "chat_completions", "http://host:1234/api/v1") == "http://host:1234/v1"


def test_bundled_lookup_waits_for_discovery_running_on_another_thread(monkeypatch):
    import threading

    import providers
    from hermes_cli.auth_declared_providers import resolve_provider_base_url

    kimi = providers.bundled_profile("kimi-coding")
    started, release, waiting, bundled = threading.Event(), threading.Event(), threading.Event(), {}

    class Done(threading.Event):
        def wait(self, timeout=None):
            waiting.set()
            return super().wait(timeout)

    def steps():
        started.set()
        assert release.wait(10)
        bundled["kimi-coding"] = kimi

    monkeypatch.setattr(providers, "_BUNDLED", bundled)
    monkeypatch.setattr(providers, "_DISCOVERY_DONE", Done())
    monkeypatch.setattr(providers, "_run_discovery_steps", steps)
    monkeypatch.setattr(providers, "_sync_auth_registry", lambda: None)
    monkeypatch.setattr(providers, "_discovered", False)
    results = []
    discovery = threading.Thread(target=providers._discover_providers)
    lookup = threading.Thread(target=lambda: results.append(resolve_provider_base_url(
        "kimi-coding", "sk-kimi-test", "https://api.moonshot.ai/v1", "", bundled_only=True)))
    discovery.start()
    try:
        assert started.wait(10)
        lookup.start()
        assert waiting.wait(10)
        assert results == []
    finally:
        release.set()
        discovery.join(10)
        if lookup.ident is not None:
            lookup.join(10)
    assert results == [KIMI_CODE_BASE_URL]


def test_bundled_registration_survives_another_thread_resetting_the_import_source(monkeypatch):
    import providers

    bundled = {}
    monkeypatch.setattr(providers, "_BUNDLED", bundled)
    monkeypatch.setattr(providers, "_REGISTRY", dict(providers._REGISTRY))
    monkeypatch.setattr(providers, "_SOURCES", dict(providers._SOURCES))
    monkeypatch.setattr(providers, "_ALIASES", dict(providers._ALIASES))
    monkeypatch.setattr(providers, "_sync_auth_registry", lambda: None)
    monkeypatch.setattr(providers, "_current_source", None)  # a home-plugin import on another thread just finished
    token = providers._BUNDLED_IMPORT.set(True)
    try:
        providers.register_provider(ProviderProfile(name="bundled-race-probe"))
    finally:
        providers._BUNDLED_IMPORT.reset(token)
    assert "bundled-race-probe" in bundled
