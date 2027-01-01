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
    from hermes_cli import auth, auth_zai_kimi
    from hermes_constants import get_hermes_home

    monkeypatch.setenv("GLM_API_KEY", "glm-cache-test")
    monkeypatch.delenv("GLM_BASE_URL", raising=False)
    calls = []
    detected = {"id": "cn", "base_url": "https://endpoint.example/v1", "model": "glm-test", "label": "China"}

    def detect(key):
        calls.append(key)
        return detected

    monkeypatch.setattr(auth, "detect_zai_endpoint", detect)
    assert resolve_api_key_provider_credentials("zai")["base_url"] == detected["base_url"]
    stored = json.loads((get_hermes_home() / "auth.json").read_text())
    assert stored["providers"]["zai"]["detected_endpoint"] == {
        "base_url": detected["base_url"], "endpoint_id": "cn", "model": "glm-test", "label": "China",
        "key_hash": hashlib.sha256(b"glm-cache-test").hexdigest()[:16], "probe_order": auth_zai_kimi._ZAI_PROBE_ORDER,
    }
    assert resolve_api_key_provider_credentials("zai")["base_url"] == detected["base_url"]
    assert calls == ["glm-cache-test"]


@pytest.mark.parametrize("answer", [
    {"id": "cn", "base_url": "https://open.bigmodel.cn/api/paas/v4", "model": "glm-5", "label": "China"},
    None,
])
@pytest.mark.parametrize("persist_fails", [False, True])
def test_concurrent_zai_resolutions_of_one_key_probe_once(monkeypatch, answer, persist_fails):
    import threading

    from hermes_cli import auth_zai_kimi
    from tests.waiting import wait_until

    default = "https://api.z.ai/api/paas/v4"
    monkeypatch.setattr(auth_zai_kimi, "_zai_probe_failed_until", {})
    monkeypatch.setattr(auth_zai_kimi, "_zai_unpersisted_endpoints", {})
    monkeypatch.setattr(auth_zai_kimi, "_zai_probe_outcomes", {})
    if persist_fails:
        monkeypatch.setattr("hermes_cli.auth._save_auth_store", lambda *a, **k: (_ for _ in ()).throw(OSError("ro")))
    lookups, calls, release = [], [], threading.Event()
    real_known = auth_zai_kimi._zai_cached_endpoint

    def counting_known(key_hash, default_url):
        known = real_known(key_hash, default_url)
        lookups.append(key_hash)
        return known

    def detect(api_key, timeout=8.0):
        calls.append(api_key)
        assert release.wait(timeout=30)
        return answer

    monkeypatch.setattr(auth_zai_kimi, "_zai_cached_endpoint", counting_known)
    monkeypatch.setattr("hermes_cli.auth.detect_zai_endpoint", detect)
    results = []
    threads = [threading.Thread(target=lambda: results.append(
        auth_zai_kimi.detect_cached_zai_base_url("glm-shared", default))) for _ in range(4)]
    for thread in threads:
        thread.start()
    try:
        wait_until(lambda: len(lookups) >= 5 and calls, timeout=10)
    finally:
        release.set()
        for thread in threads:
            thread.join(timeout=10)
    assert not any(thread.is_alive() for thread in threads)
    assert results == [answer["base_url"] if answer else default] * 4
    assert calls == ["glm-shared"]


def test_zai_waiter_reuses_the_probe_it_waited_for_after_auth_json_changed(monkeypatch):
    import threading

    from hermes_cli import auth, auth_zai_kimi
    from tests.waiting import wait_until

    monkeypatch.setattr(auth_zai_kimi, "_zai_probe_failed_until", {})
    monkeypatch.setattr(auth_zai_kimi, "_zai_unpersisted_endpoints", {})
    monkeypatch.setattr(auth_zai_kimi, "_zai_probe_outcomes", {})
    endpoint, calls, release = "https://a.example/v4", [], threading.Event()

    def detect(api_key, timeout=8.0):
        calls.append(api_key)
        assert release.wait(timeout=30)
        return {"id": "a", "base_url": endpoint, "model": "glm-5", "label": "A"}

    real_probe = auth_zai_kimi._zai_probe_and_persist

    def probe_then_overwrite(*args):
        result = real_probe(*args)
        with auth._auth_store_lock():  # another key's probe replaces the one detected endpoint slot
            store = auth._load_auth_store()
            auth._store_provider_state(store, "zai", {}, set_active=False)
            auth._save_auth_store(store)
        return result

    default = "https://api.z.ai/api/paas/v4"
    results, past_guard = [], threading.Event()
    waiter = threading.Thread(target=lambda: results.append(auth_zai_kimi.detect_cached_zai_base_url("glm-a", default)))

    class Guard:  # the waiter has taken its start time and is about to block on the key's lock
        def __init__(self):
            self.inner = threading.Lock()

        def __enter__(self):
            self.inner.acquire()

        def __exit__(self, *exc):
            self.inner.release()
            if threading.current_thread() is waiter:
                past_guard.set()

    monkeypatch.setattr("hermes_cli.auth.detect_zai_endpoint", detect)
    monkeypatch.setattr(auth_zai_kimi, "_zai_probe_and_persist", probe_then_overwrite)
    monkeypatch.setattr(auth_zai_kimi, "_zai_probe_locks_guard", Guard())
    first = threading.Thread(target=lambda: results.append(auth_zai_kimi.detect_cached_zai_base_url("glm-a", default)))
    first.start()
    wait_until(lambda: calls, timeout=10)
    waiter.start()
    assert past_guard.wait(10)
    release.set()
    first.join(10)
    waiter.join(10)
    assert results == [endpoint, endpoint]
    assert calls == ["glm-a"]


def test_zai_caller_still_in_its_first_lookup_reuses_a_probe_finishing_meanwhile(monkeypatch):
    import threading

    from hermes_cli import auth, auth_zai_kimi

    monkeypatch.setattr(auth_zai_kimi, "_zai_probe_failed_until", {})
    monkeypatch.setattr(auth_zai_kimi, "_zai_unpersisted_endpoints", {})
    monkeypatch.setattr(auth_zai_kimi, "_zai_probe_outcomes", {})
    endpoint, calls = "https://a.example/v4", []

    def detect(api_key, timeout=8.0):
        calls.append(api_key)
        return {"id": "a", "base_url": endpoint, "model": "glm-5", "label": "A"}

    real_probe, real_known = auth_zai_kimi._zai_probe_and_persist, auth_zai_kimi._zai_cached_endpoint

    def probe_then_overwrite(*args):
        result = real_probe(*args)
        with auth._auth_store_lock():  # another key's probe replaces the one detected endpoint slot
            store = auth._load_auth_store()
            auth._store_provider_state(store, "zai", {}, set_active=False)
            auth._save_auth_store(store)
        return result

    in_lookup, resume, late = threading.Event(), threading.Event(), []

    def known(key_hash, default_url):
        if threading.current_thread() is late[0] and not in_lookup.is_set():
            in_lookup.set()
            assert resume.wait(30)
        return real_known(key_hash, default_url)

    monkeypatch.setattr("hermes_cli.auth.detect_zai_endpoint", detect)
    monkeypatch.setattr(auth_zai_kimi, "_zai_probe_and_persist", probe_then_overwrite)
    monkeypatch.setattr(auth_zai_kimi, "_zai_cached_endpoint", known)
    default = "https://api.z.ai/api/paas/v4"
    results = []
    late.append(threading.Thread(target=lambda: results.append(auth_zai_kimi.detect_cached_zai_base_url("glm-a", default))))
    late[0].start()
    try:
        assert in_lookup.wait(10)
        assert auth_zai_kimi.detect_cached_zai_base_url("glm-a", default) == endpoint
    finally:
        resume.set()
        late[0].join(10)
    assert results == [endpoint]
    assert calls == ["glm-a"]


def test_zai_waiter_in_another_profile_probes_for_its_own_profile(monkeypatch, tmp_path):
    import threading

    from hermes_cli import auth_zai_kimi
    from tests.waiting import wait_until

    monkeypatch.setattr(auth_zai_kimi, "_zai_probe_failed_until", {})
    monkeypatch.setattr(auth_zai_kimi, "_zai_unpersisted_endpoints", {})
    monkeypatch.setattr(auth_zai_kimi, "_zai_probe_outcomes", {})
    endpoint, calls, release = "https://a.example/v4", [], threading.Event()

    def detect(api_key, timeout=8.0):
        calls.append(api_key)
        assert release.wait(timeout=30)
        return {"id": "a", "base_url": endpoint, "model": "glm-5", "label": "A"}

    default = "https://api.z.ai/api/paas/v4"
    results, past_guard = [], threading.Event()
    other = threading.Thread(target=lambda: results.append(auth_zai_kimi.detect_cached_zai_base_url("glm-a", default)))
    real_home = auth_zai_kimi.get_hermes_home

    def home():  # the second caller resolves under another profile
        return tmp_path / "other-profile" if threading.current_thread() is other else real_home()

    class Guard:
        def __init__(self):
            self.inner = threading.Lock()

        def __enter__(self):
            self.inner.acquire()

        def __exit__(self, *exc):
            self.inner.release()
            if threading.current_thread() is other:
                past_guard.set()

    monkeypatch.setattr("hermes_cli.auth.detect_zai_endpoint", detect)
    monkeypatch.setattr(auth_zai_kimi, "get_hermes_home", home)
    monkeypatch.setattr(auth_zai_kimi, "_zai_probe_locks_guard", Guard())
    first = threading.Thread(target=lambda: results.append(auth_zai_kimi.detect_cached_zai_base_url("glm-a", default)))
    first.start()
    try:
        wait_until(lambda: calls, timeout=10)
        other.start()
        assert past_guard.wait(10)
        wait_until(lambda: len(calls) == 2, timeout=10)  # not blocked behind the first profile's probe
    finally:
        release.set()
        first.join(10)
        if other.is_alive() or other.ident:
            other.join(10)
    assert results == [endpoint, endpoint]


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
    from agent.credential_pool.seeding import _seed_from_env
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


def test_pool_choice_keeps_resolver_key(monkeypatch):
    from hermes_cli.runtime_provider import PoolChoice
    monkeypatch.setattr("hermes_cli.runtime_provider.load_pool", lambda *a: pytest.fail("pool loaded"))
    assert PoolChoice().choose("kimi-coding", "kimi-coding", None, "https://example.test") is None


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


def test_model_options_does_not_wait_on_zai_detection_but_its_background_reads_do(monkeypatch):
    """Regression for #172595: the model picker must not wait on endpoint detection, while a background
    refresh it spawns (context copied) still resolves the detected endpoint."""
    import contextvars
    import threading

    from hermes_cli import auth_zai_kimi, inventory

    default = "https://api.z.ai/api/paas/v4"
    coding = "https://api.z.ai/api/coding/paas/v4"
    monkeypatch.setattr(auth_zai_kimi, "_zai_probe_failed_until", {})
    monkeypatch.setattr(auth_zai_kimi, "_zai_unpersisted_endpoints", {})
    monkeypatch.setattr(auth_zai_kimi, "_zai_probe_outcomes", {})
    release, answered = threading.Event(), threading.Event()
    background, workers = [], []

    def detect(api_key, timeout=8.0):
        release.wait(timeout=10)
        answered.set()
        return {"id": "coding-global", "base_url": coding, "model": "glm-test", "label": "Global"}

    def resolve():
        return auth_zai_kimi.detect_cached_zai_base_url("glm-slow", default)

    def build(ctx, **kwargs):
        assert resolve() == default
        assert not answered.is_set()
        worker = threading.Thread(target=contextvars.copy_context().run, args=(lambda: background.append(resolve()),))
        worker.start()
        workers.append(worker)
        return {"providers": [], "model": "", "provider": ""}

    monkeypatch.setattr("hermes_cli.auth.detect_zai_endpoint", detect)
    monkeypatch.setattr(inventory, "build_models_payload", build)
    monkeypatch.setattr(inventory, "_prewarm_pricing_async", lambda *args, **kwargs: None)
    try:
        inventory.build_model_options_payload(inventory.load_picker_context())
    finally:
        release.set()
    workers[0].join(timeout=10)
    assert background == [coding]
