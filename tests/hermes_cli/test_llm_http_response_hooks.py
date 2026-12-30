"""Early HTTP observations use normal plugin discovery, profile and unload ownership."""

import contextvars
import os
import subprocess
import sys
import threading
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import hermes_yaml as yaml
import httpx
import pytest

from agent.served_model import install_llm_response_hook
from hermes_cli import plugins


_PLUGIN = '''
SEEN = []

def fail_on_created(status_code):
    if status_code == 201:
        raise RuntimeError("observer failed")

def observe(status_code, get_header):
    SEEN.append((status_code, [get_header(name) for name in (
        "x-request-id", "missing", "duplicate", "oversized", "x" * 129, "non-ascii-\\u2603")]))
    return {"action": "block"}

def register(ctx):
    ctx.register_hook("llm_http_response", fail_on_created)
    ctx.register_hook("llm_http_response", observe)
'''


@pytest.fixture
def plugin_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    directory = home / "plugins" / "observer"
    directory.mkdir(parents=True)
    (directory / "plugin.yaml").write_text("name: observer\nversion: '1.0'\n", encoding="utf-8")
    (directory / "__init__.py").write_text(_PLUGIN, encoding="utf-8")
    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": {"enabled": ["observer"]}}), encoding="utf-8")
    bundled = tmp_path / "bundled"
    bundled.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(plugins, "get_bundled_plugins_dir", lambda: bundled)
    monkeypatch.setattr(plugins, "_plugin_manager", None)
    monkeypatch.setattr(plugins, "_plugin_managers_by_home", {})
    manager = plugins.get_plugin_manager()
    yield home, manager
    manager.unload()


def _client(status=200):
    return httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(status, headers=[
        ("x-request-id", "receipt"), ("duplicate", "a"), ("duplicate", "b"),
        ("oversized", "v" * 4097),
    ], stream=httpx.ByteStream(b"unchanged"))))


def test_response_observer_is_early_readonly_and_fail_open(plugin_home):
    _, manager = plugin_home
    with _client(201) as client:
        sdk = SimpleNamespace(_client=client)
        assert install_llm_response_hook(sdk) is sdk
        install_llm_response_hook(sdk)
        with client.stream("GET", "https://example.test") as response:
            assert not response.is_stream_consumed
            module = manager._plugins["observer"].module
            assert module.SEEN == [(201, ["receipt", None, None, None, None, None])]
            assert response.status_code == 201  # callback's block directive is not policy
            assert response.read() == b"unchanged"


def test_cached_client_uses_current_profile_and_registration(plugin_home, tmp_path):
    _, manager = plugin_home
    with _client() as client:
        install_llm_response_hook(SimpleNamespace(_client=client))
        client.get("https://example.test")
        previous = manager._plugins["observer"].module.SEEN
        assert len(previous) == 1
        other = tmp_path / "other"
        other.mkdir()
        with plugins._plugin_home_scope(other):
            client.get("https://example.test")
        assert len(previous) == 1
        manager.unload("observer")
        client.get("https://example.test")
        assert len(previous) == 1
        manager.discover_and_load(force=True)
        client.get("https://example.test")
        assert manager._plugins["observer"].module.SEEN == [(200, ["receipt", None, None, None, None, None])]


def test_response_is_not_held_behind_a_plugin_reload(plugin_home):
    """A reload sweep holds the discovery lock while plugins re-register. A model response that
    arrives meanwhile reaches the SDK without waiting for the sweep."""
    _, manager = plugin_home
    manager.discover_and_load()
    sweep_running, sweep_may_finish = threading.Event(), threading.Event()

    def sweep():
        with manager._discovery_lock:
            sweep_running.set()
            sweep_may_finish.wait(timeout=30)

    holder = threading.Thread(target=sweep, daemon=True)
    with _client() as client:
        install_llm_response_hook(SimpleNamespace(_client=client))
        request = threading.Thread(
            target=contextvars.copy_context().run, args=(client.get, "https://example.test"), daemon=True)
        holder.start()
        assert sweep_running.wait(timeout=10)
        try:
            request.start()
            request.join(timeout=5)
            arrived_during_sweep = not request.is_alive()
        finally:
            sweep_may_finish.set()
            holder.join(timeout=10)
            request.join(timeout=10)
    assert arrived_during_sweep
    assert [status for status, _ in manager._plugins["observer"].module.SEEN] == [200]


def test_async_callbacks_and_shell_hooks_are_refused(plugin_home):
    from agent.shell_hooks.spec import _parse_hooks_block

    _, manager = plugin_home
    context = plugins.PluginContext(plugins.PluginManifest(name="async-observer"), manager)

    async def observe(status_code, get_header):
        return None

    with pytest.raises(TypeError, match="synchronous"):
        context.register_hook("llm_http_response", observe)
    for hook in ("llm_http_response", "pre_turn"):
        assert _parse_hooks_block({hook: [{"command": "observe"}]}) == []


def test_bedrock_clone_retains_response_observation(plugin_home):
    from agent.anthropic_adapter import _pin_bedrock_auth

    _, manager = plugin_home
    with ExitStack() as cleanup:
        def sdk_copy(_source, **_overrides):
            return SimpleNamespace(_client=cleanup.enter_context(_client()), api_key="")

        original = install_llm_response_hook(_pin_bedrock_auth(
            sdk_copy(None), {"api_key": "test-key"}, sdk_copy,
        ))
        for sender in (original, original.with_options()):
            sender._client.get("https://example.test")
        assert [status for status, _ in manager._plugins["observer"].module.SEEN] == [200, 200]


@pytest.mark.platforms("any")
@pytest.mark.parametrize("keyword_hook", [False, True])
@pytest.mark.parametrize("hook", ["llm_http_response", "pre_turn"])
def test_plugin_host_refuses_in_process_hooks(plugin_home, keyword_hook, hook):
    from hermes_cli.plugin_isolation_audit import audit_plugin_dir

    home, manager = plugin_home
    source = home / "plugins" / "observer" / "__init__.py"
    registration = f'hook_name="{hook}", callback=' if keyword_hook else f'"{hook}", '
    source.write_text(_PLUGIN.replace('register_hook("llm_http_response", ', 'register_hook(' + registration),
                      encoding="utf-8")
    (home / "config.yaml").write_text(yaml.safe_dump({
        "plugins": {"enabled": ["observer"], "isolation": "host"},
    }), encoding="utf-8")
    assert audit_plugin_dir(home / "plugins" / "observer").verdict == "in_process"
    try:
        manager.discover_and_load()
        assert hook in manager._plugins["observer"].error
        assert not manager.has_hook(hook)
    finally:
        manager._plugin_host().shutdown()


def test_importing_the_observer_module_leaves_httpx_unloaded():
    """The client builders import agent.served_model at startup; httpx loads when a client is built."""
    root = Path(__file__).resolve().parents[2]
    child = subprocess.run(
        [sys.executable, "-c", "import sys, agent.served_model; print('httpx' in sys.modules)"],
        cwd=root, env={**os.environ, "PYTHONPATH": str(root), "PYTHONDONTWRITEBYTECODE": "1"},
        text=True, capture_output=True, timeout=60, check=False)
    assert child.returncode == 0, child.stderr
    assert child.stdout.strip() == "False"
