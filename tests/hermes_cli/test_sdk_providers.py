"""SDK provider contracts at the native registry boundary."""

import importlib
from pathlib import Path
from typing import get_type_hints

import pytest

from agent import (
    context_engine,
    image_gen_provider,
    memory_provider,
    terminal_env_provider,
    video_gen_provider,
)
from agent.browser_page_registry import backend_for_task
from agent.credential_pool import logins
from cron.execution_identity import CronExecution
from gateway.platforms import plugin as gateway_plugin
from hermes_cli import plugin_events, plugin_media, plugins
from hermes_sdk import (
    context,
    hooks,
    memory,
    models,
    platform,
    providers,
    services,
    terminal,
)
from providers import model
from tests.hermes_cli.plugin_host_support import _home_with_plugins


def test_public_contracts_are_the_host_types() -> None:
    for sdk, native in ((context, context_engine), (memory, memory_provider)):
        for name in sdk.__all__:
            assert getattr(sdk, name) is getattr(native, name)
    assert get_type_hints(memory.MemoryProvider.bind_store)["store"] is memory.MemoryStore
    for name in (
        "error_response", "resolve_aspect_ratio", "DEFAULT_ASPECT_RATIO", "save_b64_image",
        "normalize_reference_images", "save_url_image",
    ):
        assert getattr(providers, name) is getattr(image_gen_provider, name)
    assert providers.video_error is video_gen_provider.error_response
    assert providers.save_url_video is video_gen_provider.save_url_video
    from tools.computer_use import backend
    from cron.blueprint_catalog import BlueprintSlot
    from hermes_cli.plugins_idle_tasks import IdleTaskRun

    for name in ("ComputerUseBackend", "ComputerUseProvider", "ActionResult", "CaptureResult", "UIElement", "InputTarget"):
        assert name in providers.__all__ and getattr(providers, name, None) is getattr(backend, name)
    for name in ("Completions", "AsyncCompletions", "AcpOptions"):
        assert getattr(models, name, None) is getattr(model, name)
    assert getattr(services, "BlueprintSlot", None) is BlueprintSlot
    assert getattr(services, "IdleTaskRun", None) is IdleTaskRun



def test_terminal_exports() -> None:
    assert terminal.transform_output is hooks.terminal.transform_output
    for name in (
        "HostLaunch", "HostSandbox", "ProcessHandle", "SandboxMount", "ScriptBackend", "ShellBackend", "ShellPolicy",
        "ShellScript", "TerminalEnvironment", "TerminalEnvironmentProvider",
    ):
        assert getattr(terminal, name) is getattr(terminal_env_provider, name)
    for module, names in (
        ("hermes_constants", ("SCRATCH_DIR_MARKER_ENV", "SCRATCH_TMP_ENV_VARS")),
        ("hermes_cli.config_defaults", ("DEFAULT_SANDBOX_IMAGE",)),
        ("terminal_backends.environment", ("EnvironmentConnectionError",)),
        ("terminal_backends.path_utils", ("sanitize_task_id_for_path",)),
    ):
        for name in names:
            assert name in terminal.__all__ and getattr(terminal, name) is getattr(importlib.import_module(module), name)


def test_model_exports() -> None:
    for name in ("ApiEndpoint", "ExternalProcess", "ModelProvider", "ClientFactory", "ProcessClient", "ClientOptions"):
        assert getattr(models, name) is getattr(model, name)
    for name in ("ExternalLogin", "ExternalLogins", "LoginState"):
        assert getattr(models, name) is getattr(logins, name)


def test_service_exports() -> None:
    assert services.CronExecution is CronExecution
    for name in ("PluginInventory", "RegisteredTool", "RegisteredPlugin"):
        assert getattr(services, name) is getattr(plugin_events, name)
    for name in ("SpeechSettings", "Transcript", "SpeechAudio", "NativeImage"):
        assert getattr(services, name) is getattr(plugin_media, name)
    assert not hasattr(services, "SubagentEvent")
    assert platform.CardAdapter is gateway_plugin.CardAdapter
    assert platform.PluginAdapter is gateway_plugin.PluginAdapter


_PAGES = """
from hermes_sdk import Plugin
from hermes_sdk.providers import BrowserPageBackend, PageValue, is_page_value

class Pages(BrowserPageBackend):
    name = "sdk-pages"
    def has_page(self, task_id): return task_id == "ready"
    def evaluate(self, task_id, expression, *, secret) -> PageValue:
        answer = {"title": "Demo"}
        assert is_page_value(answer)
        return answer

plugin = Plugin()
plugin.provider(Pages())
"""


def test_bundled_page_backend_follows_activation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = _home_with_plugins(tmp_path, monkeypatch, {"pages": _PAGES}, isolation="in_process")
    (home / "plugins/pages").rename(tmp_path / "bundled/pages")
    plugins.discover_plugins(force=True)
    manager = plugins.get_plugin_manager()
    try:
        assert not manager.failed_loads()
        backend = backend_for_task("ready")
        assert backend is not None
        assert backend.evaluate("ready", "document.title", secret=False) == {"title": "Demo"}
    finally:
        manager.unload()
    assert backend_for_task("ready") is None
