"""Every provider accepted by the SDK must work through the host or explain the refusal."""

import os
from importlib import import_module

import pytest

import providers
from agent.context_references import get_context_reference_providers
from agent.secret_sources.registry import get_source
from gateway import platform_adapter
from hermes_cli import plugins
from hermes_cli.plugin_host import is_hosted_object
from hermes_sdk import PolicyService, platform
from hermes_sdk import providers as spi
from plugins.computer_use import load_computer_use_provider
from plugins.memory import load_memory_provider
from tests._fixtures.provider_registry_isolation import isolated_provider_registry
from tests.hermes_cli.plugin_host_support import _home_with_plugins


def test_gateway_records_and_media_have_one_owner():
    for name in (
        "Inbound", "Outbound", "Receipt", "ChatInfo", "Media", "Attachment", "Dispatch",
        "ReportFailure", "ApprovalCard", "ClarifyCard", "PlatformAdapter",
    ):
        assert getattr(platform, name) is getattr(platform_adapter, name)
    assert not hasattr(platform, "SendResult")
    assert not hasattr(PolicyService, "download_image")


_REGISTRIES = {
    "BrowserProvider": "browser",
    "ImageGenProvider": "image_gen",
    "VideoGenProvider": "video_gen",
    "TTSProvider": "tts",
    "TranscriptionProvider": "transcription",
    "TerminalEnvironmentProvider": "terminal_env",
    "DelegationProvider": "delegation",
    "WebSearchProvider": "web_search",
}


def _registered(family):
    if family == "ContextReferenceProvider":
        return get_context_reference_providers()["sdktest"]
    if family == "ContextEngine":
        return plugins.get_plugin_context_engine()
    if family == "SecretSource":
        return get_source("sdktest")
    if family == "MemoryProvider":
        return load_memory_provider("sdktest")
    if family == "ComputerUseProvider":
        return load_computer_use_provider("sdktest")
    registry = import_module(f"agent.{_REGISTRIES[family]}_registry")
    return registry._registry.get_provider("sdktest")


_HEADER = """
import os
from hermes_sdk import Plugin
from hermes_sdk.models import ApiEndpoint
plugin = Plugin()
"""
_MODELS = {
    "ProviderProfile": 'ProviderProfile(name="sdktest", base_url="https://sdk.invalid", display_name=str(os.getpid()))',
    "ModelProvider": 'ModelProvider("sdktest", ApiEndpoint("https://sdk.invalid", ()), display_name=str(os.getpid()))',
}

_IN_PROCESS_ONLY = {
    "BrowserPageBackend": "register_browser_page_backend",
    "PlacementProvider": "register_placement_provider",
}


def _package(family):
    header = _HEADER + f"from hermes_sdk.providers import {family}\n"
    if family in _MODELS:
        return header + f"plugin.provider({_MODELS[family]})\n"
    declaration = "plugin.memory(Example)" if family == "MemoryProvider" else "plugin.provider(Example())"
    return header + f"""
class Example({family}):
    name = prefix = "sdktest"
    def process(self): return os.getpid()
    def is_available(self): return True
    def unused(self, *args, **kwargs): raise AssertionError("unexpected provider call")
    initialize = get_tool_schemas = generate = synthesize = transcribe = unused
    create_session = close_session = emergency_cleanup = create_environment = unused
    update_from_response = should_compress = compress = route_task = fetch = unused
    autocomplete = expand = evaluate = has_page = create_backend = plan_task = acquire = unused

{declaration}
"""


@pytest.mark.parametrize("family", [name for _, name in spi._families()] + ["MemoryProvider"])
def test_provider_round_trip(tmp_path, monkeypatch, family):
    home = _home_with_plugins(tmp_path, monkeypatch, {"sdktest": _package(family)})
    if family in _MODELS:
        (home / "plugins/sdktest/plugin.yaml").write_text("name: sdktest\nkind: model-provider\n")
        monkeypatch.setattr(providers, "_BUNDLED_PLUGINS_DIR", tmp_path / "bundled")
    manager = plugins.get_plugin_manager()
    with isolated_provider_registry():
        try:
            manager.discover_and_load(force=True)
            if family in _IN_PROCESS_ONLY:
                (failure,) = manager.failed_loads()
                assert failure.error
                assert _IN_PROCESS_ONLY[family] in failure.error
                assert "plugins.isolation: in_process" in failure.error
                return
            assert not manager.failed_loads()
            if family in _MODELS:
                profile = providers.get_provider_profile("sdktest")
                assert isinstance(profile, spi.ProviderProfile), providers.plugin_load_errors()
                assert profile.base_url == "https://sdk.invalid"
                assert int(profile.display_name) != os.getpid()
                return
            provider = _registered(family)
            if family == "ComputerUseProvider":  # refused until the host forwards ``input_fence``
                assert provider is None
                return
            assert isinstance(provider, getattr(spi, family)) and is_hosted_object(provider)
            assert provider.process() == manager._plugin_host().info["pid"] != os.getpid()
        finally:
            manager.unload()
            if host := manager._running_plugin_host():
                host.shutdown()
