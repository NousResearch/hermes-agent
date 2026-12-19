"""SDK provider contracts at the native registry boundary."""

from pathlib import Path
from typing import get_type_hints

import pytest

from agent import context_engine, image_gen_provider, memory_provider, video_gen_provider
from agent.browser_page_registry import backend_for_task
from hermes_sdk import context, memory, providers
from hermes_cli import plugins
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
