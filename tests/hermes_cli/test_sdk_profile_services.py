"""Profile storage, settings ownership and cached media through the two SDK loaders."""

import json
import os
from pathlib import Path

import httpx
import pytest

import providers
from agent.runtime_scope import bind_profile_scope, bind_state, scope_for_profile
from hermes_cli import plugins
from hermes_cli.plugins_state import PluginState
from tests._fixtures.provider_registry_isolation import isolated_provider_registry
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tools.calls import handle_function_call


_MEDIA = """
from hermes_sdk import Plugin, ToolCall
from hermes_sdk.providers import ImageGenProvider

class Painter(ImageGenProvider):
    name = "paint"
    def generate(self, prompt, **kwargs):
        return {"success": True}

plugin = Plugin()
plugin.provider(Painter())

@plugin.tool
def paint_status(ctx: ToolCall, name: str, key: str):
    services = ctx.services
    setting = services.settings.provider("image_gen", name, key)
    path = services.policy.download_image("https://images.example.invalid/result")
    return [setting, path, (services.data_dir / "ledger").read_text()]
"""

_MODEL = """
import os
from hermes_sdk import Plugin
from hermes_sdk.providers import ProviderProfile

plugin = Plugin()

def build(services):
    class Local(ProviderProfile):
        def build_extra_body(self, **kwargs):
            try:
                services.secrets.get("UNDECLARED_FLAG")
            except ValueError:
                pass
            else:
                raise AssertionError("undeclared name accepted")
            return {"pid": os.getpid(), "folder": str(services.data_dir),
                    "matches": services.secrets.get("LISTING_VARIANT") == kwargs.get("variant")}
    return Local(name="listing")

plugin.model_provider(build)
"""


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_provider_reads_only_its_settings_and_caches_with_the_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    home = _home_with_plugins(tmp_path, monkeypatch, {"paint-plugin": _MEDIA}, isolation=mode)
    data = home / "plugin-data" / "paint-plugin"
    data.mkdir(parents=True)
    (data / "ledger").write_text("kept")
    with (home / "config.yaml").open("a") as config:
        config.write("image_gen:\n  paint:\n    model: canvas\n  other:\n    model: unrelated\n")
    calls: list[str] = []

    def receive(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"Content-Type": "image/jpeg"}, content=b"picture")

    def check(url: str) -> bool:
        calls.append(url)
        return True

    monkeypatch.setattr("utils.url_safety.is_safe_url", check)
    monkeypatch.setattr("utils.url_safety.create_ssrf_safe_client",
                        lambda **kw: httpx.Client(transport=httpx.MockTransport(receive), **kw))
    plugins.discover_plugins(force=True)
    manager = plugins.get_plugin_manager()
    try:
        assert not manager.failed_loads()
        result = json.loads(handle_function_call("paint_status", {"name": "paint", "key": "model"}))
        assert isinstance(result, list), result
        model, image, ledger = result
        assert (model, ledger) == ("canvas", "kept")
        assert Path(image).parent == home / "cache" / "generated" / "images"
        assert Path(image).suffix == ".jpg" and Path(image).read_bytes() == b"picture"
        for name, key in (("other", "model"), ("paint", "api_key")):
            assert "error" in json.loads(handle_function_call("paint_status", {"name": name, "key": key}))
        assert calls == ["https://images.example.invalid/result"]
    finally:
        manager.unload()
        if mode == "host":
            manager._plugin_host().shutdown()


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_model_storage_uses_the_package_id_in_the_serving_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    home = _home_with_plugins(tmp_path, monkeypatch, {"sample-model": _MODEL}, isolation=mode)
    (home / "plugins" / "sample-model" / "plugin.yaml").write_text(
        "name: sample-model\nkind: model-provider\nrequires_env: [LISTING_VARIANT]\n"
    )
    manager = plugins.get_plugin_manager()
    with isolated_provider_registry():
        try:
            manager.discover_and_load(force=True)
            profile = providers.get_provider_profile("listing")
            assert profile is not None, providers.plugin_load_errors()
            for variant in ("short", "long"):
                with bind_state(scope_for_profile(home), secrets={"LISTING_VARIANT": variant}, terminal=False):
                    reply = profile.build_extra_body(variant=variant)
                    assert reply and reply["matches"]
            assert reply and (reply["pid"] != os.getpid()) == (mode == "host")
            assert Path(reply["folder"]) == home / "plugin-data" / "sample-model"
            if mode == "in_process":
                sibling = tmp_path / "sibling"
                sibling.mkdir()
                with bind_profile_scope(sibling, hydrate_secrets=False):
                    other = profile.build_extra_body()
                    assert other and Path(other["folder"]) == sibling / "plugin-data" / "sample-model"
        finally:
            manager.unload()
            if mode == "host":
                manager._plugin_host().shutdown()


def test_existing_hashed_state_survives_an_upgrade(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hermes_cli.plugins_manifest import _portable_data_namespace

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    old = tmp_path / "plugin-data" / _portable_data_namespace("sample-ledger")
    old.mkdir(parents=True)
    (old / "state.json").write_text('{"marker": "saved"}')
    assert PluginState("sample-ledger").get("marker") == "saved"
