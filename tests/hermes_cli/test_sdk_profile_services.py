"""Profile storage, settings ownership and cached media through the two SDK loaders."""

import json
import os
from pathlib import Path

import httpx
import pytest

import providers
from agent.runtime_scope import bind_profile_scope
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
            return {"pid": os.getpid(), "folder": str(services.data_dir)}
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
    (home / "plugins" / "sample-model" / "plugin.yaml").write_text("name: sample-model\nkind: model-provider\n")
    manager = plugins.get_plugin_manager()
    with isolated_provider_registry():
        try:
            manager.discover_and_load(force=True)
            profile = providers.get_provider_profile("listing")
            assert profile is not None, providers.plugin_load_errors()
            reply = profile.build_extra_body()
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


def test_services_exports_include_media_oauth_and_state() -> None:
    from hermes_sdk import services

    for name in ("MediaKind", "OAuthState", "OAuthFailure", "StateService"):
        assert name in services.__all__
        assert hasattr(services, name)


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_state_service_and_media_dir_follow_owning_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    home = _home_with_plugins(
        tmp_path,
        monkeypatch,
        {
            "vault": (
                "from hermes_sdk import Plugin, ToolCall\n"
                "plugin = Plugin()\n"
                "@plugin.tool\n"
                "def state_probe(ctx: ToolCall, op: str, key: str, value: str = ''):\n"
                "    st = ctx.services.state\n"
                "    if op == 'set': st.set(key, value); return 'ok'\n"
                "    if op == 'del': st.delete(key); return 'ok'\n"
                "    return {'val': st.get(key, 'missing'), 'media': str(ctx.services.media_dir('audio')), 'home': str(ctx.services.profile_home)}\n"
            ),
        },
        isolation=mode,
    )
    plugins.discover_plugins(force=True)
    manager = plugins.get_plugin_manager()
    other = tmp_path / "other-profile"
    other.mkdir()
    try:
        assert not manager.failed_loads()
        assert handle_function_call("state_probe", {"op": "del", "key": "absent"}) == "ok"
        assert handle_function_call("state_probe", {"op": "set", "key": "k", "value": "v1"}) == "ok"
        assert json.loads(handle_function_call("state_probe", {"op": "get", "key": "k"})) == {
            "val": "v1",
            "media": str(home / "cache" / "generated" / "audio"),
            "home": str(home),
        }
        token = set_hermes_home_override(other)
        try:
            from tools.registry import registry
            entry = registry.get_entry("state_probe", scope=manager.scope_key)
            assert entry is not None
            res = json.loads(entry.handler({"op": "get", "key": "k"}))
        finally:
            reset_hermes_home_override(token)
        assert res["media"] == str(home / "cache" / "generated" / "audio")
        assert res["home"] == str(home)
        assert not (other / "cache").exists()
        assert handle_function_call("state_probe", {"op": "del", "key": "k"}) == "ok"
        assert json.loads(handle_function_call("state_probe", {"op": "get", "key": "k"}))["val"] == "missing"
    finally:
        manager.unload()
        if mode == "host":
            manager._plugin_host().shutdown()
