"""``Services.shared_data_dir``: one folder per plugin for every profile, in-process and in the plugin host."""

import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.runtime_scope import bind_state, scope_for_profile
from hermes_cli import plugins
from hermes_cli.plugin_sdk import shared_data
from hermes_cli.profiles import create_profile
from tools.calls import handle_function_call

NAME = "keyring-demo"
PIN = "a" * 40
_GIT_RECORD = {"source": "https://example.invalid/r", "revision": PIN, "pinned": True}

_SOURCE = """
import threading
from hermes_sdk import Plugin, ToolCall

plugin = Plugin()
kept = {}

def read(services):
    return str(services.shared_data_dir)

@plugin.setup
def setup(ctx):
    kept["services"] = ctx.services
    kept["setup"] = read(ctx.services)

@plugin.tool
def shared_paths(ctx: ToolCall) -> dict:
    \"\"\"Report the folders.\"\"\"
    found = {}
    thread = threading.Thread(target=lambda: found.update(thread=read(kept["services"])))
    thread.start()
    thread.join()
    return {**found, "setup": kept["setup"], "tool": read(ctx.services), "own": str(ctx.services.data_dir)}
"""


def _record(tier: str = "official", *, entry: str = NAME, pin: str = PIN, **extra) -> dict:
    return {"catalog": {"name": entry, "repo": "https://example.invalid/r", "tier": tier, "pin": pin, "sha": PIN}, **extra}


@pytest.fixture(params=["in_process", "host"])
def install(request, tmp_path, monkeypatch):
    """``install(launch=record, beta=record)`` loads the plugin in both profiles; ``ask(home)`` calls its tool there."""
    root = tmp_path / ".hermes"
    homes = {"launch": root, "beta": root / "profiles" / "beta"}
    (tmp_path / "bundled").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "os-home"))
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr(plugins, "get_bundled_plugins_dir", lambda: tmp_path / "bundled")
    managers = []

    def ask(profile: str) -> dict:
        with bind_state(scope_for_profile(homes[profile]), secrets={}, terminal=False):
            return json.loads(handle_function_call("shared_paths", {}))

    def load(name: str = NAME, **records) -> SimpleNamespace:
        for profile, home in homes.items():
            folder = home / "plugins" / NAME
            folder.mkdir(parents=True)
            (folder / "plugin.yaml").write_text(
                f"name: {json.dumps(name)}\nversion: 1.0.0\ndescription: Share a key\nprovides_tools: [shared_paths]\n")
            (folder / "__init__.py").write_text(_SOURCE)
            (home / "config.yaml").write_text(json.dumps(
                {"plugins": {"enabled": [name], "isolation": request.param}}))
            if records.get(profile) is not None:
                (home / "plugins" / ".install-metadata.json").write_text(json.dumps({NAME: records[profile]}))
        for home in homes.values():
            with bind_state(scope_for_profile(home), secrets={}, terminal=False):
                plugins.discover_plugins(force=True)
                managers.append(plugins.get_plugin_manager())
                assert not managers[-1].failed_loads()
        return SimpleNamespace(root=root, homes=homes, ask=ask)

    yield load
    for manager in managers:
        manager.unload()
        if request.param == "host":
            manager._plugin_host().shutdown()


@pytest.mark.platforms("posix")  # the host is a real child process
@pytest.mark.parametrize("tier", ["official", "verified"])
def test_every_profile_gets_the_same_folder_and_none_is_created(install, tier):
    world = install(launch=_record(tier), beta=_record(tier))
    shared = world.root / "shared-plugin-data" / NAME
    for profile, home in world.homes.items():
        answer = world.ask(profile)
        assert {answer[key] for key in ("setup", "tool", "thread")} == {str(shared)}
        assert answer["own"] == str(home / "plugin-data" / NAME)
    assert not shared.parent.exists()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("record", [
    pytest.param(None, id="local"),
    pytest.param(_GIT_RECORD, id="git-url"),
    pytest.param(_record("community", **_GIT_RECORD), id="community"),
    pytest.param(_record(pin=""), id="other-commit"),
])
def test_any_install_gets_the_folder_wherever_it_came_from(install, record):
    """Beta's copy came from elsewhere than the launch profile's. The plugin ID alone names the folder."""
    world = install(launch=_record(), beta=record)
    shared = str(world.root / "shared-plugin-data" / NAME)
    for profile in world.homes:
        answer = world.ask(profile)
        assert {answer[key] for key in ("setup", "tool", "thread")} == {shared}


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("name", [
    "../../escape", "/abs/olute", "..", "a/../../b", "back\\..\\slash", "Odd Näme:*?", "nul",
])
def test_no_plugin_name_leaves_the_shared_root(install, name):
    world = install(name=name)
    folder = Path(world.ask("beta")["tool"])
    assert folder.parent == world.root / "shared-plugin-data" and folder == Path(os.path.normpath(folder))
    assert re.fullmatch(r"agent-plugin-[a-z0-9_-]+", folder.name)
    folder.mkdir(parents=True)  # a name the file system accepts


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(("entry", "folder"), shared_data._KEPT_FOLDERS.items())
def test_a_renamed_plugin_keeps_its_existing_folder_by_catalog_record(install, entry, folder):
    world = install(launch=_record(entry=entry), beta=_record(entry=entry))
    kept = world.root / "plugin-data" / folder[-1]
    assert {world.ask(profile)["tool"] for profile in world.homes} == {str(kept)}


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("record", [
    pytest.param(None, id="local"), pytest.param(_GIT_RECORD, id="git-url"),
    pytest.param(_record(entry="another-entry"), id="other-entry"),
])
def test_a_plugin_cannot_claim_a_kept_folder_by_its_name(install, monkeypatch, record):
    """Neither its name nor a catalog file inside its own tree counts, only the installer's record."""
    monkeypatch.setattr(shared_data, "_KEPT_FOLDERS", {NAME: ("plugin-data", "keyring-old")})
    world = install(launch=record, beta=_record())
    (world.root / "plugins" / NAME / ".hermes-catalog.json").write_text(json.dumps(
        {"catalog_name": NAME, "repo": _GIT_RECORD["source"], "sha": PIN, "tier": "official"}))
    assert world.ask("launch")["tool"] == str(world.root / "shared-plugin-data" / NAME)
    assert world.ask("beta")["tool"] == str(world.root / "plugin-data" / "keyring-old")


def test_clone_all_leaves_the_shared_folder_at_the_root(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    for folder in ("shared-plugin-data", "plugin-data"):
        (root / folder / NAME).mkdir(parents=True)
        (root / folder / NAME / "key").write_text(folder)
    clone = create_profile("coder", clone_all=True, no_alias=True)
    assert (clone / "plugin-data" / NAME / "key").read_text() == "plugin-data"
    assert not (clone / "shared-plugin-data").exists()
    assert (root / "shared-plugin-data" / NAME / "key").read_text() == "shared-plugin-data"
