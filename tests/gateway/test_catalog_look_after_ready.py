"""A gateway start downloads the published plugin catalog at most once for all its homes: before a home's
plugins load when that home has a plugin a recall could name, else after READY."""
import asyncio
import json
import os
import threading
import time
from types import SimpleNamespace

import pytest

import hermes_cli.plugin_catalog as pc
from hermes_cli import catalog_platforms


def _document(*, sha="f", recalled=()):
    """A published catalog: one default platform plugin, and the recall list."""
    entry = {"name": "chatlate", "repo": "https://github.com/example/chatlate", "sha": sha * 40, "tier": "official",
             "default": True, "category": "platform", "capabilities": {"requires_env": ["CHATLATE_TOKEN"]}}
    return {"entries": [entry], "removed": [{"name": name, "reason": "recall"} for name in recalled]}


def _copy(home):
    return home / "cache" / "plugin-catalog.json"


def _write_copy(home, document, *, hours_old):
    _copy(home).parent.mkdir(exist_ok=True)
    _copy(home).write_text(json.dumps(document), encoding="utf-8")
    written = time.time() - hours_old * 3600
    os.utime(_copy(home), (written, written))


def _install(home, name):
    """An installed, enabled plugin that is not bundled; returns the file its load leaves behind."""
    plugin = home / "plugins" / name
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text(f"name: {name}\nversion: 1.0.0\n", encoding="utf-8")
    (plugin / "__init__.py").write_text("from pathlib import Path\n\n\ndef register(ctx):\n"
                                        "    Path(__file__).with_name('loaded').touch()\n", encoding="utf-8")
    (home / "config.yaml").write_text(f"_config_version: 1\nplugins:\n  enabled: [{name}]\n", encoding="utf-8")
    return plugin / "loaded"


@pytest.fixture
def fleet(tmp_path, monkeypatch):
    """A root home and two profiles, no cached catalog, a counted download and a counted installer."""
    root = tmp_path / ".hermes"
    homes = [root, root / "profiles" / "one", root / "profiles" / "two"]
    for home in homes:
        home.mkdir(parents=True)
        (home / "config.yaml").write_text("_config_version: 1\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)
    monkeypatch.setattr("hermes_constants._default_hermes_root_memo", None)
    monkeypatch.setattr(catalog_platforms, "_attempted", {})
    monkeypatch.setattr(pc, "_live_fetch_failed_until", 0.0)
    monkeypatch.setattr("hermes_cli.left_core_migration.recover_at_startup", lambda **_: [])
    shipped = tmp_path / "shipped"
    shipped.mkdir()
    monkeypatch.setattr(pc, "get_catalog_dir", lambda: shipped)
    catalog_platforms._shipped_platforms.cache_clear()
    state = SimpleNamespace(homes=homes, shipped=shipped, published=_document(), downloads=[], installs=[])

    def download(_httpx):
        state.downloads.append(1)
        return json.dumps(state.published).encode()

    def install_defaults(home, *, say, entries):
        state.installs.append((home, [entry.name for entry in entries]))
        return {"installed": [entry.name for entry in entries]}
    monkeypatch.setattr(pc, "_download_live_catalog", download)
    monkeypatch.setattr("hermes_cli.default_plugins.install_defaults", install_defaults)
    monkeypatch.setattr("gateway.run_catalog_recovery._LOOK_DELAY_SECS", 0)
    monkeypatch.setattr("gateway.run_catalog_recovery._start", None, raising=False)
    yield state
    catalog_platforms._shipped_platforms.cache_clear()


async def _boot(fleet):
    """What a start does that can load a home's plugins: the launch home's recovery, then for every secondary
    the MCP discovery that runs beside the start (first here: nothing orders the two) and its config load."""
    from gateway.run_adapters import GatewayAdapterLifecycleMixin
    from gateway.run_mcp_startup import _discover
    from gateway.run_platform_reconcile import recover_plugins_for_start
    await recover_plugins_for_start()
    runner = SimpleNamespace(_running=False, _profile_configs={}, _note_profile_installs=lambda *_: None,
                             _subscribe_plugin_rewire=lambda *_: None, _register_config_hooks=lambda *_, **__: None,
                             _snapshot_profile_busy_modes=lambda *_: None)
    for home in fleet.homes[1:]:
        await asyncio.to_thread(_discover, home.name, home)
        await GatewayAdapterLifecycleMixin._load_secondary_profile_config(runner, home.name, home)


async def _ready():
    """READY, then the look it owes, to its end."""
    from gateway.run_catalog_recovery import start_owed_catalog_look
    runner = SimpleNamespace(_running=True, _served_profile_homes={}, _gateway_catalog_look=None,
                             _schedule_platform_reconcile=lambda *_: None)
    start_owed_catalog_look(runner)
    if runner._gateway_catalog_look is not None:
        await runner._gateway_catalog_look
    for thread in threading.enumerate():
        if thread.name == "gateway-catalog-look":
            await asyncio.to_thread(thread.join, 30)


def test_no_download_before_ready_and_one_for_every_home_after_it(fleet):
    (fleet.homes[2] / ".env").write_text("CHATLATE_TOKEN=t\n", encoding="utf-8")
    asyncio.run(_boot(fleet))
    assert fleet.downloads == [] and fleet.installs == []
    asyncio.run(_ready())
    assert fleet.downloads == [1] and fleet.installs == [(fleet.homes[2], ["chatlate"])]  # it has the credentials
    assert len({_copy(home).stat().st_mtime for home in fleet.homes}) == 1  # they expire together, with the download


@pytest.mark.parametrize("hours_old", [None, 7], ids=["no copy", "a copy due for refresh"])
def test_a_recalled_plugin_never_loads_and_the_start_downloads_once(fleet, hours_old):
    fleet.published = _document(recalled=["recalled"])
    loads = [_install(home, "recalled") for home in fleet.homes[1:]]
    if hours_old is not None:
        for home in fleet.homes[1:]:
            _write_copy(home, _document(sha="a"), hours_old=hours_old)
    asyncio.run(_boot(fleet))
    assert [load.exists() for load in loads] == [False, False]
    asyncio.run(_ready())
    assert fleet.downloads == [1]


@pytest.mark.parametrize("layout", ["beside a disabled one", "linked", "same name as a disabled one"])
def test_a_home_waits_for_the_recall_list_however_its_plugin_is_laid_out(fleet, layout):
    home = fleet.homes[1]
    providers, disabled = home / "plugins" / "model-providers", "good"
    providers.mkdir(parents=True)
    if layout == "linked":
        (home / "elsewhere").mkdir()
        (home / "elsewhere" / "__init__.py").write_text("", encoding="utf-8")
        (providers / "recalled").symlink_to(home / "elsewhere", target_is_directory=True)
    elif layout == "beside a disabled one":
        (providers / "recalled").mkdir()
        (providers / "recalled" / "__init__.py").write_text("", encoding="utf-8")
        (providers / "good").mkdir()
        (providers / "good" / "plugin.yaml").write_text("name: good\nkind: model-provider\n", encoding="utf-8")
    else:
        disabled = "foo"
        for at in ("foo", "team/foo"):
            (home / "plugins" / at).mkdir(parents=True)
            (home / "plugins" / at / "plugin.yaml").write_text("name: foo\nversion: 1.0.0\n", encoding="utf-8")
            (home / "plugins" / at / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")
    (home / "config.yaml").write_text(
        f"_config_version: 1\nplugins:\n  enabled: [team/foo]\n  disabled: [{disabled}]\n", encoding="utf-8")
    asyncio.run(_boot(fleet))
    assert fleet.downloads == [1] and _copy(home).exists()


def test_a_profile_waits_when_only_the_root_has_a_plugin_its_dashboard_would_show(fleet):
    _install(fleet.homes[0], "recalled")
    _write_copy(fleet.homes[0], _document(), hours_old=1)
    asyncio.run(_boot(fleet))
    assert fleet.downloads == [1] and all(_copy(home).exists() for home in fleet.homes[1:])


def test_a_home_without_a_copy_gets_the_published_catalog_not_another_homes_older_one(fleet):
    old, fleet.published = _document(sha="a"), _document(recalled=["recalled"])
    _write_copy(fleet.homes[0], old, hours_old=1)
    asyncio.run(_boot(fleet))
    asyncio.run(_ready())
    assert [json.loads(_copy(home).read_text(encoding="utf-8")) for home in fleet.homes] == [
        old, fleet.published, fleet.published]
    assert fleet.downloads == [1]


def test_an_install_due_by_the_catalog_on_disk_still_happens_before_ready(fleet):
    (fleet.shipped / "chatlate.yaml").write_text(
        "name: chatlate\nrepo: https://github.com/example/chatlate\nsha: " + "a" * 40 + "\ntier: official\n"
        "default: true\ncategory: platform\ncapabilities:\n  requires_env: [CHATLATE_TOKEN]\n", encoding="utf-8")
    (fleet.homes[1] / ".env").write_text("CHATLATE_TOKEN=t\n", encoding="utf-8")
    asyncio.run(_boot(fleet))
    assert fleet.installs == [(fleet.homes[1], ["chatlate"])]


def test_the_platform_shortcut_finds_what_the_full_shipped_catalog_lists():
    catalog_platforms._shipped_platforms.cache_clear()
    full = {entry.name for entry in pc.load_catalog() if entry.category == "platform"}
    assert full and {entry.name for entry in catalog_platforms._shipped_platforms()} == full
