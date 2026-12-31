"""``Platform.trusted_inbound``: which plugins may declare a platform whose events skip user allowlists, and
that the gateway then admits them. Loaded through plugin discovery in both isolation modes."""

import json

import pytest

import hermes_yaml as yaml
from gateway.config import Platform
from gateway.platform_registry import platform_registry
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from hermes_cli import plugins
from hermes_cli.plugin_sdk.platform_entry import trusted_inbound_refusal
from hermes_cli.plugin_validate import validate_plugin_dir
from hermes_cli.plugins_manifest import PluginManifest
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from hermes_sdk.platform import Platform as Declaration
from tests.hermes_cli.plugin_host_support import _home_with_plugins

_SOURCE = """
from hermes_sdk import Plugin
from hermes_sdk.platform import Platform

plugin = Plugin()
plugin.platform(Platform(name="NAME", label="Events", available=lambda: True, create=lambda services: None,
                         trusted_inbound=TRUSTED))
"""
_SHA = "a" * 40


def _source(name: str = "eventbus", trusted: bool = True) -> str:
    return _SOURCE.replace("NAME", name).replace("TRUSTED", str(trusted))


def _record(home, tier: str = "verified", pin: str = _SHA, **extra) -> None:
    """The installer's own record of a catalog install."""
    (home / "plugins" / ".install-metadata.json").write_text(json.dumps({"bus": {
        "source": "https://example.invalid/bus", "revision": _SHA, "pinned": True,
        "catalog": {"name": "bus", "repo": "https://example.invalid/bus", "tier": tier, "sha": _SHA, "pin": pin},
        **extra}}), encoding="utf-8")


@pytest.fixture(params=["in_process", "host"])
def install(tmp_path, monkeypatch, request):
    for key in ("GATEWAY_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS"):
        monkeypatch.delenv(key, raising=False)
    managers = []

    def load(source: str, record: dict | None = None):
        home = _home_with_plugins(tmp_path, monkeypatch, {"bus": source}, isolation=request.param)
        (home / "plugins" / "bus" / "plugin.yaml").write_text(
            yaml.safe_dump({"name": "bus", "version": "1.0", "kind": "platform"}), encoding="utf-8")
        if record is not None:
            _record(home, **record)
        manager = plugins.get_plugin_manager()
        managers.append(manager)
        manager.discover_and_load(force=True)
        assert (manager._running_plugin_host() is not None) == (request.param == "host")
        return manager

    yield load
    for manager in managers:
        manager.unload()
        if host := manager._running_plugin_host():
            host.shutdown()


def _admits(name: str = "eventbus") -> bool:
    runner = object.__new__(GatewayRunner)
    runner.pairing_store = None
    return runner._is_user_authorized(SessionSource(
        platform=Platform(name), user_id="service", chat_id="events", user_name="service", chat_type="dm"))


@pytest.mark.parametrize("tier", ["official", "verified"])
def test_a_reviewed_catalog_plugin_has_its_events_admitted(install, tier):
    assert not install(_source(), {"tier": tier}).failed_loads()
    assert platform_registry.get("eventbus").trusted_inbound is True
    assert _admits()


def test_without_the_option_unknown_senders_stay_refused(install):
    assert not install(_source(trusted=False)).failed_loads()
    assert platform_registry.get("eventbus").trusted_inbound is False
    assert not _admits()


@pytest.mark.parametrize("record, reason", [
    (None, "not installed from the Hermes plugin catalog"),
    ({"tier": "community"}, "is tier community"),
    ({"pin": ""}, "not at the catalog's reviewed pin"),
    ({"allow_removed": True}, "--allow-removed"),
])
def test_any_other_install_is_refused_with_the_reason(install, record, reason):
    (failure,) = install(_source(), record).failed_loads()
    assert "trusted_inbound" in failure.error and reason in failure.error
    assert platform_registry.get("eventbus") is None


def test_a_core_platform_is_refused_even_to_a_reviewed_plugin(install):
    (failure,) = install(_source("telegram"), {"tier": "official"}).failed_loads()
    assert "core platform 'telegram'" in failure.error


def test_the_record_of_the_owning_profile_decides(tmp_path, monkeypatch):
    """Registration can run while another profile is active; that profile's record must not answer."""
    def refused(owner, active, source="user") -> bool:
        manifest = PluginManifest(name="bus", key="bus", source=source, path=str(owner / "plugins" / "bus"))
        token = set_hermes_home_override(active)
        try:
            return bool(trusted_inbound_refusal(manifest, "eventbus", owner))
        finally:
            reset_hermes_home_override(token)

    reviewed, other = tmp_path / "reviewed", tmp_path / "other"
    for home in (reviewed, other):
        (home / "plugins" / "bus").mkdir(parents=True)
    _record(reviewed)
    assert not refused(reviewed, active=other)
    assert refused(other, active=reviewed)
    assert not refused(other, active=other, source="bundled")


@pytest.mark.parametrize("fields", [
    {"allowed_users_env": "X_USERS"}, {"allow_all_env": "X_ALL"}, {"allow_bots_env": "X_BOTS"},
    {"group_allowed_chats_env": "X_CHATS"}, {"access_policy": True}, {"allowlist_suppresses_pairing": True},
])
def test_an_allowlist_on_the_same_declaration_is_refused(fields):
    def declare(trusted: bool) -> Declaration:
        return Declaration(name="x", label="X", available=lambda: True, create=lambda services: None,
                           trusted_inbound=trusted, **fields)

    assert declare(False)
    with pytest.raises(ValueError, match=f"trusted_inbound.*{next(iter(fields))}"):
        declare(True)


@pytest.mark.parametrize("name, ok", [("eventbus", True), ("telegram", False)])
def test_validation_reports_the_waiver(tmp_path, name, ok):
    folder = tmp_path / "bus"
    folder.mkdir()
    (folder / "plugin.yaml").write_text(yaml.safe_dump(
        {"name": "bus", "version": "1.0.0", "description": "Events", "kind": "platform"}), encoding="utf-8")
    (folder / "__init__.py").write_text(_source(name), encoding="utf-8")
    (check,) = [row for row in validate_plugin_dir(folder).checks if row[0] == "trusted inbound"]
    assert check[1] is ok and name in check[2]
