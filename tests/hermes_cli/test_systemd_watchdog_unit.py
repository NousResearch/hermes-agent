"""Generated service behavior for the opt-in systemd watchdog."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from gateway import config_loader
from gateway.config import load_gateway_config
from hermes_cli import gateway as gateway_cli




def test_positive_watchdog_config_generates_notify_unit(tmp_path, monkeypatch):
    (tmp_path / "config.yaml").write_text("gateway:\n  systemd_watchdog_seconds: 120\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    unit = gateway_cli.generate_systemd_unit(system=False)

    assert "Type=notify" in unit
    assert "NotifyAccess=main" in unit
    assert "WatchdogSec=120s" in unit


def test_watchdog_falls_back_to_legacy_gateway_json(tmp_path, monkeypatch):
    (tmp_path / "config.yaml").write_text("model: {default: x}\n", encoding="utf-8")
    (tmp_path / "gateway.json").write_text(json.dumps({"systemd_watchdog_seconds": 90}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    assert "WatchdogSec=90s" in gateway_cli.generate_systemd_unit(system=False)






@pytest.mark.parametrize("uid_offset", [0, 1], ids=["same-account", "another-account"])
@pytest.mark.platforms("linux")
def test_system_unit_reads_watchdog_from_target_home(tmp_path, monkeypatch, uid_offset):
    caller_home = tmp_path / "caller"
    target_home = tmp_path / "target"
    caller_home.mkdir()
    target_home.mkdir()
    (caller_home / "config.yaml").write_text(
        "gateway:\n  systemd_watchdog_seconds: 0\n",
        encoding="utf-8",
    )
    (target_home / "config.yaml").write_text(
        "gateway:\n  systemd_watchdog_seconds: 75\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(caller_home))
    monkeypatch.setattr(
        gateway_cli,
        "_system_service_identity",
        lambda _user: ("service", "service", str(tmp_path / "account"), os.geteuid() + uid_offset),
    )
    monkeypatch.setattr(
        gateway_cli,
        "_hermes_home_for_target_user",
        lambda _home: str(target_home),
    )

    unit = gateway_cli.generate_systemd_unit(system=True, run_as_user="service")

    assert "Type=notify" in unit
    assert "WatchdogSec=75s" in unit


def test_system_unit_writes_nothing_into_the_service_users_home(tmp_path, monkeypatch):
    """A system unit reads the service user's config without backing it up through their
    ``backups/config`` (here a symlink to another directory) or creating their home skeleton."""
    caller_home = tmp_path / "root" / ".hermes"
    account = tmp_path / "account"
    target_home = account / ".hermes"
    elsewhere = tmp_path / "elsewhere"
    caller_home.mkdir(parents=True)
    (target_home / "backups").mkdir(parents=True)
    elsewhere.mkdir()
    (target_home / "config.yaml").write_text(
        "gateway:\n  systemd_watchdog_seconds: 60\nmarker: benign\n", encoding="utf-8")
    os.symlink(elsewhere, target_home / "backups" / "config")
    before = sorted(p.relative_to(account) for p in account.rglob("*"))
    monkeypatch.setenv("HOME", str(caller_home.parent))
    monkeypatch.setenv("HERMES_HOME", str(caller_home))
    monkeypatch.setattr(
        gateway_cli,
        "_system_service_identity",
        lambda _user: ("service", "service", str(account), 1001),
    )

    unit = gateway_cli.generate_systemd_unit(system=True, run_as_user="service")

    assert "WatchdogSec=60s" in unit
    assert list(elsewhere.iterdir()) == []
    assert sorted(p.relative_to(account) for p in account.rglob("*")) == before


@pytest.mark.parametrize(
    ("legacy", "yaml_text", "expected"),
    [
        # config.yaml the loader cannot merge (platform ``extra: null``): gateway.json alone applies.
        ({"systemd_watchdog_seconds": 41},
         "gateway: {systemd_watchdog_seconds: 52}\nplatforms: {discord: {extra: null}}\n", 41),
        # A non-mapping gateway.json under a valid config.yaml: the loader leaves the watchdog off.
        (["abc"], "gateway: {systemd_watchdog_seconds: 52}\n", 0),
        # Shorthand block of a platform that left core with ``extra: null``: gateway.json alone applies.
        ({"systemd_watchdog_seconds": 41}, "gateway: {systemd_watchdog_seconds: 52, weixin: {extra: null}}\n", 41),
        # A non-mapping top-level ``telegram:`` next to ``require_mention`` fails the core env bridge.
        ({"systemd_watchdog_seconds": 41}, "gateway: {systemd_watchdog_seconds: 52}\nrequire_mention: true\ntelegram: 1\n", 41),
        ({}, "gateway: {systemd_watchdog_seconds: 52}\nrequire_mention: true\ntelegram: true\n", 0),
        # A legacy platform slot the core env bridge cannot seed ``require_mention`` into.
        ({"platforms": {"telegram": {"extra": None}}}, "gateway: {systemd_watchdog_seconds: 52}\nrequire_mention: true\n", 0),
        ({"platforms": {"telegram": True}}, "gateway: {systemd_watchdog_seconds: 52}\nrequire_mention: true\n", 0),
        # Control: the loader keeps config.yaml's value here, and so must the unit.
        ({"platforms": {"signal": {"extra": None}}}, "gateway: {systemd_watchdog_seconds: 52}\nsignal: {require_mention: true}\n", 52),
        # A value the bridge's environment write rejects (NUL, lone surrogate, one the marker digest cannot encode).
        ({}, 'gateway: {systemd_watchdog_seconds: 52}\nrequire_mention: "a\\0b"\n', 0),
        ({}, 'gateway: {systemd_watchdog_seconds: 52}\nsignal: {require_mention: "a\\0b"}\n', 0),
        ({}, 'gateway: {systemd_watchdog_seconds: 52}\nrequire_mention: "\\ud800"\n', 0),
        ({}, 'gateway: {systemd_watchdog_seconds: 52}\nrequire_mention: "\\udcff"\n', 0),
        # Only gateway.json's nested ``gateway:`` section sets it: the loader reads it there.
        ({"gateway": {"systemd_watchdog_seconds": 33}}, "model: {default: x}\n", 33),
    ],
    ids=["malformed-platform-block", "non-mapping-gateway-json", "malformed-left-core-shorthand",
         "env-bridge-rejects-telegram", "env-bridge-rejects-telegram-watchdog-off",
         "env-bridge-legacy-telegram-extra-null", "env-bridge-legacy-telegram-not-a-mapping",
         "legacy-signal-extra-null-control", "env-write-rejects-nul", "env-write-rejects-nul-signal",
         "env-write-rejects-lone-surrogate", "env-write-rejects-surrogateescape-byte", "legacy-nested-gateway-section"],
)
@pytest.mark.platforms("linux")
def test_unit_watchdog_matches_the_gateway_loader_fallback(tmp_path, monkeypatch, legacy, yaml_text, expected):
    """Another account's service home goes through the read-only reader; it must fall back as the loader does."""
    home, caller = tmp_path / "service", tmp_path / "caller"
    home.mkdir()
    caller.mkdir()
    (home / "gateway.json").write_text(json.dumps(legacy), encoding="utf-8")
    (home / "config.yaml").write_text(yaml_text, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(caller))
    monkeypatch.setattr(gateway_cli, "_system_service_identity",
                        lambda _user: ("service", "service", str(tmp_path / "account"), os.geteuid() + 1))
    monkeypatch.setattr(gateway_cli, "_hermes_home_for_target_user", lambda _home: str(home))

    unit = gateway_cli.generate_systemd_unit(system=True, run_as_user="service")

    monkeypatch.setenv("HERMES_HOME", str(home))
    assert load_gateway_config().systemd_watchdog_seconds == expected
    if expected:
        assert f"WatchdogSec={expected}s" in unit
    else:
        assert "WatchdogSec" not in unit and "Type=notify" not in unit


@pytest.mark.platforms("linux")
def test_another_accounts_unit_reads_the_bridged_settings_without_exporting_them(tmp_path, monkeypatch):
    """The reader runs the core bridge's seeding for its fallback decision but exports nothing into this process."""
    home, caller = tmp_path / "service", tmp_path / "caller"
    home.mkdir()
    caller.mkdir()
    (home / "config.yaml").write_text(
        "gateway: {systemd_watchdog_seconds: 52}\nrequire_mention: true\nsignal: {require_mention: true}\n", encoding="utf-8")
    for name in ("TELEGRAM_REQUIRE_MENTION", "SIGNAL_REQUIRE_MENTION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_HOME", str(caller))
    monkeypatch.setattr(gateway_cli, "_system_service_identity",
                        lambda _user: ("service", "service", str(tmp_path / "account"), os.geteuid() + 1))
    monkeypatch.setattr(gateway_cli, "_hermes_home_for_target_user", lambda _home: str(home))

    unit = gateway_cli.generate_systemd_unit(system=True, run_as_user="service")

    assert "WatchdogSec=52s" in unit
    assert "TELEGRAM_REQUIRE_MENTION" not in os.environ and "SIGNAL_REQUIRE_MENTION" not in os.environ


_ADOPTED_HOME_WATCHDOG_READ = r'''
import json, os, sys
from pathlib import Path
from hermes_cli import gateway
print(json.dumps(gateway._systemd_watchdog_seconds(Path(sys.argv[1]), os.geteuid() + 1)))
'''


@pytest.mark.platforms("linux")
def test_another_accounts_watchdog_read_writes_nothing_there_in_a_fresh_process(tmp_path):
    """A system verb reads the unit's watchdog after adopting the service account's home (``systemd_unit_is_current``).
    In a fresh CLI process nothing the reader imports may read config there: a cold ``gateway.platforms``
    import runs plugin discovery and ``load_config``, which back config.yaml up through ``backups/config`` and
    build the home skeleton as the invoking account. This test's own process has those modules loaded already."""
    home, elsewhere = tmp_path / "account" / ".hermes", tmp_path / "elsewhere"
    (home / "backups").mkdir(parents=True)
    elsewhere.mkdir()
    (home / "config.yaml").write_text("gateway: {systemd_watchdog_seconds: 52}\nrequire_mention: true\n", encoding="utf-8")
    os.symlink(elsewhere, home / "backups" / "config")
    before = sorted(p.relative_to(home) for p in home.rglob("*"))
    env = {**os.environ, "HOME": str(tmp_path), "HERMES_HOME": str(home), "PYTHONPATH": os.getcwd()}

    done = subprocess.run([sys.executable, "-c", _ADOPTED_HOME_WATCHDOG_READ, str(home)], cwd=os.getcwd(), env=env,
                          text=True, capture_output=True, check=True)

    assert json.loads(done.stdout.strip().splitlines()[-1]) == 52
    assert sorted(p.relative_to(home) for p in home.rglob("*")) == before
    assert list(elsewhere.iterdir()) == []


@pytest.mark.parametrize("legacy", [None, {"systemd_watchdog_seconds": 41}], ids=["no-gateway-json", "gateway-json"])
def test_own_unit_watchdog_follows_the_gateway_where_only_the_loaders_env_bridge_fails(tmp_path, monkeypatch, legacy):
    """A non-mapping top-level ``telegram:`` next to a top-level ``require_mention`` fails only the
    loader's core env bridge, and the gateway falls back to gateway.json. This account's own unit follows
    the gateway: it sends READY=1 only for its own positive value, so a Type=notify unit over a gateway
    resolving 0 would time out on every start."""
    if legacy is not None:
        (tmp_path / "gateway.json").write_text(json.dumps(legacy), encoding="utf-8")
    (tmp_path / "config.yaml").write_text(
        "gateway: {systemd_watchdog_seconds: 52}\nrequire_mention: true\ntelegram: 1\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    unit = gateway_cli.generate_systemd_unit(system=False)

    expected = load_gateway_config().systemd_watchdog_seconds
    assert expected == (legacy or {}).get("systemd_watchdog_seconds", 0)
    if expected:
        assert f"WatchdogSec={expected}s" in unit
    else:
        assert "WatchdogSec" not in unit and "Type=notify" not in unit


def test_own_unit_without_a_watchdog_never_activates_plugins(tmp_path, monkeypatch):
    """A home that sets no watchdog is the common one; rendering its unit must not import every
    enabled plugin (plugin discovery is the slow part of ``gateway start``/``restart``)."""
    from hermes_cli import plugins as plugins_module

    discovered = []
    monkeypatch.setattr(plugins_module, "discover_plugins", lambda *_a, **_k: discovered.append(1))
    (tmp_path / "config.yaml").write_text("model: {default: x}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    unit = gateway_cli.generate_systemd_unit(system=False)

    assert "WatchdogSec" not in unit and "Type=notify" not in unit
    assert discovered == []


def test_own_unit_with_a_watchdog_still_follows_the_gateway_loader(tmp_path, monkeypatch):
    """A positive value keeps the loader's answer: the unit must be Type=notify only for the value
    the runner resolves, plugin-step failures included."""
    from types import SimpleNamespace

    (tmp_path / "config.yaml").write_text("gateway: {systemd_watchdog_seconds: 52}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(gateway_cli, "load_gateway_config",
                        lambda *_a, **_k: SimpleNamespace(systemd_watchdog_seconds=33))

    unit = gateway_cli.generate_systemd_unit(system=False)

    assert "Type=notify" in unit
    assert "WatchdogSec=33s" in unit


def test_own_unit_has_no_watchdog_when_a_plugin_step_makes_the_gateway_fall_back(tmp_path, monkeypatch):
    """A failure only the loader's plugin activation can hit (no read-only reader runs plugins) falls the
    gateway back to gateway.json, here without a watchdog; this account's own unit must not be Type=notify."""
    def plugin_step_fails(*_a, **_k):
        raise RuntimeError("plugin YAML hook result could not be merged")

    (tmp_path / "config.yaml").write_text("gateway: {systemd_watchdog_seconds: 52}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(config_loader, "apply_plugin_yaml_hooks", plugin_step_fails)

    unit = gateway_cli.generate_systemd_unit(system=False)

    assert load_gateway_config().systemd_watchdog_seconds == 0
    assert "WatchdogSec" not in unit and "Type=notify" not in unit
