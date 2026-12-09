"""Generated service behavior for the opt-in systemd watchdog."""

from __future__ import annotations

import json
import os

import pytest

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






def test_system_unit_reads_watchdog_from_target_home(tmp_path, monkeypatch):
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
        lambda _user: ("service", "service", str(tmp_path / "account"), 1001),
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
    ],
    ids=["malformed-platform-block", "non-mapping-gateway-json", "malformed-left-core-shorthand"],
)
def test_unit_watchdog_matches_the_gateway_loader_fallback(tmp_path, monkeypatch, legacy, yaml_text, expected):
    (tmp_path / "gateway.json").write_text(json.dumps(legacy), encoding="utf-8")
    (tmp_path / "config.yaml").write_text(yaml_text, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    unit = gateway_cli.generate_systemd_unit(system=False)

    assert load_gateway_config().systemd_watchdog_seconds == expected
    if expected:
        assert f"WatchdogSec={expected}s" in unit
    else:
        assert "WatchdogSec" not in unit and "Type=notify" not in unit


def test_unit_watchdog_keeps_config_yaml_where_only_the_loaders_env_bridge_fails(tmp_path, monkeypatch):
    """Documented divergence: a non-mapping top-level ``telegram:`` next to a top-level
    ``require_mention`` fails only the loader's core env bridge, which this reader never runs (it
    writes no env), so the unit keeps config.yaml's value while the gateway falls back to gateway.json."""
    (tmp_path / "gateway.json").write_text(json.dumps({"systemd_watchdog_seconds": 41}), encoding="utf-8")
    (tmp_path / "config.yaml").write_text(
        "gateway: {systemd_watchdog_seconds: 52}\nrequire_mention: true\ntelegram: 1\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    unit = gateway_cli.generate_systemd_unit(system=False)

    assert "WatchdogSec=52s" in unit
    assert load_gateway_config().systemd_watchdog_seconds == 41
