"""Shared setup for the plugin-kind conformance suites (platform, memory, context engine).

Each kind has its own frozen fixture under ``fixtures/`` and its own discovery path; this module only
installs a fixture into a temp ``HERMES_HOME`` the way ``hermes plugins install`` leaves it, writes
that home's ``config.yaml``, reads the JSON-lines event log every fixture writes, and stops any plugin
host a test started.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import hermes_yaml as yaml

FIXTURES = Path(__file__).parent / "fixtures"


def make_home(tmp_path: Path, monkeypatch, fixture: str, installed_as: str, config: dict) -> Path:
    """A temp home holding only *fixture* (installed as ``plugins/<installed_as>``) and *config*, with
    no bundled plugins; the process plugin managers start fresh."""
    from hermes_cli import plugins

    home = tmp_path / "hermes-home"
    home.mkdir()
    shutil.copytree(FIXTURES / fixture, home / "plugins" / installed_as,
                    ignore=shutil.ignore_patterns("__pycache__"))
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    bundled = tmp_path / "no-bundled-plugins"
    bundled.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "os-home"))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(bundled))
    plugins._reset_plugin_managers_for_tests()
    return home


def stop_hosts_and_reset() -> None:
    """Stop every plugin host a process manager started, then drop the managers."""
    from hermes_cli import plugins

    try:
        for manager in plugins._known_plugin_managers():
            host = getattr(manager, "_plugin_host_instance", None)
            if host is not None:
                host.shutdown()
    finally:
        plugins._reset_plugin_managers_for_tests()


def events(home: Path, event: str) -> list[dict]:
    path = home / "conformance-events.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]
    return [row for row in rows if row["event"] == event]


def plugin_row(manager, name: str) -> dict:
    [row] = [p for p in manager.list_plugins() if p["name"] == name]
    return row
