"""``plugins.isolation`` resolution: a value Hermes does not recognise never imports plugins in-process."""

import importlib
import logging
import sys

import pytest

from hermes_cli import config_value_checks, plugin_isolation
from hermes_cli.config import validate_config_structure
from hermes_cli.config_layers import read_yaml_layers
from hermes_cli.plugin_isolation import (
    HOST_PROCESS_ENV,
    ISOLATION_HOST,
    ISOLATION_IN_PROCESS,
    host_launcher,
    in_process_import_refusal,
    isolation_mode,
)


def _config(value):
    return {"plugins": {"isolation": value}}


@pytest.fixture(autouse=True)
def _outside_the_plugin_host(monkeypatch):
    monkeypatch.delenv(HOST_PROCESS_ENV, raising=False)


@pytest.mark.parametrize("value", ["hos", "hots", "hosted", "sandbox", "subprocess", "out_of_process",
                                   "in_proces", "true", True, 1])
def test_an_unknown_value_runs_plugins_in_the_host(value, caplog):
    """A typo or a spelling from a newer Hermes must not quietly import every user plugin into a process
    that the operator meant to keep free of plugin code; the error names the value and the valid ones."""
    with caplog.at_level(logging.ERROR, logger="hermes_cli.plugins"):
        assert isolation_mode(_config(value)) == ISOLATION_HOST
    [record] = [r for r in caplog.records if r.levelno == logging.ERROR]
    message = record.getMessage()
    assert repr(value) in message and "host, in_process" in message


def test_an_unknown_value_refuses_in_process_imports_of_user_code():
    """The loaders that would import a user module into Hermes ask this first: a typo must refuse them."""
    assert in_process_import_refusal("a plugin", config=_config("hos")) is not None
    assert in_process_import_refusal("a plugin", source="bundled", config=_config("hos")) is None


@pytest.mark.parametrize("value, mode", [
    (None, ISOLATION_IN_PROCESS), ("", ISOLATION_IN_PROCESS), ("in_process", ISOLATION_IN_PROCESS),
    ("in-process", ISOLATION_IN_PROCESS), (" IN_PROCESS ", ISOLATION_IN_PROCESS),
    ("host", ISOLATION_HOST), (" Host ", ISOLATION_HOST),
])
def test_a_valid_or_unset_value_keeps_its_meaning(value, mode, caplog):
    with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
        assert isolation_mode(_config(value)) == mode
    assert not caplog.records


def test_a_config_without_the_key_stays_in_process():
    assert isolation_mode({}) == ISOLATION_IN_PROCESS
    assert isolation_mode({"plugins": {}}) == ISOLATION_IN_PROCESS


def test_the_plugin_host_itself_imports_directly_whatever_the_value(monkeypatch):
    """Inside the host, plugin code is already out of Hermes; a host never starts a host of its own."""
    monkeypatch.setenv(HOST_PROCESS_ENV, "1")
    assert isolation_mode(_config("hos")) == ISOLATION_IN_PROCESS


@pytest.mark.parametrize("layer", ["user", "managed"])
@pytest.mark.parametrize("section", ["host", "[host]", "false"])
def test_malformed_plugins_section_uses_the_host_and_reports_the_shape(section, layer, tmp_path, monkeypatch, caplog):
    for name, env in (("user", "HERMES_HOME"), ("managed", "HERMES_MANAGED_DIR")):
        (tmp_path / name).mkdir()
        monkeypatch.setenv(env, str(tmp_path / name))
    (tmp_path / layer / "config.yaml").write_text(f"plugins: {section}\n", encoding="utf-8")

    with caplog.at_level(logging.ERROR, logger="hermes_cli.plugins"):
        assert isolation_mode() == ISOLATION_HOST
    assert "plugins must be a mapping" in caplog.text
    assert host_launcher() == host_launcher({"plugins": section}) == []
    assert any(issue.severity == "error" and "plugins must be a mapping" in issue.message
               for issue in validate_config_structure())


def test_an_empty_plugins_section_is_unset_not_malformed(tmp_path, monkeypatch, caplog):
    """``plugins:`` with nothing under it. ``load_config`` drops the null; a reader of the raw layers sees it."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("plugins:\n", encoding="utf-8")
    layers = read_yaml_layers(tmp_path)
    assert layers["plugins"] is None

    with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
        assert isolation_mode() == isolation_mode(layers) == ISOLATION_IN_PROCESS
    assert not caplog.records
    assert not any("plugins" in issue.message for issue in validate_config_structure(layers))


def test_config_checks_import_beside_a_plugin_isolation_from_before_an_update(monkeypatch):
    """A server started before an update keeps the old ``plugin_isolation`` and imports the new checks late."""
    monkeypatch.delattr(plugin_isolation, "parse_isolation")
    monkeypatch.setattr("hermes_cli.config_value_checks", config_value_checks)  # put back after the re-import
    monkeypatch.delitem(sys.modules, "hermes_cli.config_value_checks")
    checks = importlib.import_module("hermes_cli.config_value_checks")
    issues = []
    checks._validate_timezone({"timezone": "Not/AZone"}, issues)
    assert [issue.severity for issue in issues] == ["error"]
