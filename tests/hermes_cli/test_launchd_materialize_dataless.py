"""``MaterializeDatalessFiles`` must be *emitted* by the generator, never hand-added to the plist.

``launchd.plist(5)`` documents the key as the job's dataless file materialization policy — the
service-definition form of ``setiopolicy_np(3)``. Without it a gateway job inherits the system
policy, so reading an online-only file on a FileProvider-backed folder (iCloud Drive, Synology or
Dropbox sync) fails instantly with ``EDEADLK`` ("Resource deadlock avoided") instead of fetching it.

The generator rewrites the installed plist on every gateway start/restart, so an operator's manual
edit lasts exactly one spawn. These tests pin the precedence (config → installed → omit) and the
survivability of a value an operator set once.
"""

from __future__ import annotations

import plistlib

from hermes_cli import gateway as gateway_cli


def _stub_config(monkeypatch, config) -> None:
    """Stub the profile-aware loader: these tests must never read the machine's real config.

    Without this, a machine whose own config sets ``materialize_dataless_files`` would change what
    the "nothing configures it" cases assert — the test would pass or fail on ambient state.
    """
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly",
        lambda *args, **kwargs: {} if config is None else config,
    )


def _generate(monkeypatch, tmp_path, *, config=None, installed=None) -> dict:
    """Generate the plist against an isolated plist path and a stubbed config."""
    plist_path = tmp_path / "ai.hermes.gateway.plist"
    monkeypatch.setattr(gateway_cli, "get_launchd_plist_path", lambda: plist_path)
    _stub_config(monkeypatch, config)
    if installed is not None:
        plist_path.write_text(installed, encoding="utf-8")
    return plistlib.loads(gateway_cli.generate_launchd_plist().encode("utf-8"))


def _installed_with_key(value: bool) -> str:
    """An installed plist as a hand edit would leave it — deliberately not built by the generator."""
    literal = "true" if value else "false"
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<plist version="1.0">\n<dict>\n'
        "    <key>Label</key>\n    <string>ai.hermes.gateway</string>\n"
        "    <key>MaterializeDatalessFiles</key>\n"
        f"    <{literal}/>\n"
        "</dict>\n</plist>\n"
    )


def test_the_key_is_omitted_when_nothing_configures_it(monkeypatch, tmp_path) -> None:
    """Unset everywhere → the platform policy stays in charge; we never assert a policy for the user."""
    assert "MaterializeDatalessFiles" not in _generate(monkeypatch, tmp_path)


def test_config_true_emits_true(monkeypatch, tmp_path) -> None:
    plist = _generate(monkeypatch, tmp_path, config={"runtime": {"materialize_dataless_files": True}})
    assert plist["MaterializeDatalessFiles"] is True


def test_config_false_emits_false(monkeypatch, tmp_path) -> None:
    """An explicit opt-out is a real setting, not a reason to omit the key."""
    plist = _generate(monkeypatch, tmp_path, config={"runtime": {"materialize_dataless_files": False}})
    assert plist["MaterializeDatalessFiles"] is False


def test_an_operator_set_value_survives_the_next_generation(monkeypatch, tmp_path) -> None:
    """The regression this exists for: a hand-added key used to be dropped by the next rewrite."""
    plist = _generate(monkeypatch, tmp_path, installed=_installed_with_key(True))
    assert plist["MaterializeDatalessFiles"] is True


def test_config_overrides_the_installed_value(monkeypatch, tmp_path) -> None:
    """Precedence: an explicit config setting wins over whatever is installed."""
    plist = _generate(
        monkeypatch,
        tmp_path,
        config={"runtime": {"materialize_dataless_files": False}},
        installed=_installed_with_key(True),
    )
    assert plist["MaterializeDatalessFiles"] is False


def test_the_preserved_value_leaves_the_installed_plist_current(monkeypatch, tmp_path) -> None:
    """Preservation must not leave the plist permanently stale (that would rewrite + reload forever)."""
    plist_path = tmp_path / "ai.hermes.gateway.plist"
    monkeypatch.setattr(gateway_cli, "get_launchd_plist_path", lambda: plist_path)
    _stub_config(monkeypatch, None)
    plist_path.write_text(_installed_with_key(True), encoding="utf-8")

    plist_path.write_text(gateway_cli.generate_launchd_plist(), encoding="utf-8")

    assert plistlib.loads(plist_path.read_bytes())["MaterializeDatalessFiles"] is True
    assert gateway_cli.launchd_plist_is_current() is True


def test_a_malformed_installed_plist_does_not_block_regeneration(monkeypatch, tmp_path) -> None:
    """Reading the key is best-effort; a corrupt on-disk plist must not break plist generation."""
    plist = _generate(monkeypatch, tmp_path, installed="<plist><not-well-formed")
    assert "Label" in plist
    assert "MaterializeDatalessFiles" not in plist


def _generate_text(monkeypatch, tmp_path, *, config=None, installed=None) -> str:
    """The generated plist as text — the marker lives in the XML, so the parsed dict cannot show it."""
    plist_path = tmp_path / "ai.hermes.gateway.plist"
    monkeypatch.setattr(gateway_cli, "get_launchd_plist_path", lambda: plist_path)
    _stub_config(monkeypatch, config)
    if installed is not None:
        plist_path.write_text(installed, encoding="utf-8")
    return gateway_cli.generate_launchd_plist()


def test_a_config_emitted_key_is_marked_in_the_plist(monkeypatch, tmp_path) -> None:
    """Provenance is recorded in the artifact itself, so a later generation can tell config from hand edit."""
    text = _generate_text(monkeypatch, tmp_path, config={"runtime": {"materialize_dataless_files": True}})
    assert "hermes:config-emitted MaterializeDatalessFiles" in text
    assert plistlib.loads(text.encode("utf-8"))["MaterializeDatalessFiles"] is True


def test_deleting_the_config_setting_drops_the_key_it_emitted(monkeypatch, tmp_path) -> None:
    """The behaviour the reviewer asked for: a config-emitted key must not survive as an operator edit."""
    plist_path = tmp_path / "ai.hermes.gateway.plist"
    monkeypatch.setattr(gateway_cli, "get_launchd_plist_path", lambda: plist_path)
    _stub_config(monkeypatch, {"runtime": {"materialize_dataless_files": True}})
    plist_path.write_text(gateway_cli.generate_launchd_plist(), encoding="utf-8")

    _stub_config(monkeypatch, None)  # the setting is deleted from config.yaml
    regenerated = plistlib.loads(gateway_cli.generate_launchd_plist().encode("utf-8"))

    assert "MaterializeDatalessFiles" not in regenerated


def test_deleting_a_false_setting_drops_the_key_too(monkeypatch, tmp_path) -> None:
    """``false`` is a real setting, not an operator key: deleting it returns the key to "omitted"."""
    plist_path = tmp_path / "ai.hermes.gateway.plist"
    monkeypatch.setattr(gateway_cli, "get_launchd_plist_path", lambda: plist_path)
    _stub_config(monkeypatch, {"runtime": {"materialize_dataless_files": False}})
    plist_path.write_text(gateway_cli.generate_launchd_plist(), encoding="utf-8")

    _stub_config(monkeypatch, None)
    regenerated = plistlib.loads(gateway_cli.generate_launchd_plist().encode("utf-8"))

    assert "MaterializeDatalessFiles" not in regenerated


def test_a_preserved_operator_value_is_left_unmarked(monkeypatch, tmp_path) -> None:
    """Preservation must not launder an operator's hand-added key into a config-owned one."""
    text = _generate_text(monkeypatch, tmp_path, installed=_installed_with_key(True))
    assert plistlib.loads(text.encode("utf-8"))["MaterializeDatalessFiles"] is True
    assert "hermes:config-emitted" not in text
