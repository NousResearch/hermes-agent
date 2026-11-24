"""GUI session vars (DISPLAY/WAYLAND_DISPLAY/XAUTHORITY) survive into generated systemd units."""

import pytest

pytest.importorskip("pwd")

import hermes_cli.gateway as gateway_cli

GUI_VARS = ("DISPLAY", "WAYLAND_DISPLAY", "XAUTHORITY")


class TestGuiSessionEnvPropagation:
    """The systemd user manager starts without DISPLAY/WAYLAND_DISPLAY/XAUTHORITY (desktop session
    values reach shells via profile scripts, never the manager env), so anything the supervised
    gateway spawns -- e.g. a headful browser from the agent's terminal tool -- inherits no display
    and dies at X/Wayland init. The generating shell's session values must be baked into the unit,
    and regeneration from a headless context (the update's systemd restart, the restart watcher's
    respawn, an ssh shell) must carry the on-disk values forward instead of stripping them --
    mirrors the HERMES_BUNDLED_* pattern (#85357)."""

    def _clear_gui_env(self, monkeypatch):
        for name in GUI_VARS:
            monkeypatch.delenv(name, raising=False)

    def test_systemd_unit_bakes_gui_session_vars(self, monkeypatch, tmp_path):
        self._clear_gui_env(monkeypatch)
        monkeypatch.setattr(gateway_cli, "get_systemd_unit_path", lambda system=False: tmp_path / "hermes-gateway.service")
        monkeypatch.setenv("DISPLAY", ":0")
        monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
        monkeypatch.setenv("XAUTHORITY", "/run/user/1000/gdm/Xauthority")
        unit = gateway_cli.generate_systemd_unit(system=False)
        assert 'Environment="DISPLAY=:0"' in unit
        assert 'Environment="WAYLAND_DISPLAY=wayland-0"' in unit
        assert 'Environment="XAUTHORITY=/run/user/1000/gdm/Xauthority"' in unit
        # Injected between HERMES_SUPERVISED_CHILD and Restart=always, not elsewhere.
        body = unit.split('Environment="HERMES_SUPERVISED_CHILD=1"', 1)[1]
        assert body.index("DISPLAY") < body.index("Restart=always")

    def test_systemd_unit_omits_gui_session_vars_when_absent(self, monkeypatch, tmp_path):
        self._clear_gui_env(monkeypatch)
        monkeypatch.setattr(gateway_cli, "get_systemd_unit_path", lambda system=False: tmp_path / "hermes-gateway.service")
        unit = gateway_cli.generate_systemd_unit(system=False)
        for name in GUI_VARS:
            assert f'Environment="{name}=' not in unit

    def test_systemd_unit_carries_session_vars_forward(self, monkeypatch, tmp_path):
        """The update-restart regression: regeneration from a headless context must not strip the
        display pointers the interactive install baked in."""
        self._clear_gui_env(monkeypatch)
        unit_path = tmp_path / "hermes-gateway.service"
        monkeypatch.setattr(gateway_cli, "get_systemd_unit_path", lambda system=False: unit_path)
        monkeypatch.setenv("DISPLAY", ":0")
        monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
        unit_path.write_text(gateway_cli.generate_systemd_unit(system=False), encoding="utf-8")
        # Session env gone (systemd started the regeneration): the on-disk values must survive.
        self._clear_gui_env(monkeypatch)
        regenerated = gateway_cli.generate_systemd_unit(system=False)
        assert 'Environment="DISPLAY=:0"' in regenerated
        assert 'Environment="WAYLAND_DISPLAY=wayland-0"' in regenerated

    def test_live_session_env_overrides_on_disk_value(self, monkeypatch, tmp_path):
        self._clear_gui_env(monkeypatch)
        unit_path = tmp_path / "hermes-gateway.service"
        monkeypatch.setattr(gateway_cli, "get_systemd_unit_path", lambda system=False: unit_path)
        monkeypatch.setenv("DISPLAY", ":0")
        unit_path.write_text(gateway_cli.generate_systemd_unit(system=False), encoding="utf-8")
        monkeypatch.setenv("DISPLAY", ":1")
        regenerated = gateway_cli.generate_systemd_unit(system=False)
        assert 'Environment="DISPLAY=:1"' in regenerated
        assert 'Environment="DISPLAY=:0"' not in regenerated

    def test_systemd_unit_carries_hostile_chars_forward_round_trip(self, monkeypatch, tmp_path):
        """A carried-forward value holding systemd's quoting metacharacters (``%``/``"``/``\\``) must
        survive the write-read-back-rewrite round trip byte-for-byte, and ``_unit_environment_value``
        must recover the exact original."""
        self._clear_gui_env(monkeypatch)
        unit_path = tmp_path / "hermes-gateway.service"
        monkeypatch.setattr(gateway_cli, "get_systemd_unit_path", lambda system=False: unit_path)
        hostile = '/run/user/1000/x"m%\\auth'
        monkeypatch.setenv("XAUTHORITY", hostile)
        first = gateway_cli.generate_systemd_unit(system=False)
        expected_line = 'Environment="XAUTHORITY=/run/user/1000/x\\"m%%\\\\auth"'
        assert expected_line in first
        unit_path.write_text(first, encoding="utf-8")
        self._clear_gui_env(monkeypatch)
        regenerated = gateway_cli.generate_systemd_unit(system=False)
        assert expected_line in regenerated
        unit_path.write_text(regenerated, encoding="utf-8")
        assert gateway_cli._unit_environment_value(unit_path, "XAUTHORITY") == hostile
