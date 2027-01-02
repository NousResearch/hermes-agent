import subprocess

import pytest

from hermes_cli.main_platform_setup import _whatsapp_install_bridge
from hermes_cli.web_routers.messaging import _ensure_whatsapp_bridge_dependencies


def test_explicit_maintenance_paths_refresh_and_stamp_whatsapp_dependencies(
    tmp_path, monkeypatch
):
    import hermes_cli.main as hm
    import pm

    checkout = tmp_path / "checkout"
    bridge_dir = checkout / "scripts" / "whatsapp-bridge"
    checkout.mkdir()
    (checkout / "package.json").write_text("{}", encoding="utf-8")
    (bridge_dir / "node_modules").mkdir(parents=True)
    (bridge_dir / "package.json").write_text(
        '{"dependencies": {}}', encoding="utf-8"
    )
    (bridge_dir / "package-lock.json").write_text(
        '{"lockfileVersion": 3}', encoding="utf-8"
    )

    monkeypatch.setattr(hm, "PROJECT_ROOT", checkout)
    npm_modes = []

    def npm_command(*, explicit=False):
        npm_modes.append(explicit)
        return str(tmp_path / "npm"), {}

    monkeypatch.setattr(pm, "npm_command", npm_command)

    installs = []
    phase = ["cli"]

    def fake_run(*_args, **_kwargs):
        installs.append(phase[0])
        return subprocess.CompletedProcess([], 0, stdout="", stderr="")

    monkeypatch.setattr("subprocess.run", fake_run)

    assert _whatsapp_install_bridge(bridge_dir) is True
    stamp = bridge_dir / "node_modules" / ".hermes-pkg-hash"
    cli_stamp = stamp.read_text(encoding="utf-8-sig").strip()
    assert cli_stamp

    phase[0] = "dashboard"
    (bridge_dir / "package.json").write_text(
        '{"dependencies": {"a": "1"}}', encoding="utf-8"
    )
    _ensure_whatsapp_bridge_dependencies(bridge_dir)
    dashboard_stamp = stamp.read_text(encoding="utf-8-sig").strip()
    assert dashboard_stamp and dashboard_stamp != cli_stamp

    phase[0] = "update"
    (bridge_dir / "package-lock.json").write_text(
        '{"lockfileVersion": 3, "packages": {"a": {}}}', encoding="utf-8"
    )
    monkeypatch.setattr(
        "hermes_cli.main_install_repair._install_configured_features_missing_deps",
        lambda _project_root: None,
    )
    from hermes_cli.source_build import build_update_products

    build_update_products(checkout, desktop=False)
    update_stamp = stamp.read_text(encoding="utf-8-sig").strip()
    assert update_stamp and update_stamp != dashboard_stamp
    assert installs == ["cli", "dashboard", "update"]
    assert npm_modes == [True, True, True]


def test_ctrl_c_during_update_bridge_refresh_stops_the_update(tmp_path, monkeypatch):
    import pm
    from hermes_cli.source_build import build_update_products

    (tmp_path / "scripts" / "whatsapp-bridge" / "node_modules").mkdir(parents=True)
    monkeypatch.setattr(pm, "npm_command", lambda **_kwargs: ("npm", {}))
    monkeypatch.setattr(
        "hermes_cli.main_install_repair._install_configured_features_missing_deps", lambda _root: None
    )

    def continued(*_args, **_kwargs):
        pytest.fail("the updater continued after Ctrl+C")

    monkeypatch.setattr("hermes_cli.source_build.source_frontends", continued)

    def interrupted(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("subprocess.run", interrupted)

    with pytest.raises(KeyboardInterrupt):
        build_update_products(tmp_path, desktop=False)


def test_update_refreshes_the_installed_mirror(tmp_path, monkeypatch):
    import pm
    from gateway.platforms.whatsapp_common import whatsapp_bridge_dependencies_fresh
    from hermes_cli.source_build import refresh_installed_whatsapp_bridge

    checkout = tmp_path / "checkout"
    shipped = checkout / "scripts" / "whatsapp-bridge"
    shipped.mkdir(parents=True)
    (shipped / "package.json").write_text("{}", encoding="utf-8")
    (shipped / "package-lock.json").write_text('{"lockfileVersion": 3}', encoding="utf-8")
    home = tmp_path / "profile"
    mirror = home / "scripts" / "whatsapp-bridge"
    (mirror / "node_modules").mkdir(parents=True)
    (mirror / "node_modules" / ".hermes-pkg-hash").write_text("old", encoding="utf-8")
    (mirror / "package-lock.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("hermes_cli.steward.is_bundled_payload", lambda root: root == checkout)
    monkeypatch.setattr(pm, "npm_command", lambda **_kwargs: ("npm", {}))

    def install(_args, **kwargs):
        assert kwargs["cwd"] == str(mirror)
        assert (mirror / "package-lock.json").read_bytes() == (shipped / "package-lock.json").read_bytes()
        return subprocess.CompletedProcess([], 0, stdout="", stderr="")

    monkeypatch.setattr("subprocess.run", install)
    refresh_installed_whatsapp_bridge(checkout)
    assert whatsapp_bridge_dependencies_fresh(mirror)
    assert not (shipped / "node_modules").exists()
