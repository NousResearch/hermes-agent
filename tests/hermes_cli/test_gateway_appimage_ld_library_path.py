"""Linux AppImage FUSE mount dirs must never be persisted into the gateway systemd unit."""

import pytest

import hermes_cli.gateway as gateway_cli

pytestmark = pytest.mark.platforms("linux")


def test_unit_drops_appimage_mount_ld_library_path_components(monkeypatch, tmp_path):
    """A Linux AppImage exports LD_LIBRARY_PATH into its transient FUSE mount, which vanishes
    when the app quits; baking it into the unit hands the gateway a dead library dir forever.
    Only the mount components go: CUDA, user and relative choices survive in order."""
    unit_path = tmp_path / "hermes-gateway.service"
    monkeypatch.setattr(gateway_cli, "get_systemd_unit_path", lambda system=False: unit_path)
    monkeypatch.setenv("TMPDIR", "/run/user/1000/scratch")
    monkeypatch.setenv(
        "LD_LIBRARY_PATH",
        "/tmp/.mount_HermesjEklcd/usr/lib:/opt/cuda/lib64:/var/tmp/.mount_Hermes0abc12/lib"
        ":/run/user/1000/scratch/.mount_HermesZZ/usr/lib:libs:/home/me/.mount_keep/lib:/tmp/mount_keep/lib",
    )

    unit = gateway_cli.generate_systemd_unit(system=False)

    assert 'Environment="LD_LIBRARY_PATH=/opt/cuda/lib64:libs:/home/me/.mount_keep/lib:/tmp/mount_keep/lib"' in unit
    assert ".mount_Hermes" not in unit

    monkeypatch.setenv("LD_LIBRARY_PATH", "/tmp/.mount_HermesjEklcd/usr/lib")
    assert "LD_LIBRARY_PATH" not in gateway_cli.generate_systemd_unit(system=False)

def test_installed_unit_fallback_drops_stale_appimage_mount_ld_library_path(monkeypatch, tmp_path):
    """A unit already written from an AppImage session must heal on regeneration from a shell
    without the export, while the CUDA component it also carried stays."""
    unit_path = tmp_path / "hermes-gateway.service"
    monkeypatch.setattr(gateway_cli, "get_systemd_unit_path", lambda system=False: unit_path)
    unit_path.write_text(
        '[Service]\nEnvironment="LD_LIBRARY_PATH=/tmp/.mount_HermesjEklcd/usr/lib:/opt/cuda/lib64"\n',
        encoding="utf-8",
    )
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)

    unit = gateway_cli.generate_systemd_unit(system=False)

    assert 'Environment="LD_LIBRARY_PATH=/opt/cuda/lib64"' in unit
    assert ".mount_" not in unit

    # An AppImage-only export is no user choice, so it must not shadow the installed one.
    monkeypatch.setenv("LD_LIBRARY_PATH", "/tmp/.mount_HermesQwErTy/usr/lib")
    assert 'Environment="LD_LIBRARY_PATH=/opt/cuda/lib64"' in gateway_cli.generate_systemd_unit(system=False)
