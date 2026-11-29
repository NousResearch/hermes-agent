"""#151375: hermes update must not restart a stale system-scope unit and report success."""
from types import SimpleNamespace

from hermes_cli import gateway as gateway_mod
from hermes_cli import update_cmd_fleet as fleet


def test_stale_system_unit_refuses_restart_when_non_root(tmp_path, monkeypatch, capsys):
    unit_file = tmp_path / "hermes-gateway.service"
    unit_file.write_text("[Service]\nExecStart=/old/venv/bin/python -m hermes_cli.main gateway run\n", encoding="utf-8")

    monkeypatch.setattr(fleet.sys, "platform", "linux")
    monkeypatch.setattr(gateway_mod, "get_service_name", lambda: "hermes-gateway")
    monkeypatch.setattr(gateway_mod, "get_systemd_unit_path", lambda system=False: unit_file)
    monkeypatch.setattr(gateway_mod, "systemd_unit_is_current", lambda system=False: False)
    monkeypatch.setattr(fleet, "_needs_sudo", lambda _scope: True)
    monkeypatch.setattr(fleet, "_systemd_unit_owned_by_update", lambda *_a, **_kw: True)
    monkeypatch.setattr(fleet, "_repair_unit_without_fatal_exit_park", lambda *_a, **_kw: None)

    systemctl_calls = []

    def fake_systemctl(argv, **_kwargs):
        systemctl_calls.append(argv)
        if argv[:2] == ["systemctl", "is-active"]:
            return SimpleNamespace(returncode=0, stdout="active\n", stderr="")
        raise AssertionError(f"Unexpected systemctl call on stale unit: {argv}")

    monkeypatch.setattr(fleet, "_systemctl", fake_systemctl)

    restarted, failed = [], []
    fleet._restart_one_systemd_gateway_unit(
        "hermes-gateway",
        scope="system",
        scope_cmd=["systemctl"],
        drain_budget=5.0,
        _manage_cmd_cache={},
        restarted_services=restarted,
        failed_or_stale_units=failed,
    )

    assert restarted == []
    assert failed == ["hermes-gateway"]
    assert systemctl_calls == [["systemctl", "is-active", "hermes-gateway"]]
    out = capsys.readouterr().out
    assert "outdated" in out
    assert "sudo hermes gateway restart --system" in out
