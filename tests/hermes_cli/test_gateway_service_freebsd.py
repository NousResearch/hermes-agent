"""Tests for the FreeBSD rc.d dispatch of gateway service helpers.

Mirrors the systemd/launchd/Windows coverage: each freebsd_rc_* helper shells out to
service(8) / sysrc(8) with the right arguments, the probes report "installed" only for the
HERMES_HOME the rcvars name, failures propagate as CalledProcessError, and the install
refuses an identity the rc.d script cannot run. The host OS is never faked (tests/AGENTS.md):
detection runs on a FreeBSD host only; the rest takes sysrc(8)/service(8) results as data.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

# The rc.d helpers live in the extracted backend module; ``hermes_cli.gateway`` only
# re-exports them, and a facade re-export binds the function object, not the module
# globals -- so monkeypatching must target the backend to intercept shutil/subprocess
# and the _freebsd_* helpers the bodies actually read.
import hermes_cli.gateway_freebsd as rc
import hermes_cli.gateway as gw


# ---------------------------------------------------------------------------
# supports_freebsd_rc() detector
# ---------------------------------------------------------------------------


@pytest.mark.platforms("freebsd")
class TestSupportsFreebsdRc:
    def _stubs(self, monkeypatch, tmp_path, *, has_service=True, has_script=True,
               is_root=False, escalators=()):

        def fake_which(name):
            if name == "service":
                return "/usr/sbin/service" if has_service else None
            return f"/usr/local/bin/{name}" if name in escalators else None

        monkeypatch.setattr(rc.shutil, "which", fake_which)
        monkeypatch.setattr(rc, "_freebsd_is_root", lambda: is_root)
        script = tmp_path / "hermes_gateway"
        if has_script:
            script.write_text("#!/bin/sh\n")
        monkeypatch.setattr(rc, "FREEBSD_RC_SCRIPT_PATH", script)

    def test_true_with_script_and_sudo(self, monkeypatch, tmp_path):
        self._stubs(monkeypatch, tmp_path, escalators=("sudo",))
        assert rc.supports_freebsd_rc() is True

    def test_true_as_root_without_escalator(self, monkeypatch, tmp_path):
        self._stubs(monkeypatch, tmp_path, is_root=True)
        assert rc.supports_freebsd_rc() is True

    def test_true_with_doas_only(self, monkeypatch, tmp_path):
        self._stubs(monkeypatch, tmp_path, escalators=("doas",))
        assert rc.supports_freebsd_rc() is True

    def test_false_when_non_root_without_escalator(self, monkeypatch, tmp_path):
        self._stubs(monkeypatch, tmp_path)
        assert rc.supports_freebsd_rc() is False

    def test_false_when_script_missing(self, monkeypatch, tmp_path):
        self._stubs(monkeypatch, tmp_path, has_script=False, is_root=True)
        assert rc.supports_freebsd_rc() is False

    def test_false_when_service_missing(self, monkeypatch, tmp_path):
        self._stubs(monkeypatch, tmp_path, has_service=False, is_root=True)
        assert rc.supports_freebsd_rc() is False


@pytest.mark.platforms("not freebsd")
def test_no_rc_backend_off_freebsd(monkeypatch, tmp_path):
    script = tmp_path / "hermes_gateway"
    script.write_text("#!/bin/sh\n")
    monkeypatch.setattr(rc, "FREEBSD_RC_SCRIPT_PATH", script)
    assert rc.freebsd_rc_present() is False
    assert rc.supports_freebsd_rc() is False
    assert rc.freebsd_rc_installed() is False


class TestPrivilegeEscalator:
    def test_prefers_sudo_over_doas(self, monkeypatch):
        monkeypatch.setattr(rc.shutil, "which",
                            lambda name: f"/usr/local/bin/{name}" if name in {"sudo", "doas"} else None)
        assert rc._freebsd_privilege_escalator() == "sudo"

    def test_falls_back_to_doas(self, monkeypatch):
        monkeypatch.setattr(rc.shutil, "which",
                            lambda name: "/usr/local/bin/doas" if name == "doas" else None)
        assert rc._freebsd_privilege_escalator() == "doas"

    def test_returns_none_when_neither(self, monkeypatch):
        monkeypatch.setattr(rc.shutil, "which", lambda name: None)
        assert rc._freebsd_privilege_escalator() is None


# ---------------------------------------------------------------------------
# Scaffolding: a fake rc.conf, account table, and privileged command log
# ---------------------------------------------------------------------------


class FakeHost:
    """rc.conf values, ``service`` probe results and the privileged commands run."""

    def __init__(self, monkeypatch, tmp_path, *, root=True, escalator="sudo", fail=None):
        self.rc_conf: dict[str, str] = {}
        self.enabled = False
        self.running = False
        self.calls: list[list[str]] = []
        self.fail = fail or set()
        self.homes = {"hermes": str(tmp_path / "home" / "hermes"),
                      "alice": str(tmp_path / "home" / "alice")}
        script = tmp_path / "hermes_gateway"
        script.write_text("#!/bin/sh\n")
        monkeypatch.setattr(rc, "FREEBSD_RC_SCRIPT_PATH", script)
        monkeypatch.setattr(rc, "_freebsd_is_root", lambda: root)
        monkeypatch.setattr(rc, "_freebsd_privilege_escalator", lambda: escalator)
        monkeypatch.setattr(rc, "_account_home_dir", lambda user: self.homes.get(user))
        monkeypatch.setattr(rc, "_freebsd_probe", self.probe)
        monkeypatch.setattr(rc.subprocess, "run", self.run)
        monkeypatch.setattr(gw, "_system_service_identity", self.identity)

    def identity(self, run_as_user=None):
        if run_as_user is None:
            raise ValueError("Refusing to install the gateway system service as root; "
                             "pass --run-as-user root to override")
        return run_as_user, "wheel", self.homes[run_as_user], 1001

    def probe(self, cmd):
        if cmd[:3] == ["sysrc", "-n", "-i"]:
            value = self.rc_conf.get(cmd[3])
            return SimpleNamespace(returncode=0 if value is not None else 1, stdout=f"{value or ''}\n")
        if cmd[-1] == "enabled":
            return SimpleNamespace(returncode=0 if self.enabled else 1, stdout="")
        if cmd[-1] == "status":
            return SimpleNamespace(returncode=0 if self.running else 1, stdout="")
        raise AssertionError(f"unexpected probe {cmd}")

    def run(self, cmd, check=False, **kwargs):
        self.calls.append(list(cmd))
        verb = next((c for c in cmd if c in {"start", "stop", "restart", "status"} or c == "sysrc"), None)
        if verb in self.fail:
            raise subprocess.CalledProcessError(1, cmd)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def configure(self, user, profile=""):
        self.enabled = True
        self.rc_conf.update({rc.FREEBSD_RC_VAR: "YES", rc.FREEBSD_RC_USER_VAR: user,
                             rc.FREEBSD_RC_PROFILE_VAR: profile})


def _hermes_home(monkeypatch, path):
    monkeypatch.setenv("HERMES_HOME", str(path))
    return path


# ---------------------------------------------------------------------------
# Probes: installed / running / enabled serve THIS home only (review point 1)
# ---------------------------------------------------------------------------


@pytest.mark.platforms("freebsd")
class TestInstalledProbe:
    def test_installed_for_own_home(self, monkeypatch, tmp_path):
        host = FakeHost(monkeypatch, tmp_path, root=False)
        host.configure("hermes")
        _hermes_home(monkeypatch, Path(host.homes["hermes"]) / ".hermes")
        assert rc.freebsd_rc_installed() is True

    def test_installed_for_own_profile(self, monkeypatch, tmp_path):
        host = FakeHost(monkeypatch, tmp_path, root=False)
        host.configure("hermes", "work")
        _hermes_home(monkeypatch, Path(host.homes["hermes"]) / ".hermes" / "profiles" / "work")
        assert rc.freebsd_rc_installed() is True

    def test_installed_without_escalator(self, monkeypatch, tmp_path):
        # The gateway rc.d starts runs with service(8)'s PATH (no sudo/doas); it must still see
        # its own service, or the named-profile guard refuses it as a new standalone gateway.
        host = FakeHost(monkeypatch, tmp_path, root=False, escalator=None)
        host.configure("hermes", "work")
        _hermes_home(monkeypatch, Path(host.homes["hermes"]) / ".hermes" / "profiles" / "work")
        assert rc.freebsd_rc_installed() is True
        monkeypatch.setattr(gw, "_systemd_unit_installed", lambda: False)
        assert gw._installed_service_kind_for(lambda: False) == "freebsd_rc"

    def test_not_installed_when_disabled(self, monkeypatch, tmp_path):
        host = FakeHost(monkeypatch, tmp_path, root=False)
        host.rc_conf[rc.FREEBSD_RC_USER_VAR] = "hermes"
        _hermes_home(monkeypatch, Path(host.homes["hermes"]) / ".hermes")
        assert rc.freebsd_rc_installed() is False

    def test_another_homes_service_is_not_installed(self, monkeypatch, tmp_path):
        host = FakeHost(monkeypatch, tmp_path, root=False)
        host.configure("alice")
        _hermes_home(monkeypatch, Path(host.homes["hermes"]) / ".hermes")
        assert rc.freebsd_rc_installed() is False

    def test_another_accounts_default_home_is_not_installed(self, monkeypatch, tmp_path):
        # Only root's default home stands for the service account; a user's own ~/.hermes never does.
        host = FakeHost(monkeypatch, tmp_path, root=False)
        host.configure("alice")
        monkeypatch.delenv("HERMES_HOME", raising=False)
        monkeypatch.setenv("HOME", host.homes["hermes"])
        assert rc.freebsd_rc_installed() is False

    def test_another_profile_is_not_installed(self, monkeypatch, tmp_path):
        host = FakeHost(monkeypatch, tmp_path, root=False)
        host.configure("hermes", "work")
        _hermes_home(monkeypatch, Path(host.homes["hermes"]) / ".hermes")
        assert rc.freebsd_rc_installed() is False

    def test_installed_kind_skips_foreign_service(self, monkeypatch, tmp_path):
        host = FakeHost(monkeypatch, tmp_path, root=False)
        host.configure("alice")
        _hermes_home(monkeypatch, Path(host.homes["hermes"]) / ".hermes")
        monkeypatch.setattr(gw, "_systemd_unit_installed", lambda: False)
        assert gw._installed_service_kind_for(lambda: False) is None
        host.configure("hermes")
        assert gw._installed_service_kind_for(lambda: False) == "freebsd_rc"


@pytest.mark.platforms("not windows")
class TestProbes:
    def test_running_reads_service_status(self, monkeypatch, tmp_path):
        host = FakeHost(monkeypatch, tmp_path)
        assert rc.freebsd_rc_running() is False
        host.running = True
        assert rc.freebsd_rc_running() is True

    def test_service_enabled_reports_rc_conf(self, monkeypatch, tmp_path):
        from hermes_cli.gateway_setup_service import service_enabled
        host = FakeHost(monkeypatch, tmp_path)
        assert service_enabled("freebsd_rc") is False
        host.enabled = True
        assert service_enabled("freebsd_rc") is True


# ---------------------------------------------------------------------------
# Install: service identity and ownership (review point 3)
# ---------------------------------------------------------------------------


@pytest.mark.platforms("not windows")
class TestFreebsdRcInstall:
    def test_records_user_and_default_home(self, monkeypatch, tmp_path):
        host = FakeHost(monkeypatch, tmp_path)
        _hermes_home(monkeypatch, Path(host.homes["hermes"]) / ".hermes")
        assert rc.freebsd_rc_install(run_as_user="hermes") is True
        assert host.calls == [["sysrc", "hermes_gateway_enable=YES", "hermes_gateway_user=hermes",
                               "hermes_gateway_profile="]]

    def test_records_profile(self, monkeypatch, tmp_path):
        host = FakeHost(monkeypatch, tmp_path)
        _hermes_home(monkeypatch, Path(host.homes["hermes"]) / ".hermes" / "profiles" / "work")
        assert rc.freebsd_rc_install(run_as_user="hermes") is True
        assert "hermes_gateway_profile=work" in host.calls[0]

    def test_refuses_root_without_explicit_account(self, monkeypatch, tmp_path, capsys):
        host = FakeHost(monkeypatch, tmp_path)
        assert rc.freebsd_rc_install(run_as_user=None) is False
        assert host.calls == []
        assert "--run-as-user" in capsys.readouterr().out

    def test_refuses_home_the_script_cannot_run(self, monkeypatch, tmp_path, capsys):
        host = FakeHost(monkeypatch, tmp_path)
        _hermes_home(monkeypatch, tmp_path / "custom-home")
        assert rc.freebsd_rc_install(run_as_user="hermes") is False
        assert host.calls == []
        assert "gateway run" in capsys.readouterr().out

    def test_refuses_to_repoint_another_homes_service(self, monkeypatch, tmp_path, capsys):
        host = FakeHost(monkeypatch, tmp_path)
        host.configure("alice")
        _hermes_home(monkeypatch, Path(host.homes["hermes"]) / ".hermes")
        assert rc.freebsd_rc_install(run_as_user="hermes") is False
        assert host.calls == []
        assert "--force-unit-path" in capsys.readouterr().out

    def test_force_repoints_another_homes_service(self, monkeypatch, tmp_path):
        host = FakeHost(monkeypatch, tmp_path)
        host.configure("alice")
        _hermes_home(monkeypatch, Path(host.homes["hermes"]) / ".hermes")
        assert rc.freebsd_rc_install(force=True, run_as_user="hermes") is True
        assert "hermes_gateway_user=hermes" in host.calls[0]

    def test_reinstall_for_same_home_needs_no_force(self, monkeypatch, tmp_path):
        host = FakeHost(monkeypatch, tmp_path)
        host.configure("hermes")
        _hermes_home(monkeypatch, Path(host.homes["hermes"]) / ".hermes")
        assert rc.freebsd_rc_install(run_as_user="hermes") is True

    def test_does_not_start_the_service(self, monkeypatch, tmp_path):
        host = FakeHost(monkeypatch, tmp_path)
        _hermes_home(monkeypatch, Path(host.homes["hermes"]) / ".hermes")
        rc.freebsd_rc_install(run_as_user="hermes")
        assert not any("start" in c for c in host.calls)

    def test_prepends_escalator_when_not_root(self, monkeypatch, tmp_path):
        host = FakeHost(monkeypatch, tmp_path, root=False, escalator="doas")
        _hermes_home(monkeypatch, Path(host.homes["hermes"]) / ".hermes")
        rc.freebsd_rc_install(run_as_user="hermes")
        assert host.calls[0][:2] == ["doas", "sysrc"]

    def test_sysrc_failure_raises(self, monkeypatch, tmp_path):
        host = FakeHost(monkeypatch, tmp_path, fail={"sysrc"})
        _hermes_home(monkeypatch, Path(host.homes["hermes"]) / ".hermes")
        with pytest.raises(subprocess.CalledProcessError):
            rc.freebsd_rc_install(run_as_user="hermes")


# ---------------------------------------------------------------------------
# Lifecycle: failures propagate, foreign services are refused (review points 2, 3)
# ---------------------------------------------------------------------------


@pytest.mark.platforms("not windows")
class TestFreebsdRcLifecycle:
    @pytest.fixture
    def own_service(self, monkeypatch, tmp_path):
        host = FakeHost(monkeypatch, tmp_path)
        host.configure("hermes")
        host.running = True
        _hermes_home(monkeypatch, Path(host.homes["hermes"]) / ".hermes")
        return host

    @pytest.mark.parametrize("verb", ["start", "stop", "restart"])
    def test_runs_service_verb(self, own_service, verb):
        getattr(rc, f"freebsd_rc_{verb}")()
        assert own_service.calls == [["service", "hermes_gateway", verb]]

    def test_stop_when_already_stopped_succeeds_without_commands(self, own_service):
        own_service.running = False
        rc.freebsd_rc_stop()
        assert own_service.calls == []

    def test_start_via_sudo(self, monkeypatch, tmp_path):
        host = FakeHost(monkeypatch, tmp_path, root=False, escalator="sudo")
        host.configure("hermes")
        _hermes_home(monkeypatch, Path(host.homes["hermes"]) / ".hermes")
        rc.freebsd_rc_start()
        assert host.calls == [["sudo", "service", "hermes_gateway", "start"]]

    @pytest.mark.parametrize("verb", ["start", "stop", "restart"])
    def test_failure_raises(self, monkeypatch, tmp_path, verb):
        host = FakeHost(monkeypatch, tmp_path, fail={verb})
        host.configure("hermes")
        host.running = True
        _hermes_home(monkeypatch, Path(host.homes["hermes"]) / ".hermes")
        with pytest.raises(subprocess.CalledProcessError):
            getattr(rc, f"freebsd_rc_{verb}")()

    def test_no_escalator_prints_command_and_raises(self, monkeypatch, tmp_path, capsys):
        host = FakeHost(monkeypatch, tmp_path, root=False, escalator=None)
        host.configure("hermes")
        _hermes_home(monkeypatch, Path(host.homes["hermes"]) / ".hermes")
        with pytest.raises(subprocess.CalledProcessError):
            rc.freebsd_rc_restart()
        assert "Run as root: service hermes_gateway restart" in capsys.readouterr().out
        assert host.calls == []

    def test_service_call_propagates_restart_failure(self, monkeypatch, tmp_path):
        host = FakeHost(monkeypatch, tmp_path, fail={"restart"})
        host.configure("hermes")
        _hermes_home(monkeypatch, Path(host.homes["hermes"]) / ".hermes")
        with pytest.raises(subprocess.CalledProcessError):
            gw._service_call("freebsd_rc", "restart")

    @pytest.mark.parametrize("verb", ["start", "stop", "restart", "uninstall"])
    def test_refuses_another_homes_service(self, monkeypatch, tmp_path, verb):
        host = FakeHost(monkeypatch, tmp_path, root=False)
        host.configure("alice")
        _hermes_home(monkeypatch, Path(host.homes["hermes"]) / ".hermes")
        with pytest.raises(SystemExit) as exc:
            getattr(rc, f"freebsd_rc_{verb}")()
        assert exc.value.code == 1
        assert host.calls == []


@pytest.mark.platforms("not windows")
class TestFreebsdRcUninstall:
    def test_stops_then_removes_present_rcvars(self, monkeypatch, tmp_path):
        host = FakeHost(monkeypatch, tmp_path)
        host.configure("hermes")
        host.running = True
        del host.rc_conf[rc.FREEBSD_RC_PROFILE_VAR]
        _hermes_home(monkeypatch, Path(host.homes["hermes"]) / ".hermes")
        assert rc.freebsd_rc_uninstall() is True
        assert host.calls == [["service", "hermes_gateway", "stop"],
                              ["sysrc", "-x", "hermes_gateway_enable", "hermes_gateway_user"]]

    def test_stopped_service_still_loses_its_rcvars(self, monkeypatch, tmp_path):
        host = FakeHost(monkeypatch, tmp_path)
        host.configure("hermes", "work")
        _hermes_home(monkeypatch, Path(host.homes["hermes"]) / ".hermes" / "profiles" / "work")
        assert rc.freebsd_rc_uninstall() is True
        assert host.calls == [["sysrc", "-x", "hermes_gateway_enable", "hermes_gateway_user",
                               "hermes_gateway_profile"]]

    def test_not_enabled_is_a_failure_without_commands(self, monkeypatch, tmp_path):
        host = FakeHost(monkeypatch, tmp_path)
        assert rc.freebsd_rc_uninstall() is False
        assert host.calls == []

    def test_points_at_pkg_for_the_script(self, monkeypatch, tmp_path, capsys):
        host = FakeHost(monkeypatch, tmp_path)
        host.configure("hermes")
        _hermes_home(monkeypatch, Path(host.homes["hermes"]) / ".hermes")
        rc.freebsd_rc_uninstall()
        assert "pkg delete" in capsys.readouterr().out


@pytest.mark.platforms("not windows")
class TestFreebsdRcStatus:
    def test_prints_remediation_using_available_escalator(self, monkeypatch, tmp_path, capsys):
        FakeHost(monkeypatch, tmp_path, root=False, escalator="doas")
        monkeypatch.setattr(rc.subprocess, "run", lambda cmd, check=False, **kw: SimpleNamespace(returncode=1))
        rc.freebsd_rc_status()
        out = capsys.readouterr().out
        assert "doas service hermes_gateway start" in out
        assert "doas sysrc hermes_gateway_enable=YES" in out

    def test_shows_service_home_and_omits_remediation_when_running(self, monkeypatch, tmp_path, capsys):
        host = FakeHost(monkeypatch, tmp_path)
        host.configure("hermes", "work")
        monkeypatch.setattr(rc.subprocess, "run", lambda cmd, check=False, **kw: SimpleNamespace(returncode=0))
        rc.freebsd_rc_status()
        out = capsys.readouterr().out
        assert f"HERMES_HOME: {host.homes['hermes']}/.hermes/profiles/work" in out
        assert "To start the gateway" not in out
