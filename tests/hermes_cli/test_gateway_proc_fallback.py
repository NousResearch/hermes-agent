"""Tests for /proc-based gateway PID detection in Docker environments.

Verifies that _scan_gateway_pids() uses /proc/*/cmdline when available
(Docker without procps) and falls back to ps only when /proc is absent.

See: NousResearch/hermes-agent#7622
"""

import os
from unittest.mock import MagicMock, patch

import psutil
import pytest

import hermes_cli.gateway as gateway_mod
from hermes_cli.gateway_service_pids import gateway_descendants_of


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_GATEWAY_CMD = "python -m hermes_cli.main gateway run"
_OTHER_CMD = "python -m some_other_thing"


def _fake_proc_dir(entries: dict):
    """Return side_effects that simulate /proc: isdir → True, listdir → pids,
    open(cmdline) → null-delimited command bytes."""
    def _isdir(path):
        return str(path) == "/proc"

    def _listdir(path):
        if str(path) == "/proc":
            return [str(pid) for pid in entries] + ["self", "version"]
        raise FileNotFoundError(path)

    def _open(path, mode="r", **kwargs):
        path_str = str(path)
        if "/cmdline" in path_str:
            pid = int(path_str.split("/proc/")[1].split("/")[0])
            raw = entries.get(pid, "").encode("utf-8").replace(b" ", b"\x00")
            m = MagicMock()
            m.read.return_value = raw
            m.__enter__ = lambda s: s
            m.__exit__ = MagicMock(return_value=False)
            return m
        raise FileNotFoundError(path)

    return _isdir, _listdir, _open


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.platforms("linux")
class TestProcFallback:
    """_scan_gateway_pids reads /proc when available, skips ps.

    Linux-only: ``/proc/<pid>/cmdline`` is the subject. The non-Windows arm of
    ``_scan_gateway_pids`` is selected by the real host here, so the previous
    ``is_windows`` stub is gone — only the /proc filesystem itself is faked so
    the scan sees deterministic PIDs.
    """

    def test_detects_gateway_pid_via_proc(self):
        my_pid = os.getpid()
        entries = {
            my_pid: "python -m hermes_cli.main",   # own process — excluded
            12345: _GATEWAY_CMD,
            99999: _OTHER_CMD,
        }
        _isdir, _listdir, _open = _fake_proc_dir(entries)

        with (
            patch("os.path.isdir", side_effect=_isdir),
            patch("os.listdir", side_effect=_listdir),
            patch("builtins.open", side_effect=_open),
            # The fake /proc entries are ours: the other-users filter stats the REAL /proc/<pid>,
            # so a root-owned runner process that happens to hold PID 12345 dropped the fake gateway.
            patch("hermes_cli.gateway_migrate_guards.pid_is_other_users", return_value=False),
            patch("hermes_cli.gateway._get_ancestor_pids", return_value=set()),
            patch("subprocess.run") as mock_ps,
        ):
            pids = gateway_mod._scan_gateway_pids(set(), all_profiles=True)

        assert 12345 in pids
        assert 99999 not in pids
        mock_ps.assert_not_called()  # ps must NOT be called when /proc worked




    def test_proc_permission_error_skips_pid(self):
        def _isdir(path):
            return str(path) == "/proc"

        def _listdir(path):
            if str(path) == "/proc":
                return ["12345", "self"]
            raise FileNotFoundError

        def _open(path, mode="r", **kwargs):
            raise PermissionError("no access")

        with (
            patch("os.path.isdir", side_effect=_isdir),
            patch("os.listdir", side_effect=_listdir),
            patch("builtins.open", side_effect=_open),
            patch("hermes_cli.gateway._get_ancestor_pids", return_value=set()),
            patch("subprocess.run") as mock_ps,
        ):
            pids = gateway_mod._scan_gateway_pids(set(), all_profiles=True)

        # PermissionError swallowed — empty result, no crash
        assert 12345 not in pids
        mock_ps.assert_not_called()  # /proc dir existed, so ps not called


@pytest.mark.platforms("linux", "macos")
@pytest.mark.parametrize(("euid", "expected"), [(1000, [111]), (0, [111, 222])])
def test_other_users_gateways_are_not_ours_unless_root(euid, expected):
    """A non-root caller never counts (or signals) another uid's gateway; root keeps the host-wide scan."""
    owners = {111: 1000, 222: 2000}
    ps_out = f"111 {_GATEWAY_CMD}\n222 {_GATEWAY_CMD}\n"
    with (
        patch("os.path.isdir", side_effect=lambda p: p != "/proc"),
        patch("os.geteuid", return_value=euid),  # windows-footgun: ok — POSIX-only test (platforms marker)
        patch("hermes_cli.gateway_migrate_guards._pid_uid", side_effect=owners.get),
        patch("hermes_cli.gateway._get_ancestor_pids", return_value=set()),
        patch("subprocess.run", return_value=MagicMock(returncode=0, stdout=ps_out, stderr="")),
    ):
        assert gateway_mod._scan_gateway_pids(set(), all_profiles=True) == expected


@pytest.mark.platforms("linux")
class TestPsFallbackBsdCompat:
    """The ps fallback must use flags BSD/macOS ps accepts (#73626, #74075).

    ``ps -A eww`` fails on macOS (BSD ``e`` is not the procps flag), which
    made gateway discovery silently return nothing whenever /proc is absent.
    Linux-only like ``TestProcFallback``: the real host selects the POSIX arm
    and only /proc's absence is faked, to force the ps rung.
    """

    def test_ps_fallback_uses_bsd_compatible_flags_and_columns(self):
        with (
            patch("os.path.isdir", side_effect=lambda p: p != "/proc"),
            patch("hermes_cli.gateway._get_ancestor_pids", return_value=set()),
            patch("subprocess.run") as mock_run,
        ):
            mock_run.return_value = MagicMock(returncode=1, stdout="", stderr="")
            assert not gateway_mod._scan_gateway_pids(set())

        ps_calls = [
            c[0][0] for c in mock_run.call_args_list if c[0] and c[0][0] and c[0][0][0] == "ps"
        ]
        assert ps_calls, "ps was not invoked at all"
        ps_call = ps_calls[0]
        assert "-Aww" in ps_call and "eww" not in " ".join(ps_call), ps_call
        assert "-o" in ps_call and "pid=,command=" in ps_call, ps_call


class TestGetServicePidsAllProfiles:
    """_get_service_pids(all_profiles=...) discovery across profiles."""

    @pytest.mark.platforms("macos")
    def test_default_scope_uses_current_profile_label(self):
        """Without all_profiles, only the current profile's launchd agent is
        located (per-label domain-explicit probe, #73627)."""
        located = []

        def _fake_locate(label):
            located.append(label)
            return ("gui/501", 123)

        with (
            patch("hermes_cli.gateway.supports_systemd_services", return_value=False),
            patch(
                "hermes_cli.gateway.get_launchd_label",
                return_value="ai.hermes.gateway.myprofile",
            ),
            patch(
                "hermes_cli.gateway._locate_launchd_gateway_service",
                side_effect=_fake_locate,
            ),
            patch("subprocess.run") as mock_run,
        ):
            pids = gateway_mod._get_service_pids()

        assert pids == {123}
        # Default scope: exactly the current profile's label, no fleet
        # enumeration and no bare `launchctl list` scan.
        assert located == ["ai.hermes.gateway.myprofile"]
        launchctl_calls = [
            c[0][0]
            for c in mock_run.call_args_list
            if c[0] and c[0][0] and c[0][0][0] == "launchctl"
        ]
        assert launchctl_calls == []

    @pytest.mark.platforms("macos")
    def test_all_profiles_enumerates_all_gateway_labels(self):
        """With all_profiles=True, every install-derived gateway label is
        located (#73627), and the bare ``launchctl list`` prefix scan still
        widens the EXCLUDE set with unmapped ai.hermes.gateway* agents
        (#74075 belt-and-suspenders)."""
        located = []
        label_pids = {
            "ai.hermes.gateway": 123,
            "ai.hermes.gateway-profile-b": 456,
        }

        def _fake_locate(label):
            located.append(label)
            pid = label_pids.get(label)
            return ("gui/501", pid) if pid else (None, None)

        with (
            patch("hermes_cli.gateway.supports_systemd_services", return_value=False),
            patch(
                "hermes_cli.gateway.get_launchd_label",
                return_value="ai.hermes.gateway",
            ),
            patch(
                "hermes_cli.gateway.launchd_gateway_labels_for_install",
                return_value=["ai.hermes.gateway", "ai.hermes.gateway-profile-b"],
            ),
            patch(
                "hermes_cli.gateway._locate_launchd_gateway_service",
                side_effect=_fake_locate,
            ),
            patch("subprocess.run") as mock_run,
        ):
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout=(
                    "999\t0\tai.hermes.gateway-unmapped\n"
                    "789\t0\tcom.apple.some.other.agent\n"
                ),
                stderr="",
            )
            pids = gateway_mod._get_service_pids(all_profiles=True)

        # Label-derived fleet + prefix-scan stragglers; non-gateway excluded.
        assert pids == {123, 456, 999}
        assert 789 not in pids
        assert sorted(located) == [
            "ai.hermes.gateway",
            "ai.hermes.gateway-profile-b",
        ]
        launchctl_calls = [
            c[0][0]
            for c in mock_run.call_args_list
            if c[0] and c[0][0] and c[0][0][0] == "launchctl"
        ]
        assert launchctl_calls == [["launchctl", "list"]]

    @pytest.mark.platforms("linux")
    def test_all_profiles_preserves_systemd_behavior(self):
        """systemd scope is unaffected by the all_profiles switch — it already
        lists every hermes-gateway* unit unconditionally."""
        with (
            patch("hermes_cli.gateway.supports_systemd_services", return_value=True),
            patch("subprocess.run") as mock_run,
        ):
            def _run_side_effect(args, **kwargs):
                args_list = list(args) if args else []
                cmd_str = " ".join(str(a) for a in args_list[:4])
                if "list-units" in cmd_str:
                    return MagicMock(
                        returncode=0,
                        stdout="hermes-gateway-jarvis.service loaded active running\n",
                        stderr="",
                    )
                if "show" in cmd_str and "MainPID" in cmd_str:
                    return MagicMock(returncode=0, stdout="123\n", stderr="")
                return MagicMock(returncode=0, stdout="", stderr="")

            mock_run.side_effect = _run_side_effect
            pids = gateway_mod._get_service_pids(all_profiles=True)

        assert pids == {123}


def test_gateway_descendants_keep_only_gateway_processes_and_degrade_to_empty():
    """A wrapped service job's gateway descendants are found; its other children (tool subprocesses) are
    not, and a failed process lookup adds nothing, so callers keep just the job PID (#105938)."""
    def _child(pid, cmd):
        return MagicMock(pid=pid, cmdline=MagicMock(return_value=cmd.split()))

    tree = MagicMock(Error=psutil.Error)
    tree.Process.return_value.children.return_value = [
        _child(11, f"python -m hermes_cli.stderr_timestamp --error-log e.log -- {_GATEWAY_CMD}"),
        _child(12, _GATEWAY_CMD),
        _child(13, _OTHER_CMD),
    ]
    broken = MagicMock(Error=psutil.Error)
    broken.Process.side_effect = psutil.NoSuchProcess(10)

    assert gateway_descendants_of(10, psutil_module=tree) == {11, 12}
    assert gateway_descendants_of(10, psutil_module=broken) == set()


@pytest.mark.platforms("linux")
def test_wrapped_systemd_service_includes_gateway_descendants():
    """A wrapped systemd unit (e.g. doppler run -> gateway run, #66900) includes its gateway
    descendants in _get_service_pids() while ignoring unrelated child processes."""
    def _run_side_effect(args, **kwargs):
        cmd_str = " ".join(str(a) for a in (list(args) if args else [])[:4])
        if "list-units" in cmd_str:
            return MagicMock(returncode=0, stdout="hermes-gateway.service loaded active running\n", stderr="")
        if "show" in cmd_str and "MainPID" in cmd_str:
            return MagicMock(returncode=0, stdout="200\n", stderr="")
        return MagicMock(returncode=0, stdout="", stderr="")

    def _child(pid, cmd):
        return MagicMock(pid=pid, cmdline=MagicMock(return_value=cmd.split()))

    fake_psutil = MagicMock(Error=psutil.Error)
    fake_psutil.Process.return_value.children.return_value = [
        _child(201, _GATEWAY_CMD),
        _child(202, _OTHER_CMD),
    ]
    with (
        patch("hermes_cli.gateway.supports_systemd_services", return_value=True),
        patch("subprocess.run", side_effect=_run_side_effect),
        patch.dict("sys.modules", {"psutil": fake_psutil}),
    ):
        pids = gateway_mod._get_service_pids(all_profiles=True)

    assert pids == {200, 201}


def test_update_manual_sweep_rechecks_service_pids_before_signaling(monkeypatch):
    """A wrapped service's gateway child appearing between the exclusion snapshot and
    find_gateway_pids() is filtered out before the manual sweep signals anything."""
    from hermes_cli import update_cmd_fleet as fleet
    from hermes_cli import update_cmd_posix_pause as pause

    # Snapshot 1 sees only the wrapper (100); by the time find_gateway_pids() runs, child 102 exists.
    snapshots = iter([{100}, {100, 102}, {100, 102}])
    monkeypatch.setattr(gateway_mod, "_get_service_pids", lambda all_profiles=False: next(snapshots))
    monkeypatch.setattr(gateway_mod, "find_gateway_pids", lambda exclude_pids=None, all_profiles=False: [102])
    monkeypatch.setattr(gateway_mod, "find_profile_gateway_processes", lambda exclude_pids=None: [])
    monkeypatch.setattr(fleet, "_scoped_manual_gateway_pids", lambda pids, keep=None: list(pids))
    monkeypatch.setattr(pause, "already_restarted", lambda: {"pids": set()})
    monkeypatch.setattr(pause, "kept_live_isolated", lambda: {"pids": set()})
    killed: list[int] = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: killed.append(pid))

    out = fleet._GatewayRestartOutcome(False, [], None, [], [], [], [], set())
    fleet._restart_manual_gateways(out, lambda: 1.0)

    assert killed == []
    assert out.killed_pids == set()
