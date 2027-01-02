"""A ready gateway orphaned on an older MSIX package version is replaced by ensure when idle.

Regression tests for issue #181774: after a Windows MSIX update leaves a detached gateway running
from the previous ``NousResearch.HermesBundled_*`` version, ``ensure_gateway_runtime`` (called by
Desktop boot and CLI clients) must replace it once idle instead of re-attaching forever. Downgrades,
other package families, non-MSIX installs, ``--no-replace`` rollbacks, non-full callers, and busy
gateways are never stopped.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import gateway_runtime as runtime
from hermes_cli import gateway_runtime_replace as replace
from hermes_cli.gateway_runtime import GatewayDiscovery, GatewayEndpoint

OLD_PKG = "NousResearch.HermesBundled_2026.8665.2170.0_arm64__e60prshbsznhj"
NEW_PKG = "NousResearch.HermesBundled_2027.17.3446.0_arm64__e60prshbsznhj"
CANARY_PKG = "NousResearch.HermesBundledCanary_2026.8665.2170.0_arm64__e60prshbsznhj"
APPS = r"C:\Program Files\WindowsApps"
OLD_EXE = rf"{APPS}\{OLD_PKG}\app\resources\agent-payload\tools\python\python.exe"
NEW_EXE = rf"{APPS}\{NEW_PKG}\app\resources\agent-payload\tools\python\python.exe"
CANARY_EXE = rf"{APPS}\{CANARY_PKG}\app\resources\agent-payload\tools\python\python.exe"
VENV_EXE = r"C:\Users\me\AppData\Local\hermes\venv\Scripts\python.exe"
WIN_ENV = {"ProgramFiles": r"C:\Program Files"}


def _ready(home: Path) -> GatewayDiscovery:
    return GatewayDiscovery("ready", GatewayEndpoint(
        profile_id=str(home), instance_id="old", authority_epoch=1, runtime_protocol=1,
        api_origin="http://127.0.0.1:1", supervisor="none",
        capabilities=frozenset({"session-authority-v1"}),
    ))


@pytest.mark.parametrize(
    ("owner_exe", "own_exe", "expected"),
    [
        (OLD_EXE, NEW_EXE, True),
        (NEW_EXE, NEW_EXE, False),
        (NEW_EXE, OLD_EXE, False),  # never downgrade a newer package's gateway
        (CANARY_EXE, NEW_EXE, False),  # never cross package families
        (VENV_EXE, NEW_EXE, False),  # never touch a source/CLI checkout gateway
        (OLD_EXE, VENV_EXE, False),  # non-MSIX caller never replaces an MSIX gateway
        (None, NEW_EXE, False),
        (rf"{APPS}\NousResearch.HermesBundled_invalid_arm64__e60prshbsznhj\python.exe", NEW_EXE, False),
    ],
)
def test_older_same_package_comparison(owner_exe, own_exe, expected):
    assert replace._older_same_package(owner_exe, own_exe, WIN_ENV) is expected


def test_owner_runs_older_package_checks_verified_owner_exe(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("ProgramFiles", r"C:\Program Files")
    monkeypatch.setattr(replace, "_identify", lambda control, timeout: (control, {"pid": 32540, "start_time": 1.0}))
    monkeypatch.setattr(replace, "_verified_owner", lambda control, payload: (32540, 1.0))

    import hermes_cli.windows_package_update_gateways as pkg_gw
    monkeypatch.setattr(pkg_gw, "_process_exe", lambda pid: OLD_EXE if pid == 32540 else None)

    assert replace.owner_runs_older_package(home, deadline=1e12, own_exe=NEW_EXE) is True
    assert replace.owner_runs_older_package(home, deadline=1e12, own_exe=OLD_EXE) is False


def test_owner_runs_older_package_skips_probe_for_non_msix_and_unverified_owner(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("ProgramFiles", r"C:\Program Files")
    monkeypatch.setattr(replace, "_identify", lambda *a, **kw: pytest.fail("should not probe"))
    assert replace.owner_runs_older_package(home, deadline=1e12, own_exe=VENV_EXE) is False
    assert replace.owner_runs_older_package(home, deadline=0.0, own_exe=NEW_EXE) is False

    monkeypatch.setattr(replace, "_identify", lambda control, timeout: (control, {"pid": 1}))
    monkeypatch.setattr(replace, "_verified_owner", lambda control, payload: "foreign_install")
    assert replace.owner_runs_older_package(home, deadline=1e12, own_exe=NEW_EXE) is False


def test_upgrade_older_package_replaces_idle_owner_once(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    observed = _ready(home)
    replaced: set[Path] = set()
    stopped: list[Path] = []
    monkeypatch.setattr(replace, "owner_runs_older_package", lambda control, *, deadline: True)
    monkeypatch.setattr(runtime, "_owner_has_live_work", lambda control: False)
    monkeypatch.setattr(replace, "replace_incompatible_owner",
                        lambda target, *, deadline: stopped.append(target) or None)

    first = runtime._upgrade_older_package(home, observed, deadline=1e12, replaced=replaced, full=True, windows=True)
    second = runtime._upgrade_older_package(home, observed, deadline=1e12, replaced=replaced, full=True, windows=True)

    assert (first.state, first.reason_code) == ("draining", "replaced")
    assert second is observed
    assert stopped == [home]


def test_upgrade_older_package_leaves_busy_or_ineligible_owner_alone(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    observed = _ready(home)
    monkeypatch.setattr(replace, "owner_runs_older_package", lambda control, *, deadline: True)
    monkeypatch.setattr(replace, "replace_incompatible_owner", lambda *a, **kw: pytest.fail("must not stop"))

    # Busy owner stays running until idle.
    monkeypatch.setattr(runtime, "_owner_has_live_work", lambda control: True)
    assert runtime._upgrade_older_package(home, observed, deadline=1e12, replaced=set(), full=True, windows=True) is observed

    # Rollback (--no-replace), non-full callers, and non-Windows skip replacement.
    monkeypatch.setattr(runtime, "_owner_has_live_work", lambda control: False)
    assert runtime._upgrade_older_package(home, observed, deadline=1e12, replaced=None, full=True, windows=True) is observed
    assert runtime._upgrade_older_package(home, observed, deadline=1e12, replaced=set(), full=False, windows=True) is observed
    assert runtime._upgrade_older_package(home, observed, deadline=1e12, replaced=set(), full=True, windows=False) is observed


def test_upgrade_older_package_keeps_observed_when_replace_refused(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    observed = _ready(home)
    replaced: set[Path] = set()
    monkeypatch.setattr(replace, "owner_runs_older_package", lambda control, *, deadline: True)
    monkeypatch.setattr(runtime, "_owner_has_live_work", lambda control: False)
    monkeypatch.setattr(replace, "replace_incompatible_owner", lambda target, *, deadline: "owner_working")

    result = runtime._upgrade_older_package(home, observed, deadline=1e12, replaced=replaced, full=True, windows=True)

    assert result is observed
    assert home in replaced
