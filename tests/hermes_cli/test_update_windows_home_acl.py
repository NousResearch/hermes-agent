"""Windows update ACL repair contracts (the Windows ACL effect: ``tests/test_hermes_dir_acl_windows.py``)."""

import os
import subprocess
from types import SimpleNamespace

import pytest

import hermes_dir_acl
from hermes_cli import update_windows_acl as maint


@pytest.fixture(autouse=True)
def _full_token(monkeypatch):
    """These contracts are a UAC-elevated (Full token) session's. A Default token (UAC off, the
    built-in Administrator) skips the repair (#143124 ruling), and some runners have one."""
    monkeypatch.setattr(hermes_dir_acl, "process_elevation_type", lambda: 2)


def _fake_elevated(monkeypatch, tmp_path, elevated=True):
    granted, runs = [], []
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    sid_row = '"host\\\\user","S-1-5-21-1-2-3-1001"\n'  # whoami /user /fo csv /nh

    def run(argv, **kw):
        runs.append(argv)
        return subprocess.CompletedProcess(argv, 0, sid_row if argv[0] == "whoami" else "", "")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(hermes_dir_acl, "process_is_elevated", lambda: elevated)
    monkeypatch.setattr(hermes_dir_acl, "_grant_with_pywin32",
                        lambda path, *_a, **_k: granted.append(os.path.realpath(path)))
    return granted, runs


def test_repair_runs_only_from_an_elevated_update(monkeypatch, tmp_path):
    """A non-elevated update created nothing Administrators-only and could not rewrite it anyway;
    the recursive grant over the whole home is skipped there."""
    (tmp_path / "home").mkdir()
    granted, runs = _fake_elevated(monkeypatch, tmp_path, elevated=False)
    maint.repair_windows_home_acl()  # the production call: probed, unelevated
    maint.repair_windows_home_acl(elevated=False)
    assert granted == [] and runs == []
    maint.repair_windows_home_acl(elevated=True)
    assert granted == [str(tmp_path / "home")]


def test_repair_never_recurses_through_a_link_inside_the_home(monkeypatch, tmp_path):
    """P2-5: ``icacls HOME /grant ... /T`` follows junctions inside the home, so an elevated update
    granted the user full control of whatever a same-user junction pointed at."""
    home = tmp_path / "home"
    (home / "cache").mkdir(parents=True)
    outside = tmp_path / "Program Files" / "X"
    (outside / "bin").mkdir(parents=True)
    (home / "cache" / "images").symlink_to(outside, target_is_directory=True)
    granted, runs = _fake_elevated(monkeypatch, tmp_path)
    maint.repair_windows_home_acl()
    assert not any(argv and argv[0] == "icacls" and "/T" in argv for argv in runs), runs
    assert granted == [str(home), str(home / "cache")]


def test_repair_stays_owed_when_nothing_could_be_granted(monkeypatch, tmp_path):
    (tmp_path / "home").mkdir()
    _fake_elevated(monkeypatch, tmp_path)

    def denied(path, *_a, **_k):
        raise OSError("access denied")

    monkeypatch.setattr(hermes_dir_acl, "_grant_with_pywin32", denied)
    with pytest.raises(RuntimeError, match="could not restore user access"):
        maint.repair_windows_home_acl()


def test_repair_walks_below_an_operator_linked_home(monkeypatch, tmp_path):
    """Review-9 (d): with HERMES_HOME itself a link the tree repair returned (0, [home], []) and the
    update step reported success having repaired nothing. The home is pinned to its real dir; a link
    beneath it is still refused."""
    real = tmp_path / "real-home"
    (real / "state").mkdir(parents=True)
    (real / "state" / "s.json").write_text("{}")
    outside = tmp_path / "outside"
    outside.mkdir()
    (real / "jn").symlink_to(outside, target_is_directory=True)
    granted, _runs = _fake_elevated(monkeypatch, tmp_path)
    (tmp_path / "home").symlink_to(real, target_is_directory=True)
    maint.repair_windows_home_acl()
    assert sorted(granted) == sorted([str(real), str(real / "state"), str(real / "state" / "s.json")])


def test_repair_that_repaired_nothing_stays_owed(monkeypatch, tmp_path):
    _fake_elevated(monkeypatch, tmp_path)
    (tmp_path / "home").symlink_to(tmp_path / "gone", target_is_directory=True)  # dangling
    with pytest.raises(RuntimeError, match="nothing was repaired"):
        maint.repair_windows_home_acl()



def _budget_after(monkeypatch, granted, grants: int) -> None:
    """The repair's budget runs out once *grants* grants were written (a stand-in clock)."""
    monkeypatch.setattr(hermes_dir_acl, "time", SimpleNamespace(
        monotonic=lambda: 0.0 if len(granted) < grants else float("inf")))


def test_deferred_repair_grants_essentials_first_and_skips_only_its_update(monkeypatch, tmp_path, capsys):
    """#143124 review: the walk's order is the file system's, so a budget could expire in a cache
    with ``sessions`` / ``gateway-locks`` unusable; and a sibling step's failure re-ran the tail,
    paying the budget again for the same update. A closed stderr must not abort the repair."""
    from hermes_cli import venv_sync

    home = tmp_path / "home"
    for name in ("zzz-cache/a", "sessions/2026", "gateway-locks", "logs"):
        (home / name).mkdir(parents=True)
    for i in range(50):
        (home / "zzz-cache" / "a" / f"f{i}").write_bytes(b"x")
    (home / "gateway-locks" / "old.lock").write_text("{}")
    (home / "sessions" / "sessions.json").write_text("{}")
    granted, _runs = _fake_elevated(monkeypatch, tmp_path)
    essentials = {str(home / p) for p in ("", "zzz-cache", "sessions", "gateway-locks", "logs", "sessions/2026",
                                          "sessions/sessions.json", "gateway-locks/old.lock")}
    _budget_after(monkeypatch, granted, len(essentials))
    pending = tmp_path / "state" / "source-completion-pending"
    pending.parent.mkdir()
    pending.write_text("x")
    monkeypatch.setattr(venv_sync, "completion_pending_path", lambda _root: pending)

    maint.repair_windows_home_acl(budget_s=60)  # deferred: returns, never raises

    assert {p.rstrip(os.sep) for p in granted} == {p.rstrip(os.sep) for p in essentials}
    err = capsys.readouterr().err
    assert "stopped at its" in err and "/T" not in err  # never advise a junction-following icacls /T

    class Closed:
        def write(self, _text):
            raise BrokenPipeError(32, "Broken pipe")

        def flush(self):
            raise BrokenPipeError(32, "Broken pipe")

    monkeypatch.setattr("sys.stderr", Closed())
    maint.repair_windows_home_acl(budget_s=60)  # a tail retry of the same update: skipped
    assert len(granted) == len(essentials)
    os.utime(pending, ns=(1, 1))  # the next update re-arms the marker
    maint.repair_windows_home_acl(budget_s=0)  # runs again (unbounded here), despite the closed stderr
    assert len(granted) > len(essentials)


def test_deferral_that_left_an_essential_unusable_fails_the_step(monkeypatch, tmp_path, capsys):
    """Running out of budget before what Hermes needs to start is usable is a failure, not success."""
    (tmp_path / "home" / "sessions").mkdir(parents=True)
    granted, _runs = _fake_elevated(monkeypatch, tmp_path)
    _budget_after(monkeypatch, granted, 0)

    with pytest.raises(RuntimeError, match="cannot use"):
        maint.repair_windows_home_acl(budget_s=60)
    assert "Hermes needs to start" in capsys.readouterr().err
