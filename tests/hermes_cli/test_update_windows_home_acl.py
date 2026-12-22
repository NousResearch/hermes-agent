"""Windows update ACL repair contracts (the Windows ACL effect: ``tests/test_hermes_dir_acl_windows.py``)."""

import os
import subprocess
import threading
import time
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
    caller = threading.get_ident()

    def grant(path, *_a, **_k):
        # A thread an earlier pooled test left running creates its own dirs while this fake is in place.
        if threading.get_ident() == caller:
            granted.append(os.path.realpath(path))
    monkeypatch.setattr(hermes_dir_acl, "_grant_with_pywin32", grant)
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




@pytest.mark.parametrize("case", ["named first, one deferral per update", "owed: budget cut a named path",
                                  "owed: linked logs", "owed: hard link", "owed: unlistable named dir",
                                  "deadline: directory of links", "deadline: named listing",
                                  "deadline: link map", "deadline: subprocess waits"])
def test_repair_budget_grants_startup_paths_first_and_bounds_every_stage(monkeypatch, tmp_path, capsys, case):
    """#143124 review: the walk's order is the file system's, so the named startup paths are granted
    first and the step succeeds only when each got its grant; a deferral is recorded per update, so a
    sibling step's failure re-running the tail does not pay the budget again; a closed stderr never
    aborts it; and every enumeration (links included), the link map and the subprocess waits stop at
    the deadline."""
    from hermes_cli import update_receipt

    home = tmp_path / "home"
    (home / "zzz-cache").mkdir(parents=True)
    granted, _runs = _fake_elevated(monkeypatch, tmp_path)
    if case.startswith("deadline: directory") or case.startswith("deadline: named"):
        where = home / ("gateway-locks" if "named" in case else "zzz-cache")
        where.mkdir(exist_ok=True)
        for i in range(300):
            (where / f"link{i}").symlink_to(tmp_path, target_is_directory=True)
        checked = []
        real = hermes_dir_acl.is_reparse_point
        monkeypatch.setattr(hermes_dir_acl, "is_reparse_point", lambda p: checked.append(p) or real(p))
        monkeypatch.setattr(hermes_dir_acl, "time", SimpleNamespace(
            monotonic=lambda: 0.0 if len(checked) < 20 else float("inf")))
        if "named" in case:  # the token locks' listing did not finish: a named path is left
            with pytest.raises(RuntimeError, match="may not be able to use"):
                maint.repair_windows_home_acl(budget_s=60)
        else:  # the bulk walk's listing stops; the named paths had their grants
            maint.repair_windows_home_acl(budget_s=60)
        assert len(checked) < 40, "an enumeration ran past the deadline"
        return
    if case == "deadline: link map":
        with pytest.raises(hermes_dir_acl.AclGrantDeferred):
            hermes_dir_acl._link_ancestor_dirs(home, {home / f"l{n}" for n in range(1000)}, time.monotonic() - 1)
        return
    if case == "deadline: subprocess waits":
        waits = []
        monkeypatch.setattr(hermes_dir_acl.subprocess, "run", lambda argv, **kw: waits.append(kw["timeout"]) or
                            SimpleNamespace(stdout='"h\\\\u","S-1-5-21-1"'))
        hermes_dir_acl._whoami_sid.cache_clear()
        token = hermes_dir_acl._walk_deadline.set(time.monotonic() + 5)
        try:
            hermes_dir_acl._grant_with_icacls(home / "f", False, expected=str(home / "f"))
        finally:
            hermes_dir_acl._walk_deadline.reset(token)
            hermes_dir_acl._whoami_sid.cache_clear()
        assert len(waits) == 2 and max(waits) <= 5  # whoami and icacls, clamped to what is left
        return
    for name in ("sessions", "gateway-locks", "memories", "profiles/work"):
        (home / name).mkdir(parents=True)
    for name in ("config.yaml", "state.db", "gateway.lock", "profiles/work/gateway.lock", "sessions/sessions.json",
                 "gateway-locks/old.lock", "memories/MEMORY.md", "memories/USER.md"):
        (home / name).write_text("{}")
    for i in range(30):
        (home / "zzz-cache" / f"f{i}").write_bytes(b"x")
    named = {str(home / p).rstrip(os.sep) for p in (
        "", "config.yaml", "state.db", "gateway.lock", "profiles/work/gateway.lock", "sessions", "sessions/sessions.json",
        "gateway-locks", "gateway-locks/old.lock", "memories", "memories/MEMORY.md", "memories/USER.md")}
    if case.startswith("owed"):  # never certified: the step fails and stays owed, on either exit
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "gateway.log").write_text("not Hermes's")
        if "linked" in case:
            (home / "logs").symlink_to(outside, target_is_directory=True)  # never granted through
        elif "hard link" in case:
            os.link(home / "state.db", tmp_path / "state.db.other-name")
        elif "unlistable" in case:
            monkeypatch.setattr(hermes_dir_acl.os, "scandir", lambda d, real=os.scandir: (
                (_ for _ in ()).throw(PermissionError(13, "denied", str(d))) if os.path.basename(d) == "profiles" else real(d)))
        elif "budget" in case:
            monkeypatch.setattr(hermes_dir_acl, "time", SimpleNamespace(
                monotonic=lambda: 0.0 if len(granted) < 2 else float("inf")))
        with pytest.raises(RuntimeError, match="may not be able to use"):
            maint.repair_windows_home_acl(budget_s=60 if "budget" in case else 0)
        assert "Hermes needs to start" in capsys.readouterr().err
        assert not any("outside" in p for p in granted)
        return
    budget = len(named)
    monkeypatch.setattr(hermes_dir_acl, "time", SimpleNamespace(
        monotonic=lambda: 0.0 if len(granted) < budget else float("inf")))
    monkeypatch.setattr(update_receipt, "current_correlation_id", lambda: None)  # a receiptless source tail
    pending = tmp_path / "state" / "source-completion-pending"
    pending.parent.mkdir()
    pending.write_text("source update tail not finished\n")
    monkeypatch.setattr("hermes_cli.venv_sync.completion_pending_path", lambda _root: pending)

    maint.repair_windows_home_acl(budget_s=60)  # deferred after the named paths: returns

    assert {p.rstrip(os.sep) for p in granted} == named
    err = capsys.readouterr().err
    assert "stopped at its" in err and "/T" not in err  # never advise a junction-following icacls /T

    class Closed:
        def write(self, _text):
            raise BrokenPipeError(32, "Broken pipe")

        def flush(self):
            raise BrokenPipeError(32, "Broken pipe")

    monkeypatch.setattr("sys.stderr", Closed())
    maint.repair_windows_home_acl(budget_s=60)  # a tail retry of the same obligation keeps its id: skipped
    assert len(granted) == len(named)
    monkeypatch.setattr(update_receipt, "current_correlation_id", lambda: "update-2")
    maint.repair_windows_home_acl(budget_s=0)  # a new update over the still-pending tail resumes
    assert len(granted) > len(named)
    before = len(granted)
    from hermes_cli import venv_sync
    venv_sync.clear_completion(tmp_path)  # that tail finished; a receiptless change arms its own
    monkeypatch.setattr(update_receipt, "current_correlation_id", lambda: None)
    pending.write_text("source update tail not finished\n")
    maint.repair_windows_home_acl(budget_s=0)  # resumes too, despite the closed stderr
    assert len(granted) > before
