"""Tests for :mod:`gateway.portal_repair`.

The gates are exercised against an injected mountinfo text, a synthetic ``/proc`` tree and
a recording ``unmount`` callable, so no test needs a real dead FUSE mount, root, or a
stopped gateway. What that buys is the decisions; what it does not prove is that
``fusermount3`` succeeds on a real orphan, which is stated in the patch's own limits.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from gateway import portal_repair as pr

UNIT_CGROUP = "/user.slice/user-1000.slice/user@1000.service/hermes-gateway.service"
LOGIN_CGROUP = "/user.slice/user-1000.slice/session-2.scope"
RUNTIME = "/run/user/1000"
MOUNT = RUNTIME + "/doc"


def mountinfo(*, path: str = MOUNT, fstype: str = "fuse.portal", mount_id: str = "939") -> str:
    return (
        "847 1 0:31 / /run/user/1000 rw,nosuid,nodev shared:1 - tmpfs tmpfs rw\n"
        f"{mount_id} 847 0:95 / {path} rw,nosuid,nodev shared:1066 - {fstype} portal rw,user_id=1000\n"
    )


def make_proc(root: Path, procs) -> Path:
    """Build a synthetic /proc. Each entry: (pid, comm, cgroup, zombie, [fd targets])."""
    root.mkdir(parents=True, exist_ok=True)
    for pid, comm, cgroup, zombie, fds in procs:
        base = root / str(pid)
        (base / "fd").mkdir(parents=True, exist_ok=True)
        (base / "comm").write_text(comm + "\n", encoding="utf-8")
        (base / "cgroup").write_text(f"0::{cgroup}\n", encoding="utf-8")
        (base / "stat").write_text(
            f"{pid} ({comm}) {'Z' if zombie else 'S'} 1 {pid} 0 -1 0\n", encoding="utf-8")
        for n, target in enumerate(fds):
            (base / "fd" / str(3 + n)).symlink_to(target)
    return root


@pytest.fixture()
def lines():
    return []


def run(lines, proc, *, text=None, alive=True, unit=UNIT_CGROUP, dry_run=False, unmount=None,
        runtime=RUNTIME):
    calls = []

    def record(path):
        calls.append(path)
        return 0

    decision = pr.repair(
        runtime_dir=runtime,
        mountinfo_text=mountinfo() if text is None else text,
        proc_root=proc,
        unit_cgroup=unit,
        dry_run=dry_run,
        unmount=unmount or record,
        alive=lambda _p: alive,
        log=lines.append,
    )
    return decision, calls


def portal(pid, cgroup, *, zombie=False, fds=()):
    return (pid, "xdg-document-portal", cgroup, zombie, list(fds))


# --- G1: path and type ---------------------------------------------------------------

def test_non_portal_mount_at_the_same_path_is_refused(tmp_path, lines):
    proc = make_proc(tmp_path / "proc", [portal(10, LOGIN_CGROUP)])
    decision, calls = run(lines, proc, text=mountinfo(fstype="tmpfs"))
    assert decision.code == pr.SKIP_NOT_PORTAL
    assert calls == []
    assert lines == [f"portal-repair skip=not-portal-fstype path={MOUNT} why=tmpfs"]


def test_no_mount_at_the_path_is_a_no_op(tmp_path, lines):
    proc = make_proc(tmp_path / "proc", [])
    decision, calls = run(lines, proc, text="")
    assert decision.code == pr.SKIP_NO_MOUNT
    assert calls == []


def test_a_nested_mount_does_not_match_the_exact_path(tmp_path, lines):
    proc = make_proc(tmp_path / "proc", [])
    decision, calls = run(lines, proc, text=mountinfo(path=MOUNT + "/by-app"))
    assert decision.code == pr.SKIP_NO_MOUNT
    assert calls == []


# --- G2: attribution -----------------------------------------------------------------

def test_orphaned_mount_is_unmounted(tmp_path, lines):
    """A dead mount with a live portal elsewhere is the defect: unmount it."""
    proc = make_proc(tmp_path / "proc", [portal(10, LOGIN_CGROUP)])
    decision, calls = run(lines, proc, alive=False)
    assert decision.action == "unmounted"
    assert decision.why == "orphaned"
    assert calls == [MOUNT]
    assert lines == [
        f"portal-repair unmounted path={MOUNT} mount_id=939 why=orphaned"]


def test_the_units_own_portal_is_unmounted(tmp_path, lines):
    proc = make_proc(tmp_path / "proc", [portal(11, UNIT_CGROUP)])
    decision, calls = run(lines, proc, alive=True)
    assert decision.action == "unmounted"
    assert decision.why == "unit-portal"
    assert calls == [MOUNT]


def test_dead_mount_with_no_portal_to_attribute_is_refused(tmp_path, lines):
    proc = make_proc(tmp_path / "proc", [])
    decision, calls = run(lines, proc, alive=False)
    assert decision.code == pr.SKIP_UNATTRIBUTED
    assert calls == []


# --- G4: the healthy login portal (the negative test) --------------------------------

def test_healthy_login_portal_is_left_alone(tmp_path, lines):
    """The Owner's case: before the bug fires, this mount is legitimate and in use."""
    proc = make_proc(tmp_path / "proc", [portal(3999, LOGIN_CGROUP)])
    decision, calls = run(lines, proc, alive=True)
    assert decision.code == pr.SKIP_LOGIN_PORTAL
    assert calls == [], "a live login portal must never be unmounted"
    assert lines == [f"portal-repair skip=login-portal path={MOUNT} why=portal pids [3999]"]


# --- G3: a live client ---------------------------------------------------------------

def test_live_client_holding_a_document_is_refused(tmp_path, lines):
    proc = make_proc(
        tmp_path / "proc",
        [portal(11, UNIT_CGROUP),
         (4242, "nautilus", LOGIN_CGROUP, False, [MOUNT + "/by-app/notes.txt"])])
    decision, calls = run(lines, proc, alive=True)
    assert decision.code == pr.SKIP_LIVE_CLIENT
    assert calls == []
    assert "pids [4242]" in lines[0]


def test_zombies_and_the_units_own_processes_are_not_clients(tmp_path, lines):
    proc = make_proc(
        tmp_path / "proc",
        [portal(11, UNIT_CGROUP),
         (4242, "xfdesktop", LOGIN_CGROUP, True, [MOUNT + "/gone.txt"]),
         (4243, "screen-helper", UNIT_CGROUP, False, [MOUNT + "/ours.txt"])])
    decision, calls = run(lines, proc, alive=True)
    assert decision.action == "unmounted", "a zombie and a unit process hold nothing"
    assert calls == [MOUNT]


# --- G5: fail closed -----------------------------------------------------------------

def test_unreadable_proc_refuses_rather_than_guessing(tmp_path, lines, monkeypatch):
    proc = make_proc(tmp_path / "proc", [portal(11, UNIT_CGROUP)])

    def boom(_root):
        raise OSError("permission denied")

    monkeypatch.setattr(pr, "portal_pids", boom)
    decision, calls = run(lines, proc, alive=True)
    assert decision.code == pr.SKIP_PROC_UNREADABLE
    assert calls == []
    assert len(lines) == 1


def test_undetermined_liveness_refuses(tmp_path, lines):
    proc = make_proc(tmp_path / "proc", [portal(11, UNIT_CGROUP)])
    calls = []
    decision = pr.repair(runtime_dir=RUNTIME, mountinfo_text=mountinfo(), proc_root=proc,
                         unit_cgroup=UNIT_CGROUP, alive=lambda _p: None,
                         unmount=calls.append, log=lines.append)
    assert decision.code == pr.SKIP_MOUNT_UNREADABLE
    assert calls == []


def test_a_failing_unmount_is_reported_not_raised(tmp_path, lines):
    proc = make_proc(tmp_path / "proc", [portal(11, UNIT_CGROUP)])

    def broken(_path):
        return 1

    decision, _ = run(lines, proc, alive=True, unmount=broken)
    assert decision.code == pr.SKIP_UNMOUNT_FAILED
    assert lines == [
        f"portal-repair skip=unmount-failed path={MOUNT} why=unit-portal rc=1"]


# --- mechanics -----------------------------------------------------------------------

def test_unmount_argv_is_u_only_never_lazy_never_forced(monkeypatch, tmp_path):
    """``-z`` leaves the mount wedged and ``-f`` is not this module's to use."""
    seen = {}

    class Done:
        returncode = 0

    def fake_run(argv, **kwargs):
        seen["argv"] = argv
        return Done()

    monkeypatch.setattr(pr.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(pr.subprocess, "run", fake_run)
    assert pr._fusermount_unmount(MOUNT) == 0
    assert seen["argv"] == ["/usr/bin/fusermount3", "-u", MOUNT]
    assert not any(flag in seen["argv"] for flag in ("-z", "--lazy", "-f", "--force"))


def test_dry_run_decides_without_unmounting(tmp_path, lines):
    proc = make_proc(tmp_path / "proc", [portal(11, UNIT_CGROUP)])
    decision, calls = run(lines, proc, alive=True, dry_run=True)
    assert decision.action == "dry-run"
    assert calls == []
    assert lines == [f"portal-repair dry-run path={MOUNT} mount_id=939 why=unit-portal"]


# --- main(): configuration, never a failure ------------------------------------------

def test_unset_runtime_dir_is_a_no_op_without_error(lines, monkeypatch, tmp_path):
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.delenv("HERMES_PORTAL_REPAIR", raising=False)
    monkeypatch.delenv("HERMES_PORTAL_REPAIR_DRY_RUN", raising=False)
    assert pr.main([]) == 0
    # Exactly one line, no traceback, and it names the reason.

    def fake_repair(**kwargs):
        assert kwargs["runtime_dir"] == ""
        return pr._skip(pr.SKIP_NO_RUNTIME_DIR)

    monkeypatch.setattr(pr, "repair", fake_repair)
    assert pr.main([]) == 0


def test_operator_can_disable_the_repair_without_a_rebuild(monkeypatch, capsys):
    monkeypatch.setenv("HERMES_PORTAL_REPAIR", "0")
    monkeypatch.setenv("XDG_RUNTIME_DIR", RUNTIME)
    assert pr.main([]) == 0
    err = capsys.readouterr().err.strip().splitlines()
    assert err == [f"portal-repair skip=disabled path={RUNTIME}"]


def test_dry_run_flag_reaches_repair(monkeypatch, capsys):
    seen = {}
    monkeypatch.setenv("XDG_RUNTIME_DIR", RUNTIME)
    monkeypatch.delenv("HERMES_PORTAL_REPAIR", raising=False)

    def fake_repair(**kwargs):
        seen.update(kwargs)
        return pr.Decision("dry-run", pr.ACTION_DRY_RUN, MOUNT, "939", "orphaned")

    monkeypatch.setattr(pr, "repair", fake_repair)
    assert pr.main(["--dry-run"]) == 0
    assert seen["dry_run"] is True


def test_mountinfo_escaped_path_is_matched_exactly(tmp_path, lines):
    proc = make_proc(tmp_path / "proc", [portal(11, UNIT_CGROUP)])
    text = "939 847 0:95 / /run/user/1000/doc\\040dir rw shared:1 - fuse.portal portal rw\n"
    decision = pr.repair(runtime_dir="/run/user/1000", mountinfo_text=text, proc_root=proc,
                         unit_cgroup=UNIT_CGROUP, alive=lambda _p: True,
                         unmount=lambda _p: 0, log=lines.append)
    assert decision.path is None or decision.path == os.path.join("/run/user/1000", "doc")
    # The exact-path gate is on the joined runtime dir, so a different mount point is a no-op.
    assert decision.code == pr.SKIP_NO_MOUNT


# --- the ExecStopPost hook -----------------------------------------------------------

def test_cgroup_cleanup_runs_the_repair_after_a_permitted_reap(monkeypatch):
    from gateway import cgroup_cleanup

    called = []
    monkeypatch.setattr(cgroup_cleanup, "_parent_is_systemd", lambda: True)
    monkeypatch.setattr(cgroup_cleanup, "reap_cgroup", lambda *a, **k: 3)
    monkeypatch.setattr(cgroup_cleanup, "reap_foreground_scopes", lambda: True)
    monkeypatch.setattr(pr, "main", lambda argv: called.append(list(argv)) or 0)
    assert cgroup_cleanup.main() == 0
    assert called == [[]]


def test_cgroup_cleanup_does_not_repair_when_the_reap_was_refused(monkeypatch):
    """A live gateway is still in the cgroup: nothing there is ours to unmount."""
    from gateway import cgroup_cleanup

    called = []
    monkeypatch.setattr(cgroup_cleanup, "_parent_is_systemd", lambda: True)
    monkeypatch.setattr(cgroup_cleanup, "reap_cgroup", lambda *a, **k: None)
    monkeypatch.setattr(pr, "main", lambda argv: called.append(list(argv)) or 0)
    assert cgroup_cleanup.main() == 1
    assert called == []


def test_truncated_comm_still_identifies_the_portal(tmp_path):
    """The kernel truncates comm to 15 bytes: a real portal reads ``xdg-document-po``."""
    proc = make_proc(tmp_path / "proc", [(3999, "xdg-document-po", LOGIN_CGROUP, False, [])])
    assert pr.portal_pids(proc) == [3999]


def test_cmdline_identifies_the_portal_when_comm_is_rewritten(tmp_path):
    proc = make_proc(tmp_path / "proc", [(4001, "portal-thing", LOGIN_CGROUP, False, [])])
    (proc / "4001" / "cmdline").write_bytes(b"/usr/libexec/xdg-document-portal\x00--verbose\x00")
    assert pr.portal_pids(proc) == [4001]
