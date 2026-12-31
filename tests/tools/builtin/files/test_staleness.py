"""Behavior contracts and Hypothesis state machine for FileLedger and write/patch staleness."""

import base64
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import Bundle, RuleBasedStateMachine, invariant, rule

from terminal_backends.local import LocalEnvironment
from tools.builtin.files import state as file_state, tool as file_tools, tracking as file_tools_read_tracking
from tools.builtin.files.models import ReadResult
from tools.builtin.files.operations import ShellFileOperations
from tools.builtin.files.state import UNKNOWN, FileLedger, Refusal, Version
from tools.builtin.files.tool import (
    clear_file_ops_cache,
    patch_tool,
    read_file_tool,
    write_file_tool,
)


def _j(raw: str) -> dict:
    return json.loads(raw)


def _bind_local(monkeypatch, tmp_path):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))


class FileLedgerStateMachine(RuleBasedStateMachine):
    """Pure in-memory model of FileLedger staleness, ownership, and baseline rules."""

    tasks = st.sampled_from(["t1", "t2", "t3"])
    paths = st.sampled_from(["/w/a.py", "/w/b.py"])

    def __init__(self) -> None:
        super().__init__()
        self.ledger = FileLedger()
        self.disk: dict[str, Version] = {"/w/a.py": Version("v0"), "/w/b.py": Version("v0")}
        self.ver_seq = 0
        # Model per (task, path): (version, complete, blind_patch)
        self.views: dict[tuple[str, str], tuple[Version, bool, bool]] = {}
        self.last_writer: dict[str, str] = {}

    def _fresh_ver(self) -> Version:
        self.ver_seq += 1
        return Version(f"v{self.ver_seq}")

    @rule(task=tasks, path=paths, complete=st.booleans())
    def read(self, task: str, path: str, complete: bool) -> None:
        cur = self.disk[path]
        self.ledger.saw(task, path, cur, complete=complete)
        prev = self.views.get((task, path))
        if not complete and prev is not None and prev[1] and prev[0] == cur:
            # Partial reread of an unchanged complete view preserves full baseline.
            self.views[(task, path)] = (cur, True, False)
        else:
            self.views[(task, path)] = (cur, complete, False)

    @rule(path=paths)
    def external_modify(self, path: str) -> None:
        self.disk[path] = self._fresh_ver()

    @rule(task=tasks, path=paths)
    def write_whole(self, task: str, path: str) -> None:
        cur = self.disk[path]
        verdict = self.ledger.decide(task, path, cur, whole_file=True)
        view = self.views.get((task, path))
        sibling = self.last_writer.get(path)
        has_sibling = sibling is not None and sibling != task

        if has_sibling and (view is None or view[0] != cur or not view[1]):
            assert verdict is not None
        if view is None:
            assert verdict is not None and verdict[0] in (Refusal.UNSEEN, Refusal.SIBLING_WROTE)
            return
        if view[2]:
            assert verdict is not None and verdict[0] in (Refusal.BLIND_PATCH, Refusal.CHANGED, Refusal.SIBLING_WROTE)
            return
        if view[0] != cur:
            assert verdict is not None and verdict[0] in (Refusal.CHANGED, Refusal.SIBLING_WROTE)
            return
        if not view[1]:
            assert verdict is not None and verdict[0] in (Refusal.PARTIAL, Refusal.SIBLING_WROTE)
            return

        # Matching complete view: every modeled write makes a fresh version, so a sibling write
        # after our read already failed the version check above. This read is current: allowed.
        assert verdict is None, verdict
        new_v = self._fresh_ver()
        self.disk[path] = new_v
        self.ledger.wrote(task, path, new_v)
        self.views[(task, path)] = (new_v, True, False)
        self.last_writer[path] = task

    @rule(task=tasks, path=paths)
    def patch_file(self, task: str, path: str) -> None:
        cur = self.disk[path]
        new_v = self._fresh_ver()
        self.disk[path] = new_v
        prev = self.views.get((task, path))
        had_full = prev is not None and prev[1] and prev[0] == cur and not prev[2]
        self.last_writer[path] = task
        if had_full:
            self.ledger.wrote(task, path, new_v)
            self.views[(task, path)] = (new_v, True, False)
        else:
            self.ledger.note_blind_patch(task, path, new_v)
            self.views[(task, path)] = (new_v, False, True)

    @rule(task=tasks, path=paths)
    def invalidate_view(self, task: str, path: str) -> None:
        self.ledger.invalidate(task, path)
        self.views.pop((task, path), None)

    @rule(task=tasks)
    def forget(self, task: str) -> None:
        self.ledger.forget_task(task)
        for key in [k for k in self.views if k[0] == task]:
            self.views.pop(key, None)
        for p in [p for p, w in self.last_writer.items() if w == task]:
            self.last_writer.pop(p, None)

    @invariant()
    def locks_never_leak(self) -> None:
        assert not self.ledger._path_locks
        assert not self.ledger._path_lock_users


TestFileLedgerMachine = FileLedgerStateMachine.TestCase
TestFileLedgerMachine.settings = settings(max_examples=40, stateful_step_count=25)


def test_ledger_machine_rereading_after_a_sibling_write_restores_authority():
    """Pinned machine run: a sibling write voids our view, and a complete reread after it makes the read
    current again, so the next whole-file write is allowed (the derandomized examples need not draw this)."""
    machine = FileLedgerStateMachine()
    machine.read("t1", "/w/a.py", True)
    machine.read("t2", "/w/a.py", True)
    machine.write_whole("t1", "/w/a.py")
    machine.write_whole("t2", "/w/a.py")  # sibling wrote after t2's read: refused
    assert machine.last_writer["/w/a.py"] == "t1"
    machine.read("t2", "/w/a.py", True)
    machine.write_whole("t2", "/w/a.py")  # reread after the sibling write: allowed
    assert machine.last_writer["/w/a.py"] == "t2"
    machine.locks_never_leak()


def test_pure_ledger_decisions_need_no_disk_and_no_clock():
    ledger = FileLedger()
    v1, v2, v3 = Version("v1"), Version("v2"), Version("v3")

    v = ledger.decide("a", "/f", v1, whole_file=True)
    assert v is not None and v[0] is Refusal.UNSEEN
    assert ledger.decide("a", "/f", v1, whole_file=False) is None

    ledger.saw("a", "/f", v1, complete=False)
    v = ledger.decide("a", "/f", v1, whole_file=True)
    assert v is not None and v[0] is Refusal.PARTIAL
    v_partial = ledger.decide("a", "/f", v1, whole_file=False)
    assert v_partial is not None and v_partial[0] is Refusal.PARTIAL

    ledger.saw("a", "/f", v1, complete=True)
    assert ledger.decide("a", "/f", v1, whole_file=True) is None
    v = ledger.decide("a", "/f", v2, whole_file=True)
    assert v is not None and v[0] is Refusal.CHANGED

    # Partial reread of unchanged version preserves full baseline.
    ledger.saw("a", "/f", v1, complete=False)
    assert ledger.decide("a", "/f", v1, whole_file=True) is None

    # Sibling write flags agent "a" even if version matches or changes.
    ledger.wrote("b", "/f", v2)
    v = ledger.decide("a", "/f", v2, whole_file=True)
    assert v is not None and v[0] is Refusal.SIBLING_WROTE

    # Blind patch never grants whole-file overwrite authority.
    ledger.note_blind_patch("c", "/f", v3)
    v = ledger.decide("c", "/f", v3, whole_file=True)
    assert v is not None and v[0] is Refusal.BLIND_PATCH

    # Unknown version (non-host backend) allows overwrite after full read.
    ledger.saw("d", "/remote/f", UNKNOWN, complete=True)
    assert ledger.decide("d", "/remote/f", UNKNOWN, whole_file=True) is None


def test_ledger_locks_are_per_path_and_scope_isolated():
    ledger = FileLedger()
    entered = threading.Event()
    release = threading.Event()
    in_flight = 0
    max_in_flight = 0
    guard = threading.Lock()

    def hold(path: str, scope: str):
        nonlocal in_flight, max_in_flight
        with ledger.lock(path, scope=scope):
            with guard:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
                entered.set()
            assert release.wait(5)
            with guard:
                in_flight -= 1

    # Same path, same scope serializes.
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(hold, "/shared", "s1")
        assert entered.wait(5)
        order = []

        from tests.waiting import wait_until

        waiter_started = threading.Event()

        def waiter():
            waiter_started.set()
            with ledger.lock("/shared", scope="s1"):
                order.append("second")

        f2 = pool.submit(waiter)
        assert waiter_started.wait(5)
        wait_until(lambda: ledger._path_lock_users.get(("s1", "/shared"), 0) == 2, timeout=5)
        assert order == []
        release.set()
        f1.result(timeout=5)
        f2.result(timeout=5)
        assert order == ["second"]

    # Different paths or different hosted scopes run concurrently.
    barrier = threading.Barrier(2, timeout=5)

    def parallel(path: str, scope: str):
        with ledger.lock(path, scope=scope):
            barrier.wait()

    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(parallel, "/same", "scope-a")
        b = pool.submit(parallel, "/same", "scope-b")
        a.result(timeout=5)
        b.result(timeout=5)

    assert not ledger._path_locks
    assert not ledger._path_lock_users


def test_forget_task_clears_writer_claims_and_known_reads():
    ledger = FileLedger()
    now = time.time() - 1.0
    ledger.saw("t1", "/x", Version("v1"), complete=True, scope="s1")
    ledger.wrote("t1", "/x", Version("v2"), scope="s1")
    ledger.saw("t2", "/x", Version("v1"), complete=True, scope="s1")

    assert ledger.known_reads("t1", scope="s1") == ["/x"]
    assert ledger.writes_since("t2", now, ["/x"], scope="s1") == {"t1": ["/x"]}

    ledger.forget_task("t1", scope="s1")
    assert ledger.known_reads("t1", scope="s1") == []
    # Finished task is no longer a concurrent sibling writer.
    verdict = ledger.decide("t2", "/x", Version("v1"), whole_file=True, scope="s1")
    assert verdict is None

    # Task cleanup (clear_file_ops_cache) runs outside any hosted scope and calls forget_task with no
    # scope: that must still drop the task's hosted views and writer claims in every scope.
    ledger.saw("t3", "/y", Version("v1"), complete=True, scope="s2")
    ledger.wrote("t3", "/x", Version("v3"), scope="s1")
    ledger.saw("t2", "/x", Version("v3"), complete=True, scope="s1")
    assert ledger.known_reads("t3", scope="s1") == ["/x"] and ledger.known_reads("t3", scope="s2") == ["/y"]
    ledger.forget_task("t3")
    assert ledger.known_reads("t3", scope="s1") == [] and ledger.known_reads("t3", scope="s2") == []
    assert ledger.writes_since("t2", now, ["/x"], scope="s1") == {}


def test_end_to_end_staleness_and_full_baseline_lifecycle(tmp_path, monkeypatch):
    _bind_local(monkeypatch, tmp_path)
    target = tmp_path / "app.py"
    target.write_text("a = 1\nb = 2\nc = 3\n", encoding="utf-8")

    # Existing unread file: write_file refuses untouched.
    r0 = _j(write_file_tool(str(target), "a = 99\n", task_id="t1"))
    assert r0.get("error") and target.read_text() == "a = 1\nb = 2\nc = 3\n"

    # Partial read: write_file still refuses; patch succeeds and does not grant full baseline.
    r_part = _j(read_file_tool(str(target), offset=1, limit=1, task_id="t1"))
    assert not r_part.get("error")
    r_refuse = _j(write_file_tool(str(target), "overwrite\n", task_id="t1"))
    assert r_refuse.get("error") and "partial" in r_refuse["error"].lower()

    # Full read grants baseline; partial reread keeps it; own write/patch keep it.
    assert not _j(read_file_tool(str(target), task_id="t1")).get("error")
    assert not _j(read_file_tool(str(target), offset=1, limit=1, task_id="t1")).get("error")
    assert not _j(write_file_tool(str(target), "a = 2\nb = 2\nc = 3\n", task_id="t1")).get("error")
    assert not _j(patch_tool(path=str(target), old_string="b = 2", new_string="b = 20", task_id="t1")).get("error")
    assert not _j(write_file_tool(str(target), "a = 2\nb = 20\nc = 30\n", task_id="t1")).get("error")

    # External edit (even preserving mtime) blocks write_file and warns on patch.
    st_before = target.stat()
    target.write_text("a = 2\nb = 20\nc = 99\n", encoding="utf-8")
    os.utime(target, ns=(st_before.st_atime_ns, st_before.st_mtime_ns))

    r_stale = _j(write_file_tool(str(target), "a = 0\n", task_id="t1"))
    assert r_stale.get("stale_write_blocked") is True and "modified since" in r_stale["error"], r_stale
    assert target.read_text() == "a = 2\nb = 20\nc = 99\n"
    # patch still applies (keeping the external edit) and says the read went stale.
    r_warn = _j(patch_tool(path=str(target), old_string="a = 2", new_string="a = 3", task_id="t1"))
    assert not r_warn.get("error") and "modified since" in r_warn.get("_warning", ""), r_warn
    assert target.read_text() == "a = 3\nb = 20\nc = 99\n"

    # Sibling task writing voids t1's baseline.
    assert not _j(read_file_tool(str(target), task_id="t1")).get("error")
    assert not _j(read_file_tool(str(target), task_id="t2")).get("error")
    assert not _j(write_file_tool(str(target), "from t2\n", task_id="t2")).get("error")
    r_sib = _j(write_file_tool(str(target), "from t1\n", task_id="t1"))
    assert r_sib.get("error")
    assert target.read_text() == "from t2\n"


def test_paged_read_baseline_survives_compaction_and_partial_read_does_not_refresh(tmp_path, monkeypatch):
    _bind_local(monkeypatch, tmp_path)
    target = tmp_path / "big.txt"
    lines = [f"line-{i}\n" for i in range(1, 2006)]
    target.write_text("".join(lines), encoding="utf-8")

    # Incomplete paging (only first page) cannot overwrite.
    assert not _j(read_file_tool(str(target), offset=1, limit=2000, task_id="tp")).get("error")
    assert _j(write_file_tool(str(target), "nope\n", task_id="tp")).get("error")

    # Reading the remaining page completes the baseline, surviving reset_file_dedup (compaction).
    assert not _j(read_file_tool(str(target), offset=2001, limit=2000, task_id="tp")).get("error")
    file_tools_read_tracking.reset_file_dedup("tp")
    assert not _j(write_file_tool(str(target), "replaced\n", task_id="tp")).get("error")
    assert target.read_text() == "replaced\n"

    # External edit followed by partial read must NOT refresh the baseline.
    target.write_text("x1\nx2\nx3\n", encoding="utf-8")
    assert not _j(read_file_tool(str(target), offset=1, limit=1, task_id="tp")).get("error")
    assert _j(write_file_tool(str(target), "stale\n", task_id="tp")).get("error")


def test_compaction_keeps_the_record_of_a_file_changed_before_it(tmp_path, monkeypatch):
    """Compaction must not hide an earlier outside edit, nor flag files and tasks it did not touch."""
    _bind_local(monkeypatch, tmp_path)
    changed, same = tmp_path / "changed.py", tmp_path / "same.py"
    for f in (changed, same):
        f.write_text("base = 30\nclient = 0\n", encoding="utf-8")
        assert not _j(read_file_tool(str(f), task_id="tc")).get("error")
    changed.write_text("base = 45\nclient = 0\n", encoding="utf-8")
    file_tools_read_tracking.reset_file_dedup("tc")

    # The parent's "subagent modified files you read" note is built from these reads.
    assert str(changed) in file_state.known_reads("tc")
    refused = _j(write_file_tool(str(changed), "lost\n", task_id="tc"))
    assert refused.get("stale_write_blocked") is True and "modified since" in refused["error"], refused
    warned = _j(patch_tool(path=str(changed), old_string="client = 0", new_string="client = 60", task_id="tc"))
    assert not warned.get("error") and "modified since" in warned.get("_warning", ""), warned
    assert changed.read_text() == "base = 45\nclient = 60\n"

    # Said once; the unchanged file and a task that never read the file stay silent.
    again = _j(patch_tool(path=str(changed), old_string="client = 60", new_string="client = 90", task_id="tc"))
    assert not again.get("error") and "_warning" not in again, again
    assert "_warning" not in _j(patch_tool(path=str(same), old_string="client = 0", new_string="client = 60", task_id="tc"))
    changed.write_text("base = 50\n", encoding="utf-8")
    assert "modified since" not in _j(patch_tool(path=str(changed), old_string="base = 50", new_string="base = 51", task_id="tn")).get("_warning", "")


def test_blind_patch_and_v4a_multi_file_baseline_rules(tmp_path, monkeypatch):
    _bind_local(monkeypatch, tmp_path)
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    a.write_text("alpha\n", encoding="utf-8")
    b.write_text("beta\n", encoding="utf-8")

    # Blind patch (never read): succeeds, but never grants write_file baseline.
    assert not _j(patch_tool(path=str(a), old_string="alpha", new_string="ALPHA", task_id="tb")).get("error")
    assert _j(write_file_tool(str(a), "overwrite\n", task_id="tb")).get("error")

    # Full read of both files then V4A patch keeps baselines for both.
    assert not _j(read_file_tool(str(a), task_id="tv")).get("error")
    assert not _j(read_file_tool(str(b), task_id="tv")).get("error")
    v4a = (
        "*** Begin Patch\n"
        f"*** Update File: {a}\n@@\n-ALPHA\n+alpha2\n"
        f"*** Update File: {b}\n@@\n-beta\n+beta2\n"
        "*** End Patch"
    )
    assert not _j(patch_tool(patch=v4a, task_id="tv")).get("error")
    assert not _j(write_file_tool(str(a), "alpha3\n", task_id="tv")).get("error")
    assert not _j(write_file_tool(str(b), "beta3\n", task_id="tv")).get("error")


def test_kill_switch_and_failed_write_invalidation(tmp_path, monkeypatch):
    _bind_local(monkeypatch, tmp_path)
    target = tmp_path / "cfg.json"
    target.write_text('{"ok": true}\n', encoding="utf-8")

    # Failed write (syntax gate refusal) invalidates view rather than refreshing it.
    assert not _j(read_file_tool(str(target), task_id="tf")).get("error")
    bad = _j(write_file_tool(str(target), '{"broken": ', task_id="tf"))
    assert bad.get("error")
    # Subsequent write without rereading is refused because the failed write invalidated the view.
    retry = _j(write_file_tool(str(target), '{"ok": false}\n', task_id="tf"))
    assert retry.get("error")

    # Kill switch disables staleness refusals without breaking writes.
    monkeypatch.setenv("HERMES_DISABLE_FILE_STATE_GUARD", "1")
    ok = _j(write_file_tool(str(target), '{"ok": false}\n', task_id="tf"))
    assert not ok.get("error")
    assert json.loads(target.read_text()) == {"ok": False}


def test_non_host_backend_overwrites_same_path_without_controller_stat(tmp_path, monkeypatch):
    _bind_local(monkeypatch, tmp_path)

    class RemoteLocalEnv(LocalEnvironment):
        uses_host_filesystem = False

    target = tmp_path / "remote.py"
    target.write_text("v = 1\n", encoding="utf-8")
    ops = ShellFileOperations(RemoteLocalEnv(cwd=str(tmp_path)), cwd=str(tmp_path))
    monkeypatch.setattr(file_tools, "_get_file_ops", lambda task_id="default": ops)

    assert not _j(read_file_tool(str(target), task_id="tr")).get("error")
    res = _j(write_file_tool(str(target), "v = 2\n", task_id="tr"))
    assert not res.get("error"), res
    assert target.read_text() == "v = 2\n"


def test_relative_path_uses_recorded_session_cwd_and_clear_releases_state(tmp_path, monkeypatch):
    from tools.terminal_tool import clear_session_cwd, record_session_cwd

    _bind_local(monkeypatch, tmp_path)
    sub = tmp_path / "sub"
    sub.mkdir()
    target = sub / "note.txt"
    target.write_text("hello\n", encoding="utf-8")

    record_session_cwd("tcwd", str(sub))
    try:
        assert not _j(read_file_tool("note.txt", task_id="tcwd")).get("error")
        assert not _j(write_file_tool("note.txt", "world\n", task_id="tcwd")).get("error")
        assert target.read_text() == "world\n"
    finally:
        clear_session_cwd("tcwd")

    clear_file_ops_cache("tcwd")
    assert file_state.known_reads("tcwd") == []


class TestFileVersionSourceConsistency:
    """_file_version must stay computable and comparable with _file_metadata.

    Regression: on Windows os.stat() and os.fstat() report st_ctime_ns from
    different sources, so an fstat-vs-stat compare returned None for every
    file -- full reads were stamped partial and write_file was refused.
    """

    def test_version_round_trips_against_file_metadata(self, tmp_path):
        from tests.waiting import wait_until

        staged = tmp_path / "staged.txt"
        staged.write_text("some content\n", encoding="utf-8", newline="\n")
        probe = tmp_path / "probe.txt"

        def file_clock_moved() -> bool:
            probe.write_bytes(b"x")
            return probe.stat().st_mtime_ns > staged.stat().st_mtime_ns

        # A fresh file's Windows timestamps coincide; a rename at a later file time splits them.
        wait_until(file_clock_moved, timeout=5)
        path = staged.rename(tmp_path / "snapshot.txt")
        version = file_tools_read_tracking._file_version(str(path))
        assert version is not None, "file version must be computable"
        assert version[:-1] == file_tools_read_tracking._file_metadata(str(path)), (
            "version metadata must compare equal to _file_metadata() output"
        )
        assert file_state._host_version_for_compat(str(path)) == file_state.version_from_snapshot(version)


def _stat_record(**overrides) -> SimpleNamespace:
    fields = {"st_dev": 7, "st_ino": 42, "st_size": 13, "st_mtime_ns": 1_000, "st_ctime_ns": 2_000}
    return SimpleNamespace(**{**fields, **overrides})


class TestCoherentSnapshot:
    """A version must describe one coherent metadata + content observation (review of #169658).

    Pure stat records, no files: the ctime-source exception and ordinary metadata agreement
    stay explicitly paired on every CI host.
    """

    DIGEST = b"\x01" * 32

    def test_stable_descriptor_and_path_yield_path_metadata(self):
        rec = _stat_record()
        assert file_state.coherent_snapshot(rec, rec, rec, self.DIGEST) == (7, 42, 13, 1_000, 2_000, self.DIGEST)

    def test_ctime_only_source_difference_is_accepted_with_path_ctime(self):
        fd_rec = _stat_record()
        path_rec = _stat_record(st_ctime_ns=9_999)
        snapshot = file_state.coherent_snapshot(fd_rec, fd_rec, path_rec, self.DIGEST)
        assert snapshot == (7, 42, 13, 1_000, 9_999, self.DIGEST)

    @pytest.mark.parametrize(
        "path_override",
        [{"st_size": 14}, {"st_mtime_ns": 1_001}, {"st_ino": 43}, {"st_dev": 8}],
        ids=["size", "mtime", "inode", "device"],
    )
    def test_path_metadata_disagreeing_with_the_hashed_descriptor_yields_no_version(self, path_override):
        fd_rec = _stat_record()
        assert file_state.coherent_snapshot(fd_rec, fd_rec, _stat_record(**path_override), self.DIGEST) is None

    @pytest.mark.parametrize("field", ["st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns"])
    def test_descriptor_change_during_the_digest_yields_no_version(self, field):
        before = _stat_record()
        after = _stat_record(**{field: getattr(before, field) + 1})
        assert file_state.coherent_snapshot(before, after, before, self.DIGEST) is None

    @pytest.mark.parametrize("field", ["st_size", "st_mtime_ns"])
    @pytest.mark.parametrize("helper", ["tracking", "compat"])
    def test_both_helpers_refuse_path_metadata_that_disagrees_with_the_hash(self, tmp_path, monkeypatch, field, helper):
        target = tmp_path / "f.txt"
        target.write_text("content\n", encoding="utf-8")
        real_stat = os.stat

        def skewed_stat(path, *args, **kwargs):
            st_real = real_stat(path, *args, **kwargs)
            if os.fspath(path) != str(target):
                return st_real
            names = ("st_mode", "st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
            rec = {name: getattr(st_real, name) for name in names}
            rec[field] += 1
            return SimpleNamespace(**rec)

        monkeypatch.setattr(os, "stat", skewed_stat)
        if helper == "tracking":
            assert file_tools_read_tracking._file_version(str(target)) is None
        else:
            assert file_state._host_version_for_compat(str(target)) is None


def test_module_level_compat_wrappers_for_child_run_consumers(tmp_path):
    target = tmp_path / "shared.py"
    target.write_text("v = 1\n", encoding="utf-8")
    t0 = time.time() - 1.0

    with file_state.lock_path(target):
        file_state.record_read("parent", target)
        assert file_state.check_stale("parent", target) is None
        assert str(target) in file_state.known_reads("parent")

        target.write_text("v = 2\n", encoding="utf-8")
        file_state.note_write("child", target)
        assert file_state.check_stale("parent", target) is not None
        assert "child" in file_state.writes_since("parent", t0, [target])


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("on_host", [False, True])
def test_document_read_fingerprints_only_a_host_file(tmp_path, monkeypatch, on_host):
    """A document read through a sandbox must not open or fingerprint the file this host has at the same path."""
    _bind_local(monkeypatch, tmp_path)
    if not on_host:
        monkeypatch.setenv("TERMINAL_ENV", "docker")
    raw = json.dumps({"cells": [{"cell_type": "markdown", "metadata": {}, "source": ["served text"]}],
                      "metadata": {}, "nbformat": 4, "nbformat_minor": 5}).encode()
    doc = tmp_path / "doc.ipynb"
    doc.write_bytes(raw)

    class Ops:
        env = SimpleNamespace(uses_host_filesystem=on_host)

        def read_file_bytes(self, path, max_bytes=None):
            return ReadResult(base64_content=base64.b64encode(raw).decode(), file_size=len(raw))

    monkeypatch.setattr(file_tools, "_get_file_ops", lambda task_id="default": Ops())
    opened = []
    real_open = os.open

    def recording_open(path, *args, **kwargs):
        opened.append(str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", recording_open)
    task = f"doc-read-{on_host}"
    out = json.loads(read_file_tool(str(doc), task_id=task))

    assert "served text" in out["content"], out
    assert (str(doc) in opened) is on_host
    # Only a host fingerprint can disagree with another version of the file.
    verdict = file_state.get_ledger().decide(task, str(doc), Version("other"), whole_file=True)
    assert (verdict is not None) is on_host
