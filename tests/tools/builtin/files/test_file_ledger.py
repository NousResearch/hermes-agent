"""Behavioral tests for FileLedger and non-host / failed-write staleness contracts."""

import json
import threading
from pathlib import Path
from unittest.mock import patch

from terminal_backends.local import LocalEnvironment
from tools.builtin.files.operations import ShellFileOperations
from tools.builtin.files.models import WriteResult
from tools.builtin.files.state import FileLedger, Refusal, UNKNOWN, Version, use_ledger
from tools.builtin.files.tool import clear_file_ops_cache
from tools.registry import registry


def _dispatch(name: str, task_id: str, **arguments) -> dict:
    raw = registry.dispatch(name, arguments, task_id=task_id)
    assert isinstance(raw, str)
    return json.loads(raw)


def test_pure_ledger_decisions_need_no_disk_and_no_clock() -> None:
    ledger = FileLedger()
    v1 = Version("1:2:10:100:100:" + "a" * 64)
    v2 = Version("1:2:10:100:100:" + "b" * 64)

    # Absent or UNKNOWN backend never refuses.
    assert ledger.decide("A", "/x.py", None, whole_file=True) is None
    assert ledger.decide("A", "/x.py", UNKNOWN, whole_file=True) is None

    # Unseen existing file refuses whole_file, allows patch.
    verdict = ledger.decide("A", "/x.py", v1, whole_file=True)
    assert verdict is not None and verdict[0] is Refusal.UNSEEN
    assert ledger.decide("A", "/x.py", v1, whole_file=False) is None

    # Full read allows overwrite at same version; narrower reread preserves complete view.
    ledger.saw("A", "/x.py", v1, complete=True)
    ledger.saw("A", "/x.py", v1, complete=False)
    assert ledger.decide("A", "/x.py", v1, whole_file=True) is None

    # Content change (even identical stat metadata) refuses both write and patch.
    changed = ledger.decide("A", "/x.py", v2, whole_file=True)
    assert changed is not None and changed[0] is Refusal.CHANGED
    changed_patch = ledger.decide("A", "/x.py", v2, whole_file=False)
    assert changed_patch is not None and changed_patch[0] is Refusal.CHANGED

    # Sibling write orders via monotonic sequence counter without sleeping.
    ledger.saw("A", "/x.py", v2, complete=True)
    ledger.wrote("B", "/x.py", v2)
    sibling = ledger.decide("A", "/x.py", v2, whole_file=True)
    assert sibling is not None and sibling[0] is Refusal.SIBLING_WROTE

    # Blind patch refuses whole_file with BLIND_PATCH, not PARTIAL.
    ledger.forget_task("B")
    ledger.note_blind_patch("C", "/y.py", v1)
    blind = ledger.decide("C", "/y.py", v1, whole_file=True)
    assert blind is not None and blind[0] is Refusal.BLIND_PATCH
    assert ledger.decide("C", "/y.py", v1, whole_file=False) is None

    # Invalidate forces a fresh read before whole-file overwrite.
    ledger.wrote("A", "/z.py", v1)
    ledger.invalidate("A", "/z.py")
    after_inv = ledger.decide("A", "/z.py", v1, whole_file=True)
    assert after_inv is not None and after_inv[0] is Refusal.UNSEEN


def test_ledger_locks_and_forget_task_isolate_hosted_scopes() -> None:
    ledger = FileLedger()
    s2_entered = threading.Event()
    release_s1 = threading.Event()

    def hold_scope_one() -> None:
        with ledger.lock("/workspace/app.py", scope="sandbox-1"):
            s2_entered.wait(timeout=2.0)
            release_s1.wait(timeout=2.0)

    t = threading.Thread(target=hold_scope_one)
    t.start()
    try:
        with ledger.lock("/workspace/app.py", scope="sandbox-2"):
            s2_entered.set()
        assert s2_entered.is_set()
    finally:
        release_s1.set()
        t.join(timeout=2.0)

    v1 = Version("1:2:3:4:5:" + "c" * 64)
    ledger.wrote("hosted-task", "/workspace/app.py", v1, scope="sandbox-1")
    assert ledger.known_reads("hosted-task", scope="sandbox-1") == ["/workspace/app.py"]
    # Cleanup running outside the hosted scope still drops hosted entries.
    ledger.forget_task("hosted-task")
    assert ledger.known_reads("hosted-task", scope="sandbox-1") == []


class _NonHostLocalEnv(LocalEnvironment):
    """Confined/remote-style backend whose paths coincide with host paths."""

    uses_host_filesystem = False


def test_non_host_backend_can_overwrite_same_path_after_full_read(tmp_path: Path) -> None:
    target = tmp_path / "shared.txt"
    target.write_text("before\n", encoding="utf-8")
    task_id = "non-host-overwrite"
    ops = ShellFileOperations(_NonHostLocalEnv(cwd=str(tmp_path)))

    with use_ledger(FileLedger()), patch("tools.builtin.files.tool._get_file_ops", return_value=ops):
        try:
            read_res = _dispatch("read_file", task_id, path=str(target))
            assert "error" not in read_res, read_res

            write_res = _dispatch("write_file", task_id, path=str(target), content="after\n")
            assert "error" not in write_res and not write_res.get("stale_write_blocked"), write_res
            assert target.read_text(encoding="utf-8") == "after\n"
        finally:
            clear_file_ops_cache(task_id)


def test_failed_write_invalidates_view_instead_of_refreshing_it(tmp_path: Path) -> None:
    target = tmp_path / "fail_write.txt"
    target.write_text("v1\n", encoding="utf-8")
    task_id = "failed-write-inv"
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)))

    with use_ledger(FileLedger()), patch("tools.builtin.files.tool._get_file_ops", return_value=ops):
        try:
            assert "error" not in _dispatch("read_file", task_id, path=str(target))
            with patch.object(ops, "write_file", return_value=WriteResult(error="disk full")):
                failed = _dispatch("write_file", task_id, path=str(target), content="v2\n")
            assert "disk full" in failed.get("error", "")

            retry = _dispatch("write_file", task_id, path=str(target), content="v2\n")
            assert retry.get("stale_write_blocked") is True, retry
            assert target.read_text(encoding="utf-8") == "v1\n"
        finally:
            clear_file_ops_cache(task_id)
