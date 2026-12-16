"""A muted memory stays muted through every rewrite, and only that memory does.

Real ``memory_tool`` calls and real separate processes against a temp memories dir: the mute
follows each entry through a batch op by op, moves atomically with the file write, and a
reader in another process never sees a half-moved state.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import threading
from tests.waiting import wait_until
from pathlib import Path

import pytest

from agent.learning_graph import memory_fingerprint
from tools.memory_tool import MemoryStore, memory_tool
from tools.memory_tool_store import ENTRY_DELIMITER

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture()
def mem_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("tools.memory_tool.get_memory_dir", lambda: tmp_path)
    return tmp_path


def _seed(mem_dir: Path, *entries: str, muted: tuple[str, ...] = ()) -> MemoryStore:
    (mem_dir / "MEMORY.md").write_text(ENTRY_DELIMITER.join(entries), encoding="utf-8")
    store = MemoryStore()
    for entry in muted:
        store.set_muted("memory", memory_fingerprint(entry), True)
    store.load_from_disk()
    return store


def _snapshot() -> str:
    fresh = MemoryStore()
    fresh.load_from_disk()  # what a NEW chat's system prompt is built from
    return fresh.format_for_system_prompt("memory") or ""


def _batch(store: MemoryStore, *ops: dict) -> dict:
    return json.loads(memory_tool(operations=list(ops), store=store))


def _ledger(mem_dir: Path) -> list[str]:
    path = mem_dir / "muted.json"
    return json.loads(path.read_text(encoding="utf-8")).get("memory", []) if path.exists() else []


@pytest.mark.parametrize("ops, hidden, visible", [
    # patch + add: the length changes, the patched entry is still the one the user muted
    ([{"action": "patch", "old_text": "dog", "content": "cat"},
      {"action": "add", "content": "plays go"}],
     ["walks the cat"], ["likes tea", "plays chess", "plays go"]),
    # an earlier remove shifts every position: the mute must not land on whatever slid into it
    ([{"action": "remove", "old_text": "walks the dog"},
      {"action": "patch", "old_text": "chess", "content": "go"},
      {"action": "add", "content": "reads novels"}],
     ["walks the dog"], ["likes tea", "plays go", "reads novels"]),
    # chained rewrites of the same entry, mixed with a remove before it
    ([{"action": "remove", "old_text": "likes tea"},
      {"action": "patch", "old_text": "dog", "content": "cat"},
      {"action": "patch", "old_text": "cat", "content": "ferret"}],
     ["walks the ferret"], ["plays chess"]),
])
def test_batch_mute_follows_the_rewritten_entry_only(mem_dir, ops, hidden, visible):
    store = _seed(mem_dir, "walks the dog", "likes tea", "plays chess", muted=("walks the dog",))
    assert _batch(store, *ops)["success"]
    snap = _snapshot()
    for text in hidden:
        assert text not in snap
    for text in visible:
        assert text in snap, (text, snap)


def test_unmute_survives_revert_and_remove_and_failed_writes_move_nothing(mem_dir, monkeypatch):
    store = _seed(mem_dir, "walks the dog", "likes tea", muted=("walks the dog",))
    # A failed batch (second op misses) and a failed file write leave the ledger exactly as it was.
    assert not _batch(store, {"action": "patch", "old_text": "dog", "content": "cat"},
                      {"action": "remove", "old_text": "no such entry"})["success"]
    with monkeypatch.context() as m:
        m.setattr(MemoryStore, "_write_file", staticmethod(lambda *a: (_ for _ in ()).throw(RuntimeError("disk"))))
        with pytest.raises(RuntimeError):
            store.patch("memory", "dog", "cat")
    assert _ledger(mem_dir) == [memory_fingerprint("walks the dog")]

    assert store.patch("memory", "dog", "cat")["success"]
    assert _ledger(mem_dir) == [memory_fingerprint("walks the cat")]  # moved, not copied
    store.set_muted("memory", memory_fingerprint("walks the cat"), False)  # the user unmutes it
    assert store.patch("memory", "cat", "dog")["success"]  # reverting must not re-mute it
    assert "walks the dog" in _snapshot()
    assert _batch(store, {"action": "remove", "old_text": "walks the dog"})["success"]
    assert _batch(store, {"action": "add", "content": "walks the dog"})["success"]
    assert "walks the dog" in _snapshot() and _ledger(mem_dir) == []


def test_identity_unaware_closure_carries_only_an_unambiguous_in_place_edit(mem_dir):
    """Journey edits go through ``_mutate`` with a closure that reports no identity."""
    store = _seed(mem_dir, "walks the dog", "likes tea", "plays chess", muted=("walks the dog",))
    assert store._mutate("memory", lambda e, _l: (["walks the cat", *e[1:]], "ok"))["success"]
    # same length, every position shifted: no guess, the mute stays on the gone text
    assert store._mutate("memory", lambda e, _l: ([*e[1:], "reads novels"], "ok"))["success"]
    snap = _snapshot()
    assert "walks the cat" not in snap and "likes tea" in snap and "reads novels" in snap


_CHILD = textwrap.dedent("""
    import sys
    from tests.waiting import wait_until
    from pathlib import Path
    import tools.memory_tool_store as mts
    from tools import memory_tool
    mem, op = Path(sys.argv[1]), sys.argv[2]
    memory_tool.get_memory_dir = lambda: mem
    real = mts.atomic_write_text
    def paused(path, *a, **k):
        if Path(path).name == "muted.json" and not (mem / "paused").exists():
            (mem / "paused").write_text("1")
            wait_until((mem / "go").exists, timeout=60, what="parent released write")
        return real(path, *a, **k)
    mts.atomic_write_text = paused
    store = mts.MemoryStore()
    if op == "rewrite":
        assert store.patch("memory", "dog", "cat")["success"]
    else:
        from agent.learning_graph import memory_fingerprint
        store.set_muted("memory", memory_fingerprint("walks the dog"), True)
""")


@pytest.mark.parametrize("child_op", ["rewrite", "mute"])
def test_other_process_never_sees_the_rewrite_unmuted_while_a_mute_update_is_paused(mem_dir, child_op):
    """rewrite: another process rewrites a muted entry and stalls mid mute-transfer while this one
    builds a new chat. mute: Journey mutes an entry and stalls while this agent rewrites it."""
    store = _seed(mem_dir, "walks the dog", "likes tea",
                  muted=("walks the dog",) if child_op == "rewrite" else ())
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    child = subprocess.Popen([sys.executable, "-c", _CHILD, str(mem_dir), child_op], cwd=REPO,
                             env={**env, "PYTHONPATH": str(REPO)}, stderr=subprocess.PIPE, text=True,
                             encoding="utf-8")
    try:
        wait_until(lambda: (mem_dir / "paused").exists() or child.poll() is not None,
                   timeout=60, what="child paused or exited")
        assert child.poll() is None, child.communicate(timeout=5)[1]
        out: dict = {}
        work = (lambda: out.update(snap=_snapshot())) if child_op == "rewrite" else (
            lambda: out.update(res=store.patch("memory", "dog", "cat")))
        worker = threading.Thread(target=work, daemon=True)
        worker.start()
        worker.join(2.0)  # it either finished against a half-moved state, or waits on the lock
        (mem_dir / "go").write_text("1")
        assert child.wait(timeout=60) == 0, child.stderr.read() if child.stderr else ""
        worker.join(30)
        assert not worker.is_alive()
    finally:
        if child.poll() is None:
            child.kill()
        child.communicate(timeout=5)
    snap = out.get("snap", "") if child_op == "rewrite" else _snapshot()
    assert "walks the cat" not in snap and "walks the dog" not in snap and "likes tea" in snap
