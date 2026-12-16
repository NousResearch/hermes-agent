"""Behavior contracts for journey node edit/delete (agent.learning_mutations).

Exercises the real on-disk resolution (skills dir + MEMORY.md/USER.md chunking)
against a temp HERMES_HOME, never mocks — the id→file mapping is the whole point.
"""

from __future__ import annotations

import threading

import pytest

from agent import learning_mutations as lm
from hermes_constants import get_hermes_home

_SKILL = """---
name: my-skill
description: A test skill.
---

# My Skill

Body.
"""


@pytest.fixture
def home():
    base = get_hermes_home()
    (base / "memories").mkdir(parents=True, exist_ok=True)
    (base / "memories" / "MEMORY.md").write_text("alpha note\nline two\n§\nbeta note", encoding="utf-8")
    (base / "memories" / "USER.md").write_text("user profile note", encoding="utf-8")
    skill = base / "skills" / "my-skill"
    skill.mkdir(parents=True, exist_ok=True)
    (skill / "SKILL.md").write_text(_SKILL, encoding="utf-8")
    return base


def test_parse_node_kind():
    assert lm.parse_node_kind("memory:memory:0") == "memory"
    assert lm.parse_node_kind("memory:profile:3") == "memory"
    assert lm.parse_node_kind("debugging-hermes") == "skill"








def test_edit_memory_replaces_chunk(home):
    assert lm.edit_node("memory:profile:2", "rewritten profile")["ok"]
    assert (home / "memories" / "USER.md").read_text(encoding="utf-8").strip() == "rewritten profile"


def test_edit_memory_refuses_an_entry_over_the_memory_tools_limit(home):
    """Same char cap as the memory tool's replace: an over-limit entry reads as external drift to
    every later mutation, so the tool's own remove/replace would refuse (with a .bak) until the
    file is fixed by hand."""
    from tools.memory_tool import MemoryStore

    result = lm.edit_node("memory:profile:2", "x" * 5000)

    assert not result["ok"] and "Shorten" in result["message"]
    assert (home / "memories" / "USER.md").read_text(encoding="utf-8") == "user profile note"
    assert MemoryStore().remove("user", "user profile note")["success"]

    # The cap gates what an edit adds, never a delete: pruning is the way out of a file that is
    # already over its total (lowered memory_char_limit, well-formed hand edits).
    from tools.memory_tool import ENTRY_DELIMITER

    path = home / "memories" / "USER.md"
    path.write_text(ENTRY_DELIMITER.join(f"entry {i} " + "y" * 500 for i in range(4)), encoding="utf-8")
    assert lm.delete_node("memory:profile:2")["ok"]
    assert len(MemoryStore._read_file(path)) == 3








def test_skill_detail_returns_skill_md(home):
    d = lm.node_detail("my-skill")
    assert d["ok"] and d["kind"] == "skill"
    assert "name: my-skill" in d["content"]




def test_delete_pinned_skill_refused(home):
    from tools import skill_usage

    skill_usage.set_pinned("my-skill", True)
    res = lm.delete_node("my-skill")
    assert not res["ok"]
    assert "pinned" in res["message"]
    assert (home / "skills" / "my-skill").exists()






def test_memory_writes_match_memory_tool_format(home):
    """A journey mutation must leave the file byte-identical to what the memory
    tool itself writes — same §-join, no trailing-newline drift — so the two
    surfaces never fight over format and indices stay aligned."""
    from tools.memory_tool import ENTRY_DELIMITER, MemoryStore

    assert lm.edit_node("memory:memory:0", "alpha rewritten")["ok"]
    path = home / "memories" / "MEMORY.md"
    entries = MemoryStore._read_file(path)

    assert entries == ["alpha rewritten", "beta note"]
    assert path.read_text(encoding="utf-8") == ENTRY_DELIMITER.join(entries)

    # A Notepad BOM must not make the first card's id permanently "stale": the graph and the
    # store must parse the file the same way.
    path.write_text("alpha note\n§\nbeta note", encoding="utf-8-sig")
    from agent.learning_graph import build_learning_graph

    first = next(n for n in build_learning_graph()["nodes"] if n["kind"] == "memory")
    assert first["label"] == "alpha note"  # the BOM is not part of the card's title
    assert lm.edit_node(first["id"], "alpha sans bom")["ok"]
    assert MemoryStore._read_file(path) == ["alpha sans bom", "beta note"]


# ── Locking / drift (issue #119668) ─────────────────────────────────────────
# A Journey mutation shares MEMORY.md with the live agent's memory tool, so it must
# take the same lock, re-read under it and honour the drift guard — otherwise a
# memory the agent stored in the meantime is rewritten away from a stale snapshot.


def _race_memory_tool_add(monkeypatch, content: str) -> threading.Thread:
    """Start a lock-respecting ``memory_tool`` writer that appends *content* the
    moment the Journey mutation resolves its node id (the read half of its
    read-modify-write), then give it a moment to land. Under a correct lock the
    writer blocks until the mutation has written; without one it interleaves and
    the mutation's write clobbers it."""
    from agent import learning_graph
    from tools.memory_tool import MemoryStore

    located, landed = threading.Event(), threading.Event()
    real_cards = learning_graph._memory_cards

    def _cards_then_let_writer_in():
        cards = real_cards()
        located.set()
        landed.wait(timeout=0.5)
        return cards

    def _writer():
        located.wait(timeout=5)
        MemoryStore().add("memory", content)
        landed.set()

    monkeypatch.setattr(learning_graph, "_memory_cards", _cards_then_let_writer_in)
    thread = threading.Thread(target=_writer, daemon=True)
    thread.start()
    return thread


def test_delete_memory_keeps_concurrent_memory_tool_add(home, monkeypatch):
    from tools.memory_tool import MemoryStore

    writer = _race_memory_tool_add(monkeypatch, "gamma note")
    assert lm.delete_node("memory:memory:0")["ok"]
    writer.join(timeout=5)

    assert MemoryStore._read_file(home / "memories" / "MEMORY.md") == ["beta note", "gamma note"]


def test_edit_memory_keeps_concurrent_memory_tool_add(home, monkeypatch):
    from tools.memory_tool import MemoryStore

    writer = _race_memory_tool_add(monkeypatch, "gamma note")
    assert lm.edit_node("memory:memory:0", "alpha rewritten")["ok"]
    writer.join(timeout=5)

    assert MemoryStore._read_file(home / "memories" / "MEMORY.md") == ["alpha rewritten", "beta note", "gamma note"]


def test_memory_drift_is_refused_with_backup_like_memory_tool(home):
    """Free-form text appended without § delimiters (one "entry" past the whole-store
    limit) is what the memory tool's drift guard exists for: snapshot to .bak, refuse,
    leave the file untouched. A Journey edit must not flatten it silently; a delete that
    leaves that entry in place is a prune and goes through (#133028)."""
    from tools.memory_tool_store import _drift_error

    path = home / "memories" / "MEMORY.md"
    raw = "alpha note\n§\nbeta note\n\n## Vendor Master\n" + "x" * 2300 + "\n"
    path.write_text(raw, encoding="utf-8")

    res = lm.edit_node("memory:memory:0", "alpha rewritten")

    assert not res["ok"]
    assert path.read_text(encoding="utf-8") == raw
    (backup,) = home.glob("memories/MEMORY.md.bak.*")
    assert backup.read_text(encoding="utf-8") == raw
    assert res["message"] == _drift_error(path, str(backup))["error"]

    assert lm.delete_node("memory:memory:0")["ok"]
    assert path.read_text(encoding="utf-8") == raw.strip().split("\n§\n", 1)[1]


def test_unreadable_memory_file_is_refused_unchanged(home):
    path = home / "memories" / "MEMORY.md"
    path.write_bytes(b"alpha note\n\xc3\x28\n\xc2\xa7\nbeta")

    res = lm.delete_node("memory:memory:0")

    assert not res["ok"] and "could not be read" in res["message"]
    assert path.read_bytes() == b"alpha note\n\xc3\x28\n\xc2\xa7\nbeta"


# ── Node identity: the card the user clicked, not the index it sat at ────────


def _memory_entries(home) -> list[str]:
    from tools.memory_tool import MemoryStore

    return MemoryStore._read_file(home / "memories" / "MEMORY.md")


def _write_memory_file(home, *entries):
    from tools.memory_tool import ENTRY_DELIMITER

    (home / "memories" / "MEMORY.md").write_text(ENTRY_DELIMITER.join(entries), encoding="utf-8")


def _journey_id(home, label: str) -> str:
    """The node id Journey renders for the card whose text starts with *label*."""
    from agent.learning_graph import build_learning_graph

    nodes = [n for n in build_learning_graph()["nodes"] if n["kind"] == "memory"]
    index = next(i for i, entry in enumerate(_memory_entries(home)) if entry.startswith(label))
    return nodes[index]["id"]


@pytest.mark.parametrize("op", ["edit", "delete"])
def test_mutation_targets_the_clicked_card_when_the_list_shifted_before_submit(home, op):
    """The window a displayed-index identity cannot see: an earlier entry is removed AFTER the
    graph is drawn and BEFORE the edit/delete is submitted, so by the time the mutation reads the
    file that index names somebody else's card."""
    node_id = _journey_id(home, "beta")  # what Journey showed the user
    _write_memory_file(home, "beta note", "gamma note")

    mutate = (lambda: lm.edit_node(node_id, "beta rewritten")) if op == "edit" else (lambda: lm.delete_node(node_id))
    assert mutate()["ok"]
    assert _memory_entries(home) == (["beta rewritten", "gamma note"] if op == "edit" else ["gamma note"])

    # The clicked card is gone now; its id must not fall back to whatever sits at that index.
    result = mutate()
    assert result["ok"] is False and "stale" in result["message"]


# ── Mute: out of new chats, still in history (LIFE-034) ─────────────────────


def _snapshot(target: str) -> str:
    from tools.memory_tool import MemoryStore

    store = MemoryStore()
    store.load_from_disk()  # what a NEW chat's system prompt is built from
    return store.format_for_system_prompt(target) or ""


def test_muted_memory_stays_on_record_but_leaves_new_chats_until_unmuted(home):
    """Muting is not deleting: the entry stays in USER.md and on the Journey graph (marked muted),
    a new session's frozen memory block leaves it out, and unmuting puts it back."""
    from agent.learning_graph import build_learning_graph

    (home / "memories" / "USER.md").write_text("Plays the cello on weekends\n§\nPrefers metric units",
                                               encoding="utf-8")
    node_id = next(n["id"] for n in build_learning_graph()["nodes"] if n["label"].startswith("Plays the cello"))

    result = lm.mute_node(node_id, True)
    assert result["ok"], result

    assert "Plays the cello" in (home / "memories" / "USER.md").read_text(encoding="utf-8")
    assert "Plays the cello" not in _snapshot("user")
    assert "Prefers metric units" in _snapshot("user")
    muted = {n["label"]: n["muted"] for n in build_learning_graph()["nodes"] if n.get("memorySource") == "profile"}
    assert muted == {"Plays the cello on weekends": True, "Prefers metric units": False}

    assert lm.mute_node(node_id, False)["ok"]
    assert "Plays the cello" in _snapshot("user")


def test_a_rewrite_of_a_muted_memory_stays_muted(home):
    """The agent (or the background reviewer) rewording a muted entry in place must not quietly
    bring the subject back into new chats; deleting it from Journey drops the mute with it."""
    from tools.memory_tool import MemoryStore

    node_id = _journey_id(home, "beta")
    assert lm.mute_node(node_id, True)["ok"]

    store = MemoryStore()
    store.load_from_disk()
    assert store.replace("memory", "beta note", "beta note, reworded")["success"]
    assert store.patch("memory", "reworded", "reworded twice")["success"]
    assert "beta note" not in _snapshot("memory") and "alpha note" in _snapshot("memory")

    assert lm.delete_node(_journey_id(home, "beta"))["ok"]
    _write_memory_file(home, "alpha note", "beta note, reworded twice")
    assert "beta note, reworded twice" in _snapshot("memory")


_HOLD_LOCK_THEN_REWORD = """
import sys
from tools import memory_tool
from tools.memory_tool import MemoryStore
held, target_locked = sys.argv[1], sys.argv[2] == "1"
store = MemoryStore()
store.load_from_disk()  # before holding: this load takes both file locks itself
with open(held, "a+") as fd:
    memory_tool.fcntl.flock(fd, memory_tool.fcntl.LOCK_EX)
    print("locked", flush=True)
    sys.stdin.readline()
    if target_locked:  # this process already holds MEMORY.md's lock: a writer working under it
        memory_tool.fcntl = None
    assert store.patch("memory", "beta note", "beta note, reworded")["success"]
    print("reworded", flush=True)
    sys.stdin.readline()
"""


def _blocked_on(lock_path) -> bool:
    """Whether some process waits for an flock on *lock_path* (Linux ``/proc/locks``)."""
    import os

    inode = f":{os.stat(lock_path).st_ino} "
    with open("/proc/locks", encoding="utf-8") as fh:
        return any("->" in line and inode in line for line in fh)


@pytest.mark.skipif(not __import__("os").path.exists("/proc/locks"), reason="needs Linux /proc/locks")
@pytest.mark.parametrize("held", ["USER.md.lock", "MEMORY.md.lock"])
@pytest.mark.parametrize("mute", [True, False])
def test_a_mute_racing_a_rewrite_never_reports_the_opposite_of_the_next_chat(home, held, mute):
    """Another process rewords the entry after Journey read it but before the mute is recorded,
    while it holds a memory lock the mute waits on (USER.md: a different file's lock; MEMORY.md:
    the entry's own). Whatever the mute call reports must be what a new chat then sees."""
    import os
    import subprocess
    import sys
    import time
    from pathlib import Path

    node_id = _journey_id(home, "beta")
    if not mute:
        assert lm.mute_node(node_id, True)["ok"]
    lock_path = home / "memories" / held
    lock_path.touch()
    root = Path(lm.__file__).resolve().parents[1]
    proc = subprocess.Popen(
        [sys.executable, "-c", _HOLD_LOCK_THEN_REWORD, str(lock_path), "1" if held == "MEMORY.md.lock" else "0"],
        cwd=root, env={**os.environ, "HERMES_HOME": str(home), "PYTHONPATH": str(root)},
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
    try:
        assert proc.stdout.readline().strip() == "locked"
        result: dict = {}
        worker = threading.Thread(target=lambda: result.update(lm.mute_node(node_id, mute)), daemon=True)
        worker.start()
        deadline = time.monotonic() + 10
        while worker.is_alive() and not _blocked_on(lock_path):
            assert time.monotonic() < deadline, "mute neither finished nor waited on the held lock"
            time.sleep(0.01)
        proc.stdin.write("go\n")
        proc.stdin.flush()
        assert proc.stdout.readline().strip() == "reworded"
        proc.stdin.write("release\n")
        proc.stdin.flush()
        assert proc.wait(timeout=10) == 0
        worker.join(timeout=10)
        assert not worker.is_alive()
    finally:
        proc.kill()

    shown = "beta note, reworded" in _snapshot("memory")
    if result["ok"]:
        assert shown is not mute, (result, _snapshot("memory"))
    else:
        assert "stale" in result["message"]
        assert shown is mute  # a refused mute leaves the reworded entry as it was: muted iff it was


@pytest.mark.parametrize(("configured", "shown"), [("builtin", ""), ("none", ""), ("Default", ""), ("honcho", "honcho")])
def test_journey_names_only_a_real_external_memory_provider(monkeypatch, configured, shown):
    # The built-in sentinels are not an external copy that muting cannot reach.
    from agent.learning_graph import external_memory_provider

    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"memory": {"provider": configured}})
    assert external_memory_provider() == shown
