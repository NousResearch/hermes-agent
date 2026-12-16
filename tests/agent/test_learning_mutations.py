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

def _memory_call(call_id: str, content: str, target: str = "user") -> tuple[dict, ...]:
    import json
    args = {"target": target, "operations": [{"action": "add", "content": content}]}
    return ({"id": call_id, "type": "function", "function": {"name": "memory", "arguments": json.dumps(args)}},)


def test_forget_receipt_names_what_a_memory_delete_left_in_place(home, caplog, monkeypatch):
    """LIFE-035: deleting a memory removes the entry only. The receipt links the chat whose stored,
    successful memory call saved exactly this text, the chats whose saved prompt still holds it as a
    whole line, and an external provider Hermes never contacted. It offers review-only cleanups,
    runs none of them, and never claims a global erasure."""
    from persistence.conversation.messages import NewMessage as Msg
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope

    (home / "config.yaml").write_text("memory:\n  provider: honcho\n", encoding="utf-8")
    with open_persistence(profile_scope(home=home)) as store:
        for sid in ("chat-origin", "chat-failed", "chat-prompt", "chat-prefix"):
            store.sessions.create(NewSession(sid, "cli"))
        add = store.messages.append
        add("chat-origin", Msg("user", "remember this: user profile note"))
        add("chat-origin", Msg("assistant", "", tool_calls=_memory_call("c1", "user profile note")))
        add("chat-origin", Msg("tool", '{"success": true, "duplicate_adds": []}', tool_name="memory", tool_call_id="c1"))
        # A queued proposal and a save to the other file are not the source of this entry.
        for sid, target, result in [("chat-staged", "user", '{"success": true, "staged": true}'),
                                    ("chat-other", "memory", '{"success": true}')]:
            store.sessions.create(NewSession(sid, "cli"))
            add(sid, Msg("assistant", "", tool_calls=_memory_call(sid, "user profile note", target)))
            add(sid, Msg("tool", result, tool_name="memory", tool_call_id=sid))
        # Same words, but the save was refused: not an origin.
        add("chat-failed", Msg("assistant", "", tool_calls=_memory_call("c2", "user profile note")))
        add("chat-failed", Msg("tool", '{"success": false, "error": "full"}', tool_name="memory", tool_call_id="c2"))
        store.sessions.update_system_prompt("chat-prompt", "header\nuser profile note\n§\nother")
        store.sessions.update_system_prompt("chat-prefix", "header\nuser profile note and more\n")  # another line

    monkeypatch.setenv("HERMES_SEARCH_SLOW_MS", "0")
    with caplog.at_level("INFO"):
        res = lm.delete_node("memory:profile:2")
    assert "user profile note" not in caplog.text

    assert res["ok"] and (home / "memories" / "USER.md").read_text(encoding="utf-8").strip() == ""
    receipt = res["receipt"]
    assert receipt["removed"] == {"file": "USER.md"}
    assert "user profile note" not in str(res)
    assert receipt["origin"] == {"status": "found", "count": 1, "sessions": ["chat-origin"]}
    assert receipt["prompts"] == {"status": "found", "count": 1, "sessions": ["chat-prompt"]}
    assert receipt["provider"] == {"name": "honcho", "status": "not_contacted"}
    assert [a["command"] for a in receipt["review"]] == ["hermes sessions refresh-prompts --session chat-prompt",
                                                         "hermes sessions browse"]
    assert "Saved in 1 chat (stored memory call): chat-origin." in res["message"]
    assert "1 saved chat prompt still holds it until refreshed: chat-prompt." in res["message"]
    assert "honcho was not asked" in res["message"]
    assert "permanent" not in res["message"].lower() and "failed" not in res["message"].lower()
    with open_persistence(profile_scope(home=home)) as store:
        assert "user profile note" in store.messages.read_transcript("chat-origin")[0].content  # history kept
        assert "user profile note" in store.sessions.get("chat-prompt").system_prompt  # suggested, never run


def _call(call_id: str, *ops: dict, target: str = "user") -> tuple[dict, ...]:
    import json
    args = {"target": target, "operations": list(ops)}
    return ({"id": call_id, "type": "function", "function": {"name": "memory", "arguments": json.dumps(args)}},)


_ADD = {"action": "add", "content": "user profile note"}
_OK = '{"success": true}'


@pytest.mark.parametrize("rows, origin", [
    # The call id is reused: an earlier turn's success answers a different call; this save failed.
    ([("assistant", _call("c1", {"action": "add", "content": "other fact"})), ("tool", _OK, "c1"),
      ("user", "again"), ("assistant", _call("c1", _ADD)),
      ("tool", '{"success": false, "error": "full"}', "c1")], "none"),
    # A later op in the same batch took the entry back out (or rewrote it).
    ([("assistant", _call("c1", _ADD, {"action": "remove", "old_text": "profile note"})),
      ("tool", '{"success": true, "removed_entries": {"2": "user profile note"}}', "c1")], "none"),
    ([("assistant", _call("c1", _ADD, {"action": "patch", "old_text": "note", "content": "memo"})),
      ("tool", '{"success": true, "patched_entries": {"2": "user profile note"}}', "c1")], "none"),
    # A later destructive op whose result does not name the entry it touched: ambiguous.
    ([("assistant", _call("c1", _ADD, {"action": "remove", "old_text": "note"})), ("tool", _OK, "c1")], "none"),
    # The add was a no-op: the entry already existed.
    ([("assistant", ({"id": "c1", "type": "function", "function": {"name": "memory", "arguments":
        '{"target": "user", "action": "add", "content": "user profile note"}'}},)),
      ("tool", '{"success": true, "message": "Entry already exists (no duplicate added)."}', "c1")], "none"),
    # A batch add the result lists as a no-op (already present), next to a real save of another entry.
    ([("assistant", _call("c1", _ADD, {"action": "add", "content": "other fact"})),
      ("tool", '{"success": true, "message": "Applied 2 operation(s).", "duplicate_adds": [1]}', "c1")], "none"),
    # A batch result from before no-op adds were listed: a duplicate looked the same as a save.
    ([("assistant", _call("c1", _ADD)), ("tool", '{"success": true, "message": "Applied 1 operation(s)."}', "c1")],
     "none"),
    # Control: the single-add shape names a real save in its message.
    ([("assistant", ({"id": "c1", "type": "function", "function": {"name": "memory", "arguments":
        '{"target": "user", "action": "add", "content": "user profile note"}'}},)),
      ("tool", '{"success": true, "message": "Entry added."}', "c1")], "found"),
    # Control: the same batch also removed a DIFFERENT entry, named by the result.
    ([("assistant", _call("c1", _ADD, {"action": "remove", "old_text": "stale"})),
      ("tool", '{"success": true, "removed_entries": {"2": "stale fact"}, "duplicate_adds": []}', "c1")], "found"),
])
def test_forget_receipt_confirms_origin_only_from_the_calls_own_kept_save(home, rows, origin):
    """An origin is the stored result answering THIS call (the next one, before the next turn) showing
    the entry was saved and still there when the call finished; anything less is no confirmed origin."""
    from persistence.conversation.messages import NewMessage as Msg
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope

    with open_persistence(profile_scope(home=home)) as store:
        store.sessions.create(NewSession("chat-a", "cli"))
        for role, body, *call_id in rows:
            if role == "assistant":
                store.messages.append("chat-a", Msg("assistant", "", tool_calls=body))
            elif role == "tool":
                store.messages.append("chat-a", Msg("tool", body, tool_name="memory", tool_call_id=call_id[0]))
            else:
                store.messages.append("chat-a", Msg(role, body))

    assert lm.delete_node("memory:profile:2")["receipt"]["origin"]["status"] == origin


def test_forget_receipt_reports_unknown_when_lookups_cannot_run(home, monkeypatch):
    """A store that cannot be read is reported as unchecked, never as "nothing found"."""
    from persistence_assembly import open_persistence, profile_scope

    with open_persistence(profile_scope(home=home)) as store:
        store.sessions.count_sessions()

    def broken(*_a, **_k):
        raise RuntimeError("store unavailable")

    monkeypatch.setattr("persistence_assembly.open_persistence_reader", broken)
    res = lm.delete_node("memory:profile:2")
    assert res["ok"] and all(res["receipt"][k]["status"] == "unknown" for k in ("chats", "origin", "prompts"))
    assert res["receipt"]["review"] == []
    assert "Could not check saved chats." in res["message"] and "Could not check saved chat prompts." in res["message"]
    assert "No matching" not in res["message"]


@pytest.mark.parametrize("index", ["missing", "present"])
def test_forget_receipt_tells_an_unsearchable_index_from_no_matches(home, index):
    """Saved messages hold the text. Without a search index a read-only lookup searches nothing, so chats
    and origin are unknown (never "none"); with the index and no matching text they are none. The prompt
    check reads stored prompts, not the index, and runs either way."""
    import sqlite3

    from persistence.conversation.messages import NewMessage as Msg
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope

    text = "user profile note" if index == "missing" else "beta note"
    with open_persistence(profile_scope(home=home)) as store:
        store.sessions.create(NewSession("chat-a", "cli"))
        store.messages.append("chat-a", Msg("user", "remember this: user profile note"))
        store.messages.append("chat-a", Msg("assistant", "", tool_calls=_memory_call("c1", "user profile note")))
        store.messages.append("chat-a", Msg("tool", '{"success": true}', tool_name="memory", tool_call_id="c1"))
        store.sessions.update_system_prompt("chat-a", f"header\n{text}\n")
    if index == "missing":
        with sqlite3.connect(home / "state.db") as conn:
            names = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger' AND sql LIKE '%messages_fts%'")]
            conn.executescript("".join(f'DROP TRIGGER "{n}";' for n in names)
                               + "DROP TABLE IF EXISTS messages_fts_trigram; DROP TABLE IF EXISTS messages_fts;")

    res = lm.delete_node("memory:profile:2" if index == "missing" else "memory:memory:1")
    receipt = res["receipt"]
    want = "unknown" if index == "missing" else "none"
    assert res["ok"] and receipt["chats"]["status"] == want and receipt["origin"]["status"] == want
    assert receipt["prompts"] == {"status": "found", "count": 1, "sessions": ["chat-a"]}
    assert ("No matching" in res["message"]) is (index == "present")
