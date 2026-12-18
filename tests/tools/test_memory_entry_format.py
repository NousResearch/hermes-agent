"""Every memory write stores exactly what the next read gives back.

Real ``memory_tool`` / ``MemoryStore`` calls against a temp memories dir. An entry's text
is its mute key, so text that reads back differently (CRLF folded to LF, a line holding only
'§' splitting it in two) used to move a mute onto a key no reread ever produces: the new
chat saw the muted fact, and removing the muted entry left half of it behind.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.learning_graph import memory_fingerprint
from tools.memory_tool import MemoryStore, memory_tool
from tools.memory_tool_store import ENTRY_DELIMITER

SPLITS = ["cat\r\n§\r\npet", "cat\n§\npet", "cat\r§\rpet", "cat\n§"]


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


def _writers(store: MemoryStore, text: str):
    """Each surface that can put *text* into the muted 'dog' entry's slot."""
    batch = lambda *ops: json.loads(memory_tool(operations=list(ops), store=store))
    return {
        "patch": lambda: store.patch("memory", "dog", text),
        "replace": lambda: store.replace("memory", "dog", text),
        "add": lambda: store.add("memory", text),
        "batch_patch": lambda: batch({"action": "patch", "old_text": "dog", "content": text}),
        "batch_add": lambda: batch({"action": "add", "content": text}),
        # Journey edit / any closure handed to the store's locked writer
        "closure": lambda: store._mutate("memory", lambda es, _lim: ([text if e == "dog" else e for e in es], "ok")),
    }


@pytest.mark.parametrize("writer", list(_writers(MemoryStore(), "").keys()))
@pytest.mark.parametrize("text", SPLITS)
def test_split_text_is_refused_whole_and_the_mute_holds(mem_dir, writer, text):
    store = _seed(mem_dir, "keep me", "dog", muted=("dog",))
    raw_before = (mem_dir / "MEMORY.md").read_bytes()
    ledger_before = (mem_dir / "muted.json").read_bytes()

    result = _writers(store, text)[writer]()

    assert result["success"] is False, result
    assert "§" in result["error"] and "pet" not in result["error"]
    assert (mem_dir / "MEMORY.md").read_bytes() == raw_before
    assert (mem_dir / "muted.json").read_bytes() == ledger_before
    assert "cat" not in _snapshot() and "pet" not in _snapshot()
    # The muted entry is still one entry: removing it leaves nothing of it behind.
    assert store.remove("memory", "dog")["success"] is True
    assert (mem_dir / "MEMORY.md").read_text(encoding="utf-8") == "keep me"
    assert "pet" not in _snapshot()


@pytest.mark.parametrize("text", ["cat\r\npet", "cat\rpet", "cat\npet  \r\n"])
def test_crlf_rewrite_of_a_muted_entry_stays_muted_after_reread(mem_dir, text):
    store = _seed(mem_dir, "keep me", "dog", muted=("dog",))

    result = store.patch("memory", "dog", text)

    assert result["success"] is True, result
    assert result["patched_entry_after"] == "[muted entry: hidden from the agent]"
    assert (mem_dir / "MEMORY.md").read_bytes() == b"keep me\n\xc2\xa7\ncat\npet"
    snapshot = _snapshot()
    assert "keep me" in snapshot and "cat" not in snapshot and "pet" not in snapshot
    # A second rewrite still finds the moved mute: the key is the text a reread yields.
    assert store.patch("memory", "pet", "bird")["patched_entry_after"] == "[muted entry: hidden from the agent]"
    assert "bird" not in _snapshot()
