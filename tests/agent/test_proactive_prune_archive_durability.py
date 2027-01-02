"""Prune archives stay reachable (#156081 Greptile round): an uncertain store commit keeps the files the
transcript may already name, and a budget smaller than the line cap still pages every archive character."""

import json
import os
from unittest.mock import patch

import pytest

from agent.compaction.context_compressor import ContextCompressor


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    return tmp_path


def test_an_uncertain_commit_keeps_the_archives(home):
    """A worker may commit and then lose the reply: the files its stubs point at must survive."""
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER
    from persistence.conversation.messages import ConversationRequest
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_read import conversation
    from tests.fixtures.storage_seed import seed_messages, seed_session
    db = open_persistence(profile_scope(home=home), eager=True)
    try:
        seed_session(db, "s1", "cli", model="m")
        for i in range(6):
            seed_messages(db, "s1", {"role": "assistant", "content": "", "tool_calls": [
                {"id": f"c{i}", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]},
                {"role": "tool", "content": chr(65 + i) * 30_000, "tool_call_id": f"c{i}"})
        live = [{"role": "system", "content": "sys"}] + conversation(db, "s1", ConversationRequest(include_row_ids=True))
        for m in live[1:]:
            m[_DB_PERSISTED_MARKER] = True
        with patch("agent.compaction.context_compressor.get_model_context_length", return_value=1_000_000):
            c = ContextCompressor(model="m", quiet_mode=True, protect_first_n=1, protect_last_n=2)
        c.bind_session_state(db, "s1", persistence=db)
        with patch.object(c, "_rewrite_pruned_rows_in_place", side_effect=RuntimeError("reply lost")):
            out, n = c.prune_tool_results_only(live, current_tokens=100_000, cold_cache=True)
        assert (out, n) == (live, 0)
        assert any((home / "cache" / "pruned").iterdir())
    finally:
        db.close()


def test_archive_pages_fit_a_small_read_budget(home):
    from tools.builtin.files.tool import read_file_tool
    from tools.results import write_pruned_original

    body = "".join(f"<{i:06d}>" for i in range(5_000))
    _host, stub = write_pruned_original(body, "s1", "terminal", "call_1")
    seen, offset = [], 1
    with patch("tools.builtin.files.tool._get_max_read_chars", return_value=1_000):
        for _ in range(500):
            page = json.loads(read_file_tool(os.path.expanduser(stub), offset=offset, limit=1))
            seen += [line.split("|", 1)[1] for line in page["content"].split("\n") if line]
            nxt = page.get("next_offset") or (offset + 1 if page.get("truncated") else None)
            if not nxt:
                break
            offset = nxt
    assert "".join(seen) == body


@pytest.mark.parametrize("prefix", ["", "\u754c" * 6000], ids=["short", "link-past-scan-limit"])
def test_first_flush_keeps_spilled_output_reachable_after_cleanup(home, prefix):
    from pathlib import Path

    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session
    from tools.results import archive_pruned_originals, cleanup_spillover_cache, extract_persisted_path, maybe_persist_tool_result

    source = "line\n" * 22000 + "RECORDS=381"
    preview = maybe_persist_tool_result(source, "terminal", "c0", threshold=1000)
    spill = Path(extract_persisted_path(preview))
    call = {"id": "c0", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
    assistant = {"role": "assistant", "content": "", "tool_calls": [call]}
    tool = {"role": "tool", "tool_call_id": "c0", "content": prefix + preview}
    rows, written, _ = archive_pruned_originals([assistant, tool], [assistant, {**tool, "content": "[output]"}], "s1")
    # Only the post-prune rows reach the first flush. No older row holds the preview.
    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, "s1", "cli")
        seed_messages(db, "s1", *rows)
    orphan = spill.with_name("orphan.txt")
    orphan.write_text("unreferenced", encoding="utf-8")
    for path in (spill, orphan):
        os.utime(path, (1, 1))
    cleanup_spillover_cache(max_age_hours=1)
    assert not orphan.exists()
    assert spill.read_bytes() == source.encode()
    assert bool(written) == (not prefix)
