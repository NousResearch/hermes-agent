"""A compaction archives each dropped tool result exactly once, after its summary exists, and the
committed chat names every archive whatever the generated summary says.

Planning (``_plan_compaction_window``) only decides whether work can start, so it writes nothing; a
prepared pass (refused or completed) summarizes the originals and writes nothing either: the compaction
that splices its summary archives the window once.
The summary is model text and may drop a pointer, so the committed summary row lists every archive the
replaced rows named; the retention sweep then keeps those files.
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.compaction.modes import prepared as pc
from agent.compaction.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY, ContextCompressor
from agent.compaction.modes.prepared import PreparedCompaction


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    return tmp_path


def _compressor():
    with patch("agent.compaction.context_compressor.get_model_context_length", return_value=200_000):
        c = ContextCompressor(model="test/model", quiet_mode=True, protect_first_n=2, protect_last_n=4)
    c._session_id = "s1"
    return c


def _transcript(n=24, chars=12_000):
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "read them"}]
    for i in range(n):
        cid = f"call_{i}"
        msgs += [{"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {
                     "name": "read_file", "arguments": json.dumps({"path": f"f{i}.py"})}}]},
                 {"role": "tool", "tool_call_id": cid, "content": f"line {i}\n" + chr(65 + i % 26) * chars}]
    return msgs + [{"role": "assistant", "content": "all read"}, {"role": "user", "content": "now summarize"}]


def _archived(home) -> list[Path]:
    d = home / "cache" / "pruned"
    return sorted(d.iterdir()) if d.exists() else []


def _no_pointer_summary():
    """A summarizer that, like a real model may, names none of the archive paths it was shown."""
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = "## Goal\nRead the files.\n## Progress\nRead them all."
    return patch("agent.compaction.context_compressor.call_llm", return_value=response)


def test_planning_and_the_prepared_pass_write_nothing_and_the_splice_archives_each_result_once(home):
    msgs = _transcript()
    c = _compressor()
    for _ in range(3):  # every tool batch plans; none of them is admitted work
        c._plan_compaction_window(msgs)
    assert _archived(home) == []

    c.prepared_compaction = PreparedCompaction()
    c._generate_summary = lambda turns, **kw: c._with_summary_prefix("prepared")
    c.last_prompt_tokens = c.threshold_tokens - 1
    # platform / _delegate_depth / _persist_disabled: init defaults the real AIAgent always carries.
    agent = SimpleNamespace(context_compressor=c, compression_enabled=True, api_mode="chat_completions",
                            platform=None, _delegate_depth=0, _persist_disabled=False)
    with patch.object(pc._slots, "acquire", return_value=False):  # every summary slot busy: refused
        assert pc.maybe_prepare(agent, msgs, origin="tool-batch") is None
    assert _archived(home) == []

    thread = pc.maybe_prepare(agent, msgs, origin="tool-batch")
    thread.join(5.0)
    assert c.prepared_compaction._entry is not None and _archived(home) == []

    compressed = c.compress(msgs, current_tokens=c.threshold_tokens + 1)

    assert any(m.get(COMPRESSED_SUMMARY_METADATA_KEY) for m in compressed)
    bodies = [p.read_bytes() for p in _archived(home)]
    assert bodies and len(bodies) == len(set(bodies))  # no tool result was written twice


def test_the_committed_summary_names_every_archive_the_generated_text_omits_and_the_sweep_keeps_them(home):
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session
    from tools.results import cleanup_spillover_cache

    msgs = _transcript()
    c = _compressor()
    with _no_pointer_summary():
        compressed = c.compress(msgs, current_tokens=c.threshold_tokens + 1)
    files = _archived(home)
    assert files

    committed = "\n".join(str(m.get("content")) for m in compressed)
    for path in files:
        assert f"cache/pruned/{path.name}" in committed
    (summary_row,) = [m for m in compressed if m.get(COMPRESSED_SUMMARY_METADATA_KEY)]
    assert "Archived tool output" in summary_row["content"]

    db = open_persistence(profile_scope(home=home), eager=True)
    try:
        seed_session(db, "s1", "cli")
        seed_messages(db, "s1", *(m for m in compressed if m.get("role") != "system"))
    finally:
        db.close()
    old = 1_000_000_000
    for path in files:
        os.utime(path, (old, old))
    assert cleanup_spillover_cache(max_age_hours=1) == 0
    assert _archived(home) == files


def _next_batch(start, n=24, chars=12_000):
    rows = _transcript(n, chars)[2:-2]
    for row in rows:  # fresh call ids so each batch archives new files
        for call in row.get("tool_calls") or ():
            call["id"] = f"b{start}_{call['id']}"
        if row.get("tool_call_id"):
            row["tool_call_id"] = f"b{start}_{row['tool_call_id']}"
    return rows + [{"role": "assistant", "content": f"batch {start} read"}, {"role": "user", "content": f"go on {start}"}]


@pytest.mark.parametrize("stored", [True, False])
def test_a_stored_handoff_keeps_its_own_list_and_an_unstored_one_carries_it(home, stored, monkeypatch):
    """A stored handoff's archive list stays on its state.db row, so the next summary does not repeat it
    (before the fix each compaction re-listed every earlier path and the summary grew without bound). With no
    session store the old summary is the list's only copy, so its paths carry forward instead of vanishing
    (within the list's size cap, which test_pipeline_invariants_properties pins; lifted here)."""
    import tools.results
    from session_rules.turns import _DB_PERSISTED_MARKER
    from tools.results import ARCHIVE_LIST_HEADING, pruned_archive_refs
    monkeypatch.setattr(tools.results, "ARCHIVE_LIST_MAX_CHARS", 10**7)
    msgs = _transcript()
    previous: set[str] = set()
    for rnd in range(3):
        c = _compressor()  # a fresh process per round: the prior summary comes only from the handoff row
        with _no_pointer_summary() as llm:
            msgs = c.compress(msgs, current_tokens=c.threshold_tokens + 1)
        request = json.dumps(llm.call_args.kwargs.get("messages"), ensure_ascii=False)
        assert (rnd == 0 or "Read them all." in request) and ARCHIVE_LIST_HEADING not in request, rnd
        (summary_row,) = [m for m in msgs if m.get(COMPRESSED_SUMMARY_METADATA_KEY)]
        listed = pruned_archive_refs([summary_row])
        assert listed and (not listed & previous if stored else previous <= listed), rnd
        previous = listed
        if stored:
            summary_row[_DB_PERSISTED_MARKER] = True  # what the commit stamps on the live handoff
        msgs = msgs + _next_batch(rnd + 1)


@pytest.mark.parametrize("folder", ["user/my home", "Application Support/Hermes"])
def test_a_home_with_spaces_archives_only_originals_and_keeps_each_one_named(tmp_path, monkeypatch, folder):
    """A stub naming ``~/my home/cache/pruned/...`` must read as already archived: archiving the stub instead left
    the original named by no message, and the retention sweep then deleted it under a live session. The list's
    size cap (pinned by test_pipeline_invariants_properties) is lifted: this pins the naming, not the cap."""
    import tools.results
    from tools.results import pruned_archive_refs
    monkeypatch.setattr(tools.results, "ARCHIVE_LIST_MAX_CHARS", 10**7)
    home = tmp_path / folder
    home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    msgs, originals = _transcript(), set()
    for rnd in range(2):
        originals |= {m["content"] for m in msgs if m.get("role") == "tool" and "full result: " not in m["content"]}
        c = _compressor()
        with _no_pointer_summary():
            msgs = c.compress(msgs, current_tokens=c.threshold_tokens + 1)
        files = _archived(home)
        assert files and {f.read_text() for f in files} <= originals, rnd
        assert {f"cache/pruned/{f.name}" for f in files} == pruned_archive_refs(msgs), rnd
        msgs = msgs + _next_batch(rnd + 1)


@pytest.mark.parametrize(("text", "expected"), [
    ("~/my home/cache/pruned/a.txt", True), ("/srv/App Support/Hermes/cache/pruned/a.json", True),
    ("C:/Hermes Data/cache/pruned/a.txt", True), ("~/.hermes/cache/pruned/a.txt", True),
    ("see the files in cache/pruned/a.txt", False), ("~/my home/notes.txt\n/cache/pruned/a.txt", False),
    ('~/x", "path": "/y/cache/pruned/a.txt', False)])
def test_an_archive_pointer_is_a_rooted_path_on_one_line(text, expected):
    from tools.results import ARCHIVE_POINTER_SEP, has_archive_pointer
    assert has_archive_pointer(f"[terminal] ran `x`{ARCHIVE_POINTER_SEP}{text}") is expected


def test_read_file_quoting_a_spaced_archive_pointer_is_still_a_new_result():
    from tools.results import has_archive_pointer
    stub = "[terminal] ran `x` — full result: ~/my home/cache/pruned/a.txt"
    assert not has_archive_pointer(json.dumps({"content": stub + "\nDeployment notes"}, ensure_ascii=False))


def test_an_unstored_handoff_in_the_protected_head_keeps_its_archives_listed():
    """Assembly drops a standalone handoff from the protected head; its archive paths must then move into
    the new list rather than be counted as "kept" by a row the committed transcript no longer has."""
    from agent.compaction.context_compressor import _HandoffScan
    from tools.results import ARCHIVE_LIST_HEADING, pruned_archive_refs
    c = _compressor()
    old = {"role": "user", COMPRESSED_SUMMARY_METADATA_KEY: True, "content": c._with_summary_prefix("old")
           + f"\n\n{ARCHIVE_LIST_HEADING}\n- ~/.hermes/cache/pruned/old.txt"}
    rows = [old, {"role": "assistant", "content": "work"}, {"role": "user", "content": "continue"}]
    scan = _HandoffScan(turns_to_summarize=[], summary_indices={0}, tail_start=2,
                        previous_summary_before=None, has_user_turn_before=True)
    out = c._assemble_with_archive_list(rows, 1, 2, scan, c._with_summary_prefix("new"))
    assert pruned_archive_refs(out) == {"cache/pruned/old.txt"}


def test_stripping_removes_only_generated_list_blocks_not_a_quoted_heading():
    from tools.results import ARCHIVE_LIST_HEADING, strip_archive_list
    block = f"\n\n{ARCHIVE_LIST_HEADING}\n- ~/.hermes/cache/pruned/a.txt\n- ~/.hermes/cache/pruned/b.json"
    quoted = f'## User said\n"why does {ARCHIVE_LIST_HEADING} keep growing?"\n## Recovery\nread_file the paths'
    assert strip_archive_list(quoted + block + block) == quoted


@pytest.mark.parametrize("long_excerpt", [False, True])
def test_budget_notices_preserve_the_original_across_the_next_window(home, monkeypatch, long_excerpt):
    import time

    from agent.conversation_loop import _maybe_inject_run_budget_wrapup
    from agent.message_metadata import mark_unread_excerpt
    from agent.turn_iteration_prep import _maybe_inject_iteration_budget_warning
    from tools.results import archive_list_for_summary, archive_pruned_originals, pruned_archive_refs

    folder = home / "Agent Home"
    monkeypatch.setenv("HERMES_HOME", str(folder))
    messages = _transcript(n=1)[:4]
    stub = {**messages[-1], "content": "[read_file]"}
    if long_excerpt:
        stub["content"] += messages[-1]["content"][:2500]
        mark_unread_excerpt(stub)
    rows, written, _ = archive_pruned_originals(messages, [*messages[:-1], stub], "s1")
    original, = map(Path, written)
    assert original.read_bytes() == messages[-1]["content"].encode()

    agent = SimpleNamespace(run_budget_seconds=60, _run_budget_started_at=time.time() - 55,
                            budget_warning_ratio=0.8, iteration_budget=SimpleNamespace(used=9, max_total=10))
    assert _maybe_inject_run_budget_wrapup(agent, rows)
    assert _maybe_inject_iteration_budget_warning(agent, rows)
    assert rows[-1]["content"].count("[SYSTEM NOTICE") == 2

    again, _, copies, _ = _compressor()._offload_window_results(rows, 2, 4)
    assert not copies
    ref = f"cache/pruned/{original.name}"
    assert pruned_archive_refs(again) == {ref}
    # A summary can retain only the last word of the directory. The recovery list needs the full path.
    partial = [{"role": "assistant", "content": f"Home/{ref}"}]
    listing = archive_list_for_summary([ref], partial)
    assert Path(listing.splitlines()[-1].removeprefix("- ")).expanduser() == original
    assert not archive_list_for_summary([ref], [{"role": "assistant", "content": listing}])


@pytest.mark.parametrize("read_back", [False, True], ids=["late-spill-link", "read-back"])
def test_summary_keeps_an_unstored_preview_when_the_row_leaves_the_window(home, read_back, caplog):
    from tools.results import maybe_persist_tool_result, write_pruned_original

    msgs = _transcript(n=12)
    preview = maybe_persist_tool_result("line\n" * 22000, "terminal", "c0", threshold=1000)
    assistant, result = msgs[10:12]  # inside the summarized window, outside the protected head and tail
    call = assistant["tool_calls"][0]["function"]
    if read_back:
        host, stub = write_pruned_original(preview, "s1", "terminal", "earlier")
        call["arguments"] = json.dumps({"path": host})
        result["content"] = preview
    else:
        call.update(name="terminal", arguments="{}")
        result["content"] = "\u754c" * 6000 + preview  # spill link beyond the 16 KiB scan

    c = _compressor()
    with _no_pointer_summary():
        compressed = c.compress(msgs, current_tokens=c.threshold_tokens + 1)
    summary, = [m["content"] for m in compressed if m.get(COMPRESSED_SUMMARY_METADATA_KEY)]
    assert all(m.get("tool_call_id") != result["tool_call_id"] for m in compressed)
    if read_back:
        assert stub in summary
    else:
        saved, = [f for f in _archived(home) if f.read_bytes() == result["content"].encode()]
        assert f"cache/pruned/{saved.name}" in summary
    assert "could not be archived" not in caplog.text
