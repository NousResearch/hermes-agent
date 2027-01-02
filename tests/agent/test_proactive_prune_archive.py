"""The proactive prune loses no information and never shortens the turn in progress.

Every result it shortens is first written byte-exact to ``$HERMES_HOME/cache/pruned/`` and the stub
names that file; a result whose write fails stays whole. The archive shares the spillover sweeper:
kept while state.db points at it, retired with its session.
"""

import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from agent.compaction.context_compressor import ContextCompressor
from persistence.conversation.messages import ConversationRequest, NewMessage
from persistence_assembly import open_persistence, profile_scope
from tools.results import archive_compaction_drops, archive_pruned_originals, cleanup_spillover_cache


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


def _compressor(db=None):
    with patch("agent.compaction.context_compressor.get_model_context_length", return_value=1_000_000):
        c = ContextCompressor(model="test", quiet_mode=True, protect_first_n=2, protect_last_n=4,
                              proactive_prune_tokens=1_000, proactive_prune_min_result_chars=1_000,
                              proactive_prune_min_reclaim_tokens=1_000)
    if db is not None:
        c.bind_session_state(session_db=db, session_id="s1", persistence=db)
    return c


def _round(i, content, name="read_file"):
    cid = f"call_{i}"
    return [{"role": "assistant", "content": "", "tool_calls": [
        {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps({"path": f"f{i}.py"})}}]},
        {"role": "tool", "tool_call_id": cid, "content": content}]


def _transcript(n=8, chars=12_000):
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "read them"}]
    for i in range(n):
        body = json.dumps({"content": f"{i}|" + chr(65 + i) * chars}) if i % 2 else f"line {i}\n" + "x" * chars
        msgs += _round(i, body)
    return msgs


def _archive_path(stub: str) -> Path:
    return Path(os.path.expanduser(stub.rsplit("full result: ", 1)[1]))


def test_every_shortened_result_is_archived_byte_exact_and_named_by_its_stub(home):
    msgs = _transcript()
    pruned, count = _compressor().prune_tool_results_only(msgs, current_tokens=100_000)

    assert count
    changed = [(o, n) for o, n in zip(msgs, pruned) if o["content"] != n["content"]]
    assert len(changed) == count
    for original, stub in changed:
        path = _archive_path(stub["content"])
        assert path.parent == home / "cache" / "pruned"
        assert path.read_bytes() == original["content"].encode("utf-8")
        assert path.suffix == (".json" if original["content"].startswith("{") else ".txt")
        assert "_read_file_" in path.name


def test_a_failed_archive_write_leaves_that_result_unpruned(home):
    msgs = _transcript()
    real = __import__("tools.results", fromlist=["x"])._write_to_spillover
    failed = {"n": 0}

    def flaky(content, filename, subdir="cache/spillover", exclusive=False):
        if subdir == "cache/pruned" and failed["n"] == 0 and filename.endswith(".txt"):
            failed["n"] += 1
            return None
        return real(content, filename, subdir, exclusive)

    with patch("tools.results._write_to_spillover", side_effect=flaky):
        pruned, count = _compressor().prune_tool_results_only(msgs, current_tokens=100_000)

    assert failed["n"] == 1 and count
    kept = [o for o, n in zip(msgs, pruned) if o["role"] == "tool" and o["content"] == n["content"]
            and len(o["content"]) > 1_000 and not o["content"].startswith("{")]
    assert kept, "the result whose archive failed must keep its full body"
    for original, stub in zip(msgs, pruned):
        if original["content"] != stub["content"]:
            assert _archive_path(stub["content"]).read_bytes() == original["content"].encode("utf-8")


def test_the_running_turn_is_never_shortened(home):
    """Post-tool site in a long tool loop: everything from this turn's user row stays whole."""
    history = _transcript(6) + [{"role": "assistant", "content": "done"}]
    turn_start = len(history)
    msgs = history + [{"role": "user", "content": "now read more"}]
    for i in range(6, 30):
        msgs += _round(i, f"line {i}\n" + "y" * 12_000)

    pruned, count = _compressor().prune_tool_results_only(msgs, current_tokens=200_000, turn_start=turn_start)

    assert count
    assert pruned[turn_start:] == msgs[turn_start:]
    assert any(o["content"] != n["content"] for o, n in zip(msgs[:turn_start], pruned[:turn_start]))


def test_the_first_turn_is_never_shortened(home):
    """The loop's transcript carries no system row, so a session's first turn starts at index 0."""
    msgs = [{"role": "user", "content": "read them all"}]
    for i in range(30):
        msgs += _round(i, f"line {i}\n" + "y" * 12_000)

    pruned, count = _compressor().prune_tool_results_only(msgs, current_tokens=200_000, turn_start=0)

    assert (pruned, count) == (msgs, 0)


def test_pruned_archive_follows_its_session(home):
    """Referenced archives survive the age sweep; deleting the session retires them."""
    from persistence.conversation.sessions import NewSession
    from session_retention import after_sessions_removed

    db = open_persistence(profile_scope(home=home), eager=True)
    try:
        db.sessions.create(NewSession(session_id="s1", source="cli"))
        msgs = _transcript()
        db.messages.append_batch("s1", [NewMessage.from_live(m) for m in msgs[1:]])
        stored = [{"role": "system", "content": "sys"}, *(m.as_openai_message() for m in db.messages.read_conversation(
            "s1", ConversationRequest(include_row_ids=True)))]
        from agent.compaction.context_compressor import _DB_PERSISTED_MARKER
        for m in stored[1:]:
            m[_DB_PERSISTED_MARKER] = True
        _, count = _compressor(db).prune_tool_results_only(stored, current_tokens=100_000)
        assert count
        files = sorted((home / "cache" / "pruned").iterdir())
        assert len(files) == count
        stale = time.time() - 400 * 86_400
        for f in files:
            os.utime(f, (stale, stale))

        assert cleanup_spillover_cache(max_age_hours=24) == 0  # state.db still points at each
        assert all(f.exists() for f in files)
        after_sessions_removed(db, home, db.sessions.delete("s1", media_root=str(home / "media")), reason="delete")
        assert not any(f.exists() for f in files)
    finally:
        db.close()


def test_read_file_pages_a_json_archive_by_the_text_it_wraps(home):
    """A JSON result is archived byte-exact (one long line); read_file must still reach every line of it,
    not cut it at the per-line cap."""
    from tools.builtin.files.tool import read_file_tool

    body = "\n".join(f"{i}|line {i} " + "z" * 60 for i in range(1, 200)) + "\n198|IMPORTANT: the fact."
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}]
    for i in range(8):
        msgs += _round(i, json.dumps({"content": body.replace("fact", f"fact {i}"), "total_lines": 199}))
    pruned, _ = _compressor().prune_tool_results_only(msgs, current_tokens=100_000)
    stub = next(n["content"] for o, n in zip(msgs, pruned) if o["content"] != n["content"])

    page = json.loads(read_file_tool(str(_archive_path(stub)), offset=1, limit=500))
    assert "IMPORTANT: the fact" in page["content"]


def test_read_file_pages_a_json_array_archive_through_its_last_item(home):
    """A compact JSON array is one line; read_file must not lose entries past its line cap."""
    from tools.builtin.files.tool import read_file_tool
    from tools.results import write_pruned_original

    rows = [{"rank": i, "detail": "x" * 120} for i in range(70)]
    rows[-1]["detail"] = "IMPORTANT: final search hit"
    raw = json.dumps(rows, separators=(",", ":"))
    saved = write_pruned_original(raw, "s1", "web_search", "array-response")

    assert saved is not None
    host_path, _ = saved
    assert Path(host_path).read_text() == raw
    page = json.loads(read_file_tool(host_path, offset=1, limit=500))
    assert "IMPORTANT: final search hit" in page["content"]


def test_a_repeated_tool_call_id_never_overwrites_an_earlier_original(home):
    """Resumed histories can repeat a tool_call_id: each original gets its own file."""
    from tools.results import write_pruned_original

    first = write_pruned_original("first body", "s1", "terminal", "dup")
    second = write_pruned_original("second body", "s1", "terminal", "dup")

    assert first and second and first[0] != second[0]
    assert Path(first[0]).read_text() == "first body" and Path(second[0]).read_text() == "second body"


def test_existing_pointer_is_not_archived_again(home):
    stub = "[old result] — full result: ~/cache/pruned/old.txt"
    original = [{"role": "tool", "content": stub}]
    replacement = [{"role": "tool", "content": "shorter"}]
    rows, written, reverted = archive_pruned_originals(original, replacement, "s1")
    assert (rows, written, reverted) == (replacement, [], 0)
    assert not (home / "cache" / "pruned").exists()


def test_compaction_on_a_synced_backend_names_the_remote_archive(home, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    original = [{"role": "tool", "content": "original" * 1000}]
    replacement = [{"role": "tool", "content": "shorter"}]
    rows, written, reverted = archive_compaction_drops(original, replacement, "s1")
    assert (len(written), reverted) == (1, 0)
    assert "full result: ~/.hermes/cache/pruned/" in rows[0]["content"]


def _use_home(monkeypatch, path):
    path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(path))
    return path


def test_archive_list_resolves_the_display_home_once_and_follows_a_home_change(tmp_path, monkeypatch):
    import hermes_constants
    from tools.results import ARCHIVE_LIST_HEADING, archive_list_for_summary

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    real, calls = hermes_constants.display_hermes_home, []
    monkeypatch.setattr(hermes_constants, "display_hermes_home", lambda *a: calls.append(1) or real(*a))
    names = [f"cache/pruned/r{i:02d}.txt" for i in range(30)]
    for folder in ("one", "two"):  # nothing may be remembered from the first home
        _use_home(monkeypatch, tmp_path / folder)
        calls.clear()
        text = archive_list_for_summary(set(names), [])
        assert text.strip().split("\n") == [ARCHIVE_LIST_HEADING, *(f"- ~/{folder}/{name}" for name in names)]
        assert len(calls) == 1  # not once per archive


@pytest.mark.parametrize("inside_user_home", [True, False])
def test_each_write_names_the_home_it_was_saved_in(tmp_path, monkeypatch, inside_user_home):
    from tools.results import write_pruned_original

    monkeypatch.setenv("HOME", str(tmp_path if inside_user_home else tmp_path / "user"))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    for folder in ("one", "two", "one"):
        home = _use_home(monkeypatch, tmp_path / folder)
        host_path, stub_path = write_pruned_original(f"body {folder}", "s1", "terminal", "call_1")
        assert Path(host_path).parent == home / "cache" / "pruned"
        assert stub_path.startswith(f"~/{folder}/" if inside_user_home else f"{home.as_posix()}/")
        assert Path(os.path.expanduser(stub_path)).read_text() == f"body {folder}"


def test_a_home_switched_right_after_the_save_does_not_lose_the_pointer(tmp_path, monkeypatch):
    """A host that swaps HERMES_HOME in the process env between turns can do so while another thread archives."""
    from tools import results

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    _use_home(monkeypatch, tmp_path / "one")
    real = results._write_to_spillover

    def switching(*args, **kwargs):
        written = real(*args, **kwargs)
        _use_home(monkeypatch, tmp_path / "two")
        return written

    monkeypatch.setattr(results, "_write_to_spillover", switching)
    _host_path, stub_path = results.write_pruned_original("the body", "s1", "terminal", "call_1")
    assert Path(os.path.expanduser(stub_path)).read_text() == "the body"


@pytest.mark.parametrize("isolated", [False, True])
def test_named_profile_archive_pointers_survive_tool_home(tmp_path, monkeypatch, isolated):
    from tools import results
    from tools.builtin.files.tool import read_file_tool

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    profile = _use_home(monkeypatch, tmp_path / "profiles" / "demo")
    host, stub = results.write_pruned_original("original bytes", "s1", "terminal", "call_1")
    ref = Path(host).relative_to(profile).as_posix()
    summary = results.archive_list_for_summary({ref}, [])
    readback = results._readback_archive_path("read_file", json.dumps({"path": stub}))
    pointers = [stub, summary.splitlines()[-1].removeprefix("- "), readback]
    # A plain archive name has no content digest to rescue a broken pointer.
    plain = Path(host).with_name("sample.txt")
    plain.write_text("plain original")
    link = results._archive_stub_path(str(plain))
    assert link is not None
    if isolated:
        tool_home = profile / "home"
        tool_home.mkdir()
        monkeypatch.setenv("HOME", str(tool_home))
        monkeypatch.setenv("USERPROFILE", str(tool_home))
        # Existing digest-bearing pointers still use the verified moved-file fallback.
        old = f"~/profiles/demo/{ref}"
        assert results.current_archive_path(old, Path(old).expanduser()) == Path(host)
    for pointer in pointers:
        assert pointer is not None
        assert Path(pointer).expanduser() == Path(host)
    assert "plain original" in json.loads(read_file_tool(link))["content"]
    assert "original bytes" in json.loads(read_file_tool(stub))["content"]
