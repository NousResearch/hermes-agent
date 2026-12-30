"""Large @file bodies can outlive the window they were admitted under (#178759)."""

import json
import os
from copy import deepcopy
from pathlib import Path

import pytest

from agent.compaction.context_compressor import ContextCompressor
from agent.context_references import preprocess_context_references
from agent.model_metadata import estimate_messages_tokens_rough


def _engine(window=32_000):
    engine = ContextCompressor(model="offline", config_context_length=window, threshold_tokens_cap=12_000,
                               quiet_mode=True, protect_first_n=0)
    engine._generate_summary = lambda *a, **kw: "Summary of previous work."
    return engine


def _expanded(tmp_path, ask, **files):
    for name, body in files.items():
        (tmp_path / name).write_text(body, encoding="utf-8")
    result = preprocess_context_references(ask, cwd=tmp_path, context_length=1_000_000)
    assert result.expanded and not result.blocked
    return result.message


def _mixed_turn(tmp_path, body, kind):
    ask = "Read @file:a.md"
    if kind in ("folder-first", "folder-last"):
        (tmp_path / "docs").mkdir()
        (tmp_path / "docs" / "notes.txt").write_text("unrelated")
        ask = "@folder:docs " + ask if kind == "folder-first" else ask + " @folder:docs"
    text = _expanded(tmp_path, ask, **{"a.md": body})
    (tmp_path / "a.md").unlink()
    if kind not in ("image", "reopened-image"):
        return text
    from PIL import Image

    from agent.media_input import build_native_media_parts
    from session_rules.turns import _durable_content
    from tui_gateway.session_history import _persist_turn_message

    image = tmp_path / "two pixels.png"
    Image.new("RGB", (2, 2)).save(image)
    parts, skipped = build_native_media_parts(text, [str(image)])
    assert not skipped and parts[1]["type"] == "image_url"
    stored = _persist_turn_message(text, [str(image)], parts)
    assert "@image:" in stored[0]["text"]
    if kind == "reopened-image":
        return _durable_content(stored)
    return [*stored, {"type": "text", "text": "Additional plugin context."}]


@pytest.mark.parametrize("history", [0, 24])
def test_file_survives_window_change_as_an_exact_snapshot(tmp_path, history):
    """A one-row session has no middle to summarize. A long one still pins the newest ask."""
    ask = 'Compare @file:"old notes.md" and @file:small.md. Keep formatting.'
    original = "Part one\n```python\nprint(42)\n```\n" + "large file content 🦊\n" * 8000
    content = _expanded(tmp_path, ask, **{"old notes.md": original, "small.md": "short note"})
    (tmp_path / "old notes.md").unlink()
    rows = [{"role": "system", "content": "Original system prompt."}]
    for n in range(history):
        rows.extend([{"role": "user", "content": f"Earlier question {n}"}, {"role": "assistant", "content": "OK"}])
    suffix = "\n\nAdditional plugin context."
    rows.append({"role": "user", "content": content, "message_uid": "new", "api_content": content + suffix})
    engine = _engine()
    assert estimate_messages_tokens_rough(rows) > engine.context_length
    reduced = engine.compress(rows)
    assert estimate_messages_tokens_rough(reduced) < engine.threshold_tokens
    assert rows[-1]["content"] == content and rows[-1]["api_content"] == content + suffix
    assert reduced[0]["content"] == rows[0]["content"]
    row = next(m for m in reduced if m.get("message_uid") == "new")
    assert ask in row["content"] and "short note" in row["content"]
    assert "large file content" not in str(reduced)
    assert row["api_content"] == row["content"] + suffix
    assert "old notes.md" in row["content"]
    archives = list((Path(os.environ["HERMES_HOME"]) / "cache" / "pruned").glob("*"))
    assert any(path.name in row["content"] and path.read_bytes() == original.encode() for path in archives)


@pytest.mark.parametrize("fail_prompt", [False, True])
def test_attachment_rewrite_survives_flush_and_reopen(monkeypatch, tmp_path, fail_prompt):
    from agent.compaction.conversation_compression import compress_context
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent
    from tests.fixtures.storage_holder import raw_holder
    from tests.fixtures.storage_read import conversation
    from tests.fixtures.storage_seed import seed_session

    ask = "Inspect @file:report.txt"
    content = _expanded(tmp_path, ask, **{"report.txt": "big file\n" * 22_000})
    scope = profile_scope(home=tmp_path)
    with open_persistence(scope) as db:
        sid = seed_session(db, "file-replay", "cli", system_prompt="old")
        agent = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1",
                        model="test/model", quiet_mode=True, persistence=db, session_id=sid,
                        skip_context_files=True, skip_memory=True)
        agent._session_db_created = True
        agent._retain_seeded_system_prompt = True
        agent._cached_system_prompt = "new"
        agent.context_compressor = _engine(window=128_000)
        agent._compression_feasibility_checked = True
        agent.context_compressor.bind_session_state(db, sid, persistence=db)
        notices = []
        monkeypatch.setattr(agent, "_emit_warning", notices.append)
        original = [{"role": "user", "content": content}, {"role": "assistant", "content": "OK"}]
        agent._flush_messages_to_session_db(original, [])
        if fail_prompt:
            conn = raw_holder(db)._conn
            assert conn is not None
            conn.execute("CREATE TEMP TRIGGER reject_prompt BEFORE INSERT ON system_prompts "
                         "WHEN NEW.prompt = 'new' BEGIN SELECT RAISE(FAIL, 'prompt store failed'); END")
        returned, _ = compress_context(agent, original, "new", approx_tokens=55_000)
        agent._flush_messages_to_session_db(returned)

    with open_persistence(scope) as resumed:
        rows = conversation(resumed, sid)
        assert [row["role"] for row in rows] == ["user", "assistant"]
        assert rows[-1]["content"] == "OK"
        text = rows[0]["content"]
        assert text == returned[0]["content"]
        if fail_prompt:
            assert text == content
        else:
            assert ask in text and "big file" not in text and "read_file" in text
            from tools.builtin.files.tool import read_file_tool
            (tmp_path / "report.txt").write_text("different today")
            path = text.split("read_file on ", 1)[1].split("\n", 1)[0].strip("`")
            data = json.loads(read_file_tool(path, offset=21_999, limit=2))
            assert data["content"].count("big file") == 2 and data["total_lines"] == 22_000
        assert any("previews were archived" in msg for msg in notices) is (not fail_prompt)


@pytest.mark.parametrize("case", ["quoted", "trailing", "mismatched", "ambiguous_replay", "archive_failure"])
def test_ambiguous_or_unrecoverable_previews_are_not_rewritten(tmp_path, case, monkeypatch):
    content = _expanded(tmp_path, "Review @file:a.md", **{"a.md": "file content\n" * 5500})
    if case == "quoted":
        content = content.replace("Review @file:a.md", "Explain this example.")
    elif case == "trailing":
        content += "\n\nKeep these instructions."
    elif case == "mismatched":
        content = content.replace(" tokens)", "0 tokens)")
    writes = []
    monkeypatch.setattr("tools.results.write_pruned_original", lambda *args: writes.append(args))
    row = {"role": "user", "content": content}
    if case == "ambiguous_replay":
        row["api_content"] = "different provider text"
    result = _engine().compress([row])
    assert result[0]["content"] == content
    assert len(writes) == int(case == "archive_failure")


@pytest.mark.parametrize("leading", [False, True])
def test_merged_summary_keeps_its_boundaries(tmp_path, leading):
    engine = _engine()
    ask = "Review @file:a.md"
    text = _expanded(tmp_path, ask, **{"a.md": "large file content\n" * 5000})
    row = {"role": "user", "content": text}
    summary = "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier session."
    engine._merge_summary_into_tail_row(row, summary, "user", leading)
    result = engine.compress([row])
    assert len(result) == 1
    rewritten = result[0]["content"]
    assert rewritten.count(ask) == rewritten.count(summary) == 1
    assert "large file content" not in rewritten and "read_file" in rewritten
    assert (rewritten.index(summary) < rewritten.index(ask)) is leading


@pytest.mark.parametrize("kind", ["file", "folder-first", "image"])
def test_signed_turn_keeps_the_original_preview(tmp_path, kind):
    text = _mixed_turn(tmp_path, "large file content\n" * 5000, kind)
    rows = [{"role": "user", "content": text},
            {"role": "assistant", "content": "OK", "codex_reasoning_items": [{"encrypted_content": "signed"}]}]
    assert _engine().compress(rows)[0]["content"] == text


def test_prefer_history_and_stop_after_sufficient_savings(tmp_path):
    old = _expanded(tmp_path, "Review @file:a.md", **{"a.md": "old note\n" * 2000})
    new = _expanded(tmp_path, "Review @file:b.md", **{"b.md": "new note\n" * 3500})
    rows = [{"role": "user", "content": old}, {"role": "assistant", "content": "OK"},
            {"role": "user", "content": new}]
    engine = _engine()
    reduced = engine.compress(rows)
    assert "read_file" in reduced[0]["content"] and reduced[-1]["content"] == new
    assert estimate_messages_tokens_rough(reduced) < engine.threshold_tokens
    assert engine.compress(reduced) == reduced


def test_follow_up_keeps_inline_text_until_real_pressure(tmp_path):
    body = "line from paper\n" * 2000
    (tmp_path / "paper.md").write_text(body, encoding="utf-8")
    ask = preprocess_context_references(
        "Read @file:paper.md and wait", cwd=tmp_path, context_length=128_000, compression_threshold=12_000)
    assert body in ask.message
    (tmp_path / "paper.md").unlink()
    rows = [{"role": "user", "content": ask.message}, {"role": "assistant", "content": "Ready."},
            {"role": "user", "content": "What does the paper say?"}]
    engine = _engine()
    assert engine.compress(rows, current_tokens=10_000) == rows
    # The same messages now share the request with tool definitions and system text.
    reduced = engine.compress(rows, current_tokens=14_000)
    assert reduced[1]["content"] == "Ready." and reduced[-1]["content"] == rows[-1]["content"]
    assert "read_file" in reduced[0]["content"] and body not in reduced[0]["content"]


def test_summarize_history_before_unloading_a_preview_that_could_fit(tmp_path):
    content = _expanded(tmp_path, "Check @file:b.md", **{"b.md": "article\n" * 4000})
    rows = []
    for _ in range(18):
        rows.extend([{"role": "user", "content": "earlier " * 300}, {"role": "assistant", "content": "ok"}])
    rows.append({"role": "user", "content": content})
    engine = _engine()
    reduced = engine.compress(rows)
    assert len(reduced) < len(rows)
    assert estimate_messages_tokens_rough(reduced) < engine.threshold_tokens
    assert content in reduced[-1]["content"]


@pytest.mark.parametrize("kind", ["folder-first", "folder-last", "image", "reopened-image"])
def test_mixed_turn_rewrites_only_the_file_preview(tmp_path, kind):
    from session_rules.turns import _durable_content

    body = "first section\n" * 10_000
    content = _mixed_turn(tmp_path, body, kind)
    suffix = "\nAdditional memory."
    rows = [{"role": "user", "content": content, "api_content": _durable_content(content) + suffix}]
    before = deepcopy(rows)
    engine = _engine()
    reduced = engine.compress(rows)
    assert rows == before
    assert estimate_messages_tokens_rough(reduced) < engine.threshold_tokens
    result = reduced[0]["content"]
    if isinstance(content, list):
        assert isinstance(result, list) and result[1:] == content[1:]
    original = _durable_content(content)
    updated = _durable_content(result)
    prefix, _, block = original.partition("📄 ")
    suffix_after_file = block.rsplit("\n```", 1)[1]
    assert updated.startswith(prefix + "📎 @file:a.md ") and updated.endswith(suffix_after_file)
    assert body not in updated and "read_file" in updated
    assert reduced[0]["api_content"] == updated + suffix
    archives = (Path(os.environ["HERMES_HOME"]) / "cache" / "pruned").glob("*")
    assert any(p.name in updated and p.read_bytes() == body.encode() for p in archives)
    assert engine.compress(reduced) == reduced


def _history_with_attachment(content):
    rows = [{"role": "user", "content": content}, {"role": "assistant", "content": "Ready"}]
    for i in range(22):
        rows.extend([{"role": "user", "content": f"Question {i} " + "part " * 450},
                     {"role": "assistant", "content": "OK"}])
    return rows


@pytest.mark.parametrize("kind", ["file", "folder-first", "folder-last", "image", "reopened-image"])
@pytest.mark.parametrize("fail", [False, True])
def test_summary_keeps_a_path_back_to_an_older_attachment(tmp_path, monkeypatch, fail, kind):
    body = "first section\n" * 1000
    content = _mixed_turn(tmp_path, body, kind)
    rows = _history_with_attachment(content)
    if fail:
        monkeypatch.setattr("tools.results.write_pruned_original", lambda *args: None)
    engine = _engine()
    reduced = engine.compress(rows)
    if fail:
        assert reduced == rows and engine._last_compress_aborted
    else:
        assert len(reduced) < len(rows)
        archives = (Path(os.environ["HERMES_HOME"]) / "cache" / "pruned").glob("*")
        assert any(p.name in str(reduced) and p.read_bytes() == body.encode() for p in archives)
    assert rows[0]["content"] == content


@pytest.mark.parametrize("kind", ["folder-last", "image"])
def test_unverifiable_mixed_preview_aborts_summary(tmp_path, kind):
    content = _mixed_turn(tmp_path, "original text\n" * 1000, kind)
    if kind == "folder-last":
        content = content.replace("📁 @folder:docs", "📁 @folder:elsewhere")
    else:
        content.append(dict(content[0]))  # two candidate text parts
    rows = _history_with_attachment(content)
    engine = _engine()
    original = deepcopy(rows)
    assert engine.compress(rows) == original and engine._last_compress_aborted
