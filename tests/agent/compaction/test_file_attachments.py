"""A huge @file attachment must not block the chat it was sent in (#178759)."""

import os
from pathlib import Path

import pytest

from agent.compaction.context_compressor import ContextCompressor
from agent.context_references import preprocess_context_references
from agent.model_metadata import estimate_messages_tokens_rough

_BODY = "Part one\n```python\nprint(42)\n```\n" + "large file content 🦊\n" * 8000
_SUFFIX = "\n\nAdditional plugin context."


def _attached(tmp_path, ask, **files):
    """The message as sent under a 1M window; the sources are gone by the time the chat is compacted."""
    for name, body in files.items():
        (tmp_path / name).write_text(body, encoding="utf-8")
    result = preprocess_context_references(ask, cwd=tmp_path, context_length=1_000_000)
    assert result.expanded and not result.blocked
    for name in files:
        (tmp_path / name).unlink()
    return {"role": "user", "content": result.message, "api_content": result.message + _SUFFIX}


@pytest.mark.parametrize("case", ["only-row", "newest-row", "older-row-with-a-mistyped-file", "older-row-archive-fails"])
def test_a_chat_with_a_huge_attachment_shrinks_below_the_trigger(tmp_path, monkeypatch, case):
    ask = 'Compare @file:"old notes.md" and @file:small.md. Keep formatting.'
    if case == "older-row-with-a-mistyped-file":  # its blocks no longer line up with its references
        ask += " See @file:tpyo.md too."
    huge = _attached(tmp_path, ask, **{"old notes.md": _BODY, "small.md": "short note"})
    chat = [row for n in range(24) for row in (
        {"role": "user", "content": f"Earlier question {n}"}, {"role": "assistant", "content": "OK"})]
    rows = {"only-row": [huge], "newest-row": [*chat, huge]}.get(case, [huge, {"role": "assistant", "content": "OK"}, *chat])
    if case == "older-row-archive-fails":
        monkeypatch.setattr("tools.results.write_pruned_original", lambda *args: None)
    engine = ContextCompressor(model="offline", config_context_length=32_000, threshold_tokens_cap=12_000,
                               quiet_mode=True, protect_first_n=0)
    engine._generate_summary = lambda *a, **kw: "Summary of previous work."
    reduced = engine.compress(rows)

    assert not engine._last_compress_aborted
    assert estimate_messages_tokens_rough(reduced) < engine.threshold_tokens
    assert "large file content" not in str(reduced)
    if case not in ("only-row", "newest-row"):
        return
    # The request stays as asked, with a pointer to a copy of the attached text instead of the body.
    kept = next(row for row in reduced if ask in str(row["content"]))
    assert "short note" in kept["content"] and kept["api_content"] == kept["content"] + _SUFFIX
    copies = (Path(os.environ["HERMES_HOME"]) / "cache" / "pruned").glob("*")
    assert any(copy.name in kept["content"] and copy.read_bytes() == _BODY.encode() for copy in copies)


def test_a_saved_attachment_is_never_called_an_exact_original(tmp_path):
    """What is saved is the attached text: a byte order mark is gone and line endings are LF."""
    from tools.results import strip_archive_list

    (tmp_path / "report.csv").write_bytes(b"\xef\xbb\xbf" + b"id,name\r\n" * 3_000)
    text = preprocess_context_references("Sum up @file:report.csv", cwd=tmp_path, context_length=1_000_000).message
    engine = ContextCompressor(model="offline", config_context_length=32_000, threshold_tokens_cap=12_000,
                               quiet_mode=True, protect_first_n=0)
    engine._generate_summary = lambda *a, **kw: "Summary of previous work."
    chat = [row for n in range(24) for row in (
        {"role": "assistant", "content": "OK"}, {"role": "user", "content": f"Question {n} " + "word " * 400})]
    reduced = str(engine.compress([{"role": "user", "content": text}, *chat]))

    [copy] = (Path(os.environ["HERMES_HOME"]) / "cache" / "pruned").glob("*")
    assert copy.read_bytes() == b"id,name\n" * 3_000
    assert copy.name in reduced and "exact" not in reduced
    # A list stored under the earlier heading is still recognized, so lists never stack up.
    old = "Archived tool output (exact originals; read_file a path to recover one):\n- ~/.hermes/cache/pruned/a.txt"
    assert strip_archive_list("Summary.\n\n" + old) == "Summary."
