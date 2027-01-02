"""#121548: model-visible elision mints the non-imitable compression marker.

The bare bracketed truncation idiom those renderers used to compose was imitated
from replayed context into new durable writes (see #83435/#83714). All elision now
routes through ``agent.compaction.stubs.elide`` / ``elide_middle``; this file pins
guard parity and that the real renderers emit a guard-visible marker, never the idiom.
"""
from __future__ import annotations

import json
import re

from agent.compaction.stubs import (
    _COMPRESSION_MARKER_RE,
    elide,
    elide_middle,
)
from agent.compaction.context_compressor import (
    ContextCompressor,
    _build_verbatim_user_section,
    _compact_fallback_turn,
    _summarize_tool_result,
)

# Any "...[<words> truncated]" variant, not just the bare one (e.g. "...[fallback summary truncated]").
IMITABLE_MARKER_RE = re.compile(r"(?:\.\.\.|…)\s?\[[^\]\n]*truncat")


def test_minted_marker_is_caught_by_the_dispatch_boundary_guard():
    """A copied marker must refuse a durable write regardless of which renderer leaked it."""
    for out in (elide("y" * 4000, 199), elide_middle("y" * 4000, 100, 100)):
        assert _COMPRESSION_MARKER_RE.search(out)


def test_real_renderers_emit_a_guard_visible_marker_never_the_imitable_idiom():
    """Oversized input through the real renderers yields the guarded marker, not the idiom.

    The active-task line quotes both apostrophes and double quotes so repr() cannot escape
    the marker's own apostrophe out of the guard's reach.
    """
    quoted = "a'b\"c " * 400
    clarify = json.dumps({"responses": [{"status": "answered", "user_response": "A" * 5000}]})
    outputs = {
        "clarify": _summarize_tool_result("clarify", "{}", clarify),
        "fallback_turn": _compact_fallback_turn("z " * 5000),
        "verbatim_user": _build_verbatim_user_section([{"role": "user", "content": "q" * 30000}]),
        "record": ContextCompressor._bound_oversized_record("r" * 50000, 4000),
        "active_task": ContextCompressor._latest_user_task_snapshot([{"role": "user", "content": quoted}]),
    }
    for name, out in outputs.items():
        assert out and _COMPRESSION_MARKER_RE.search(out), (name, out[-300:] if out else out)
        assert not IMITABLE_MARKER_RE.search(out), (name, out[-300:])
    # A budget too small for marker + content skips the straddler instead of a marker-only quote. The oldest
    # message (the opening brief) has its room reserved first, so it is one character here.
    fills_budget = [{"role": "user", "content": "u" * 3_998}] * 6  # 23,988 of the 24,000 budget
    opening = {"role": "user", "content": "o"}
    assert "chars omitted" not in _build_verbatim_user_section([opening, {"role": "user", "content": "v" * 500}, *fills_budget])


def _attached_file_turn(prompt: str, path: str = "/tmp/plan.md", body: str | None = None) -> str:
    content = body if body is not None else ("# Repeated attached body line\n" * 40)
    return (
        f"@file:{path} {prompt}\n\n"
        "--- Attached Context ---\n\n"
        f"📄 @file:{path} (2200 tokens)\n"
        f"```markdown\n{content}\n```"
    )


def test_verbatim_user_and_active_task_strip_attached_context_footer():
    """Compaction user quotes keep typed words and @file paths without repeating inlined file dumps."""
    turns = [{"role": "user", "content": _attached_file_turn("Continue the migration without touching auth.")}]
    verbatim = _build_verbatim_user_section(turns)
    active = ContextCompressor._latest_user_task_snapshot(turns)

    for out in (verbatim, active):
        assert "@file:/tmp/plan.md" in out
        assert "Continue the migration without touching auth." in out
        assert "--- Attached Context ---" not in out
        assert "Repeated attached body line" not in out


def test_compaction_user_quotes_preserve_folded_followups_and_trailing_image_refs():
    """Merged follow-up turns (2 or 3 folded messages, with or without uids) and trailing @image: refs
    stored after an attached-context footer must survive compaction quoting and task-snapshot extraction."""
    from session_rules.turns import _merge_consecutive_users

    # 1. Three consecutive user messages merged (no uids -> MERGED_TURN_PREFIX only, no MERGED_TURN_SPANS)
    body_with_inner_fence = "# Plan\n```python\nx = 1\n```\nEnd of plan."
    u1 = {"role": "user", "content": _attached_file_turn("Implement this plan.", body=body_with_inner_fence)}
    u2 = {"role": "user", "content": "Stop, do not touch auth.py. Only update the README."}
    u3 = {"role": "user", "content": "Also add a changelog entry."}
    merged_no_uid, repairs = _merge_consecutive_users([dict(u1), dict(u2), dict(u3)])
    assert repairs == 2 and len(merged_no_uid) == 1

    # 2. Same merge with durable uids (records MERGED_TURN_SPANS across all 3 constituents)
    merged_with_uid, _ = _merge_consecutive_users([
        {**u1, "message_uid": "u1"},
        {**u2, "message_uid": "u2"},
        {**u3, "message_uid": "u3"},
    ])
    for merged_rows in (merged_no_uid, merged_with_uid):
        verbatim = _build_verbatim_user_section(merged_rows)
        active = ContextCompressor._latest_user_task_snapshot(merged_rows)
        for out in (verbatim, active):
            assert "@file:/tmp/plan.md Implement this plan." in out
            assert "Stop, do not touch auth.py. Only update the README." in out
            assert "Also add a changelog entry." in out
            assert "--- Attached Context ---" not in out
            assert "End of plan." not in out

    # 3. File + @image:<path> appended after the attached-context footer by _persist_turn_message
    with_image = _attached_file_turn("Compare this screenshot.") + "\n@image:/tmp/shot.png"
    img_turns = [{"role": "user", "content": with_image}]
    for out in (_build_verbatim_user_section(img_turns), ContextCompressor._latest_user_task_snapshot(img_turns)):
        assert "@file:/tmp/plan.md Compare this screenshot." in out
        assert "@image:/tmp/shot.png" in out
        assert "--- Attached Context ---" not in out
        assert "Repeated attached body line" not in out

    # 4. Literal user prose mentioning the marker line is not stripped
    literal = "Why does Hermes print\n\n--- Attached Context ---\nin my transcript?"
    lit_turns = [{"role": "user", "content": literal}]
    assert "in my transcript?" in _build_verbatim_user_section(lit_turns)
    assert "--- Attached Context ---" in _build_verbatim_user_section(lit_turns)


def test_attached_file_unlabeled_inner_fence_stripped_using_producer_output(tmp_path):
    """Unlabeled inner triple-backtick fences inside real @file: output must not end the outer block early."""
    import asyncio
    from agent.context_references import preprocess_context_references_async
    from session_rules.turns import _merge_consecutive_users

    md_path = tmp_path / "notes.md"
    md_path.write_text(
        "# Checklist\n\n```\nplain unlabeled example\n```\n\nTail after unlabeled fence.\n",
        encoding="utf-8",
    )
    result = asyncio.run(
        preprocess_context_references_async(
            f"@file:{md_path} Follow the checklist.",
            cwd=tmp_path,
            context_length=16000,
            allowed_root=tmp_path,
        )
    )
    assert "--- Attached Context ---" in result.message
    assert "plain unlabeled example" in result.message
    assert "Tail after unlabeled fence." in result.message

    single_rows = [{"role": "user", "content": result.message}]
    for out in (_build_verbatim_user_section(single_rows), ContextCompressor._latest_user_task_snapshot(single_rows)):
        assert f"@file:{md_path}" in out
        assert "Follow the checklist." in out
        assert "--- Attached Context ---" not in out
        assert "plain unlabeled example" not in out
        assert "Tail after unlabeled fence." not in out

    merged_no_uid, repairs = _merge_consecutive_users([
        {"role": "user", "content": result.message},
        {"role": "user", "content": "Skip step two."},
        {"role": "user", "content": "Report back when done."},
    ])
    assert repairs == 2 and len(merged_no_uid) == 1
    for out in (_build_verbatim_user_section(merged_no_uid), ContextCompressor._latest_user_task_snapshot(merged_no_uid)):
        assert "Follow the checklist." in out
        assert "Skip step two." in out
        assert "Report back when done." in out
        assert "--- Attached Context ---" not in out
        assert "plain unlabeled example" not in out
        assert "Tail after unlabeled fence." not in out


def test_context_warnings_literal_bullets_preserved_while_generated_warnings_stripped(tmp_path):
    """User-authored Context Warnings headings with ordinary bullets stay intact; generated warnings strip."""
    import asyncio
    from agent.context_references import preprocess_context_references_async

    literal = (
        "Review these notes:\n\n"
        "--- Context Warnings ---\n"
        "- auth.py: do not modify\n"
        "- keep README updated"
    )
    lit_turns = [{"role": "user", "content": literal}]
    for out in (_build_verbatim_user_section(lit_turns), ContextCompressor._latest_user_task_snapshot(lit_turns)):
        assert "--- Context Warnings ---" in out
        assert "- auth.py: do not modify" in out
        assert "- keep README updated" in out

    missing = tmp_path / "missing.md"
    result = asyncio.run(
        preprocess_context_references_async(
            f"@file:{missing} Explain why this failed.",
            cwd=tmp_path,
            context_length=16000,
            allowed_root=tmp_path,
        )
    )
    assert "--- Context Warnings ---" in result.message
    warn_turns = [{"role": "user", "content": result.message}]
    for out in (_build_verbatim_user_section(warn_turns), ContextCompressor._latest_user_task_snapshot(warn_turns)):
        assert "Explain why this failed." in out
        assert "--- Context Warnings ---" not in out
        assert "file not found" not in out

    soft_limit = (
        "@file:/tmp/big.md Summarize this.\n\n"
        "--- Context Warnings ---\n"
        "- @ context injection warning: 20000 tokens exceeds the 25% soft limit (16000)."
    )
    soft_turns = [{"role": "user", "content": soft_limit}]
    for out in (_build_verbatim_user_section(soft_turns), ContextCompressor._latest_user_task_snapshot(soft_turns)):
        assert "Summarize this." in out
        assert "--- Context Warnings ---" not in out
        assert "soft limit" not in out


def test_three_turn_uidless_fold_with_url_expansion_preserves_middle_correction():
    """UID-less 3-turn folds starting with an unbounded @url: block must preserve middle user corrections."""
    from session_rules.turns import _merge_consecutive_users

    u1 = {
        "role": "user",
        "content": (
            "@url:https://example.com/spec Read this spec.\n\n"
            "--- Attached Context ---\n\n"
            "🌐 @url:https://example.com/spec (42 tokens)\n"
            "# Spec Title\n\n"
            "Section 1 details.\n\n"
            "Section 2 details."
        ),
    }
    u2 = {"role": "user", "content": "Stop, do not touch auth.py. Only update the README."}
    u3 = {"role": "user", "content": "Also add a changelog entry."}

    merged_no_uid, repairs = _merge_consecutive_users([dict(u1), dict(u2), dict(u3)])
    assert repairs == 2 and len(merged_no_uid) == 1
    for out in (_build_verbatim_user_section(merged_no_uid), ContextCompressor._latest_user_task_snapshot(merged_no_uid)):
        assert "@url:https://example.com/spec Read this spec." in out
        assert "Stop, do not touch auth.py. Only update the README." in out
        assert "Also add a changelog entry." in out

    merged_with_uid, _ = _merge_consecutive_users([
        {**u1, "message_uid": "u1"},
        {**u2, "message_uid": "u2"},
        {**u3, "message_uid": "u3"},
    ])
    for out in (_build_verbatim_user_section(merged_with_uid), ContextCompressor._latest_user_task_snapshot(merged_with_uid)):
        assert "@url:https://example.com/spec Read this spec." in out
        assert "Stop, do not touch auth.py. Only update the README." in out
        assert "Also add a changelog entry." in out
        assert "--- Attached Context ---" not in out
        assert "Section 1 details." not in out
        assert "Section 2 details." not in out

    single_url_with_image = [{"role": "user", "content": u1["content"] + "\n@image:/tmp/shot.png"}]
    for out in (
        _build_verbatim_user_section(single_url_with_image),
        ContextCompressor._latest_user_task_snapshot(single_url_with_image),
    ):
        assert "@url:https://example.com/spec Read this spec." in out
        assert "@image:/tmp/shot.png" in out
        assert "--- Attached Context ---" not in out
        assert "Section 1 details." not in out
        assert "Section 2 details." not in out
