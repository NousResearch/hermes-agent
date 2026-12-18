"""Compaction keeps a skill reference file's path, and keeps a steer's words.

- A ``skill_view`` called with ``file_path`` is pruned to a marker that names that file in the reload call.
- Markers stored before this change (no ``file_path``) still parse.
- A mid-turn steer row is the user's own words in the out-of-band marker: they are quoted, the marker is not.
- Background-process notices (heartbeat and completion shapes) are not quoted as user words.
"""

import json

from agent.context_compressor import (
    _build_verbatim_user_section,
    collect_ghosted_skill_refs,
    _extract_pruned_skill_names,
    _extract_pruned_skill_refs,
    _reinject_pruned_skill_markers,
    _skill_pruned_marker,
    _summarize_tool_result,
)
from session_rules.turns import STEER_MARKER_CLOSE, STEER_MARKER_OPEN

OLD_MARKER = "[SKILL_PRUNED: content lost in compression; reload with skill_view(name='demo-skill')]"
REF_MARKER = (
    "[SKILL_PRUNED: content lost in compression; "
    "reload with skill_view(name='demo-skill', file_path='references/guide.md')]"
)


def _pair(call_id, name, file_path=None):
    args = {"name": name, **({"file_path": file_path} if file_path else {})}
    return [
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": call_id, "type": "function",
            "function": {"name": "skill_view", "arguments": json.dumps(args)}}]},
        {"role": "tool", "tool_call_id": call_id, "content": "x" * 3000},
    ]


def test_marker_without_file_path_is_the_original_text():
    assert _skill_pruned_marker("demo-skill") == OLD_MARKER


def test_compacted_skill_view_with_file_path_reloads_that_file():
    stub = _summarize_tool_result(
        "skill_view", json.dumps({"name": "demo-skill", "file_path": "references/guide.md"}), "x" * 3000)
    assert REF_MARKER in stub
    refs = collect_ghosted_skill_refs(_pair("c1", "demo-skill", "references/guide.md"))
    assert refs == [("demo-skill", "references/guide.md")]
    out = _reinject_pruned_skill_markers("## Goal\nwork", refs)
    assert "reload with skill_view(name='demo-skill', file_path='references/guide.md')" in out


def test_skill_and_its_reference_files_are_separate_entries_and_deduplicated():
    turns = (_pair("c1", "demo-skill") + _pair("c2", "demo-skill", "references/a.md")
             + _pair("c3", "demo-skill", "references/a.md"))
    assert collect_ghosted_skill_refs(turns) == [("demo-skill", None), ("demo-skill", "references/a.md")]
    out = _reinject_pruned_skill_markers("body", collect_ghosted_skill_refs(turns))
    assert out.count("[SKILL_PRUNED:") == 2


def test_old_format_marker_still_parses():
    assert _extract_pruned_skill_refs(OLD_MARKER) == [("demo-skill", None)]
    assert _extract_pruned_skill_names(OLD_MARKER + " " + REF_MARKER) == ["demo-skill"]
    assert _extract_pruned_skill_refs(REF_MARKER) == [("demo-skill", "references/guide.md")]
    # An old marker already in a summary is not re-added, and a bare name still works.
    assert _reinject_pruned_skill_markers("x " + OLD_MARKER, ["demo-skill"]).count("[SKILL_PRUNED:") == 1


def _user(text):
    return {"role": "user", "content": text}


def test_steer_row_inner_text_is_quoted_and_marker_is_not():
    steer = f"{STEER_MARKER_OPEN}\nuse the smaller mesh instead\n{STEER_MARKER_CLOSE}"
    section = _build_verbatim_user_section([_user("first request"), _user(steer)])
    assert "> use the smaller mesh instead" in section
    assert "OUT-OF-BAND" not in section
    assert "first request" in section


def test_background_notices_are_not_quoted():
    rows = [
        _user("real words"),
        _user("[Background process proc_ab12 heartbeat #3 — still running after 120s]"),
        _user("[IMPORTANT: 2 background processes completed. Results follow.]"),
        _user("[important: 12 Background Processes completed.]"),
        _user("[IMPORTANT: Background process proc_1 completed normally (exit code 0).]"),
    ]
    section = _build_verbatim_user_section(rows)
    assert "real words" in section
    assert "proc_" not in section and "background process" not in section.lower().split("(every real")[0]
