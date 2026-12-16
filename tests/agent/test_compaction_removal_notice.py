"""Compaction names content it removed without implying that user quotes are facts."""

import json
from unittest.mock import patch

import pytest

from agent.context_compressor import (
    COMPRESSED_SUMMARY_METADATA_KEY, ContextCompressor, HISTORICAL_TASK_HEADING,
    _NO_USER_TASK_SENTINEL, _summarize_tool_result,
)
from agent.media_input import VIDEO_GROUP_LABEL_PREFIX


def _summary(turns, mode="lean", path="fallback"):
    with patch("agent.context_compressor.get_model_context_length", return_value=100_000):
        compressor = ContextCompressor(model="test/model", quiet_mode=True, tail_mode=mode)
        _ = compressor.context_length
    compressor._session_id = "test-session"
    if path == "fallback":
        return compressor._build_static_fallback_summary(turns)
    body = f"{HISTORICAL_TASK_HEADING}\n{_NO_USER_TASK_SENTINEL}\n\n## Goal\nSummary."
    with patch.object(compressor, "_call_summary_llm", return_value=body):
        return compressor._generate_summary(turns)


@pytest.mark.parametrize("path", ["fallback", "model"])
def test_removal_notice_names_pruned_outputs_and_skills_without_inventing_other_losses(path):
    turns = [{"role": "tool", "content": _summarize_tool_result(
        name, json.dumps(args), "BODY_BYTES " * 100,
    )} for name, args in (("terminal", {"command": "echo done"}),
                         ("skill_view", {"name": "example-skill"}))]
    summary = _summary(turns, path=path)
    notice = summary.split("\nRemoved from context: ", 1)[1]
    assert notice == (
        "older tool outputs replaced by stubs, skill bodies replaced by reload markers; "
        "quoted user text records what was said, not verified fact."
    )
    assert len("Removed from context: " + notice) <= 300
    assert "BODY_BYTES" not in summary
    assert "Removed from context:" not in _summary(turns, mode="legacy", path=path)


@pytest.mark.parametrize(("turns", "removed"), [
    ([{"role": "user", "content": "Please continue."}], ""),
    ([{"role": "assistant", "content": "Done.", "reasoning": "private draft"}], "reasoning"),
    ([{"role": "assistant", "content": "Done.", "reasoning_content": "draft"}], "reasoning"),
    ([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "synthetic-image"}}]}], "older images"),
    ([{"role": "tool", "content": "[screenshot removed to save context]"}], "older images"),
    ([{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "AAAA", "format": "mp3"}}]}], "older audio/video"),
    ([{"role": "user", "content": [
        {"type": "text", "text": f"{VIDEO_GROUP_LABEL_PREFIX}clip.mp4 | 1 frame; with audio]"},
        {"type": "image_url", "image_url": {"url": "synthetic-frame"}},
        {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "mp3"}},
    ]}], "older audio/video"),
    ([{"role": "tool", "content": "[audio omitted: removed at context compaction; file at /" + "a" * 220 + ".mp3]"}], "older audio/video"),
    ([{"role": "user", "content": "[video omitted: removed at context compaction; file at clip.mp4]"}], "older audio/video"),
])
def test_removal_notice_only_names_classes_present_in_the_region(turns, removed):
    summary = _summary(turns)
    if not removed:
        assert "Removed from context:" not in summary
    else:
        notice = summary.split("\nRemoved from context: ", 1)[1]
        assert notice == f"{removed}; quoted user text records what was said, not verified fact."


def test_removal_notice_stays_under_300_chars_with_all_classes():
    turns = [
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "synthetic-image"}},
            {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "mp3"}},
        ]},
        {"role": "assistant", "content": "", "reasoning": "private draft", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": '{"command": "echo done"}'}},
            {"id": "c2", "type": "function", "function": {"name": "skill_view", "arguments": '{"name": "example-skill"}'}},
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": "BODY_BYTES " * 100},
        {"role": "tool", "tool_call_id": "c2", "content": "SKILL_BODY " * 100},
    ]
    notice = _summary(turns).split("\nRemoved from context: ", 1)[1]
    assert notice == (
        "older tool outputs replaced by stubs, reasoning, older images, older audio/video, "
        "skill bodies replaced by reload markers; quoted user text records what was said, not verified fact."
    )
    assert len("Removed from context: " + notice) <= 300


def test_compress_names_unpruned_tool_outputs_passed_via_summary_view(tmp_path, monkeypatch):
    """compress() feeds unpruned originals via summary_view and archives after; the notice still names tool stubs."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "read them"}]
    for i in range(16):
        cid = f"call_{i}"
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": f"f{i}.py"})}}
        ]})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": f"line {i}\n" + "x" * 12_000})
    msgs += [{"role": "assistant", "content": "all read"}, {"role": "user", "content": "now summarize"}]

    with patch("agent.context_compressor.get_model_context_length", return_value=200_000):
        compressor = ContextCompressor(model="test/model", quiet_mode=True, protect_first_n=2, protect_last_n=4)
    compressor._session_id = "test-session"
    body = f"{HISTORICAL_TASK_HEADING}\n{_NO_USER_TASK_SENTINEL}\n\n## Goal\nRead the files."
    with patch.object(compressor, "_call_summary_llm", return_value=body):
        compressed = compressor.compress(msgs, current_tokens=compressor.threshold_tokens + 1)

    summary_rows = [m for m in compressed if m.get(COMPRESSED_SUMMARY_METADATA_KEY)]
    assert len(summary_rows) == 1
    assert (
        "\nRemoved from context: older tool outputs replaced by stubs; "
        "quoted user text records what was said, not verified fact."
    ) in summary_rows[0]["content"]


def test_an_echoed_previous_notice_is_replaced_not_repeated():
    from agent.compaction_removal_notice import with_removal_notice
    from agent.context_compressor import _PRUNED_TOOL_PLACEHOLDER

    class _Lean:
        tail_mode = "lean"

    echoed = "## Goal\nwork\n\nRemoved from context: reasoning; quoted user text records what was said, not verified fact."
    out = with_removal_notice(echoed, [{"role": "tool", "content": _PRUNED_TOOL_PLACEHOLDER}], _Lean())
    assert out.count("Removed from context:") == 1
    assert "older tool outputs replaced by stubs" in out and out.startswith("## Goal\nwork")


def test_multimodal_tool_rows_live_and_stripped_do_not_emit_tool_stubs():
    from agent.audio_eviction_policy import strip_stale_audio_and_video
    from agent.context_compressor import _strip_images_from_tool_msg

    live_image = {"role": "tool", "content": {
        "_multimodal": True,
        "content": [
            {"type": "text", "text": "Captured viewport screenshot for dashboard " + "x" * 220},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 300}},
        ],
        "text_summary": "Dashboard screenshot (250 chars)",
    }}
    live_audio = {"role": "tool", "content": {
        "_multimodal": True,
        "content": [
            {"type": "text", "text": "[Audio attached at: /clips/call.mp3 | 12s] " + "x" * 220},
            {"type": "input_audio", "input_audio": {"data": "AAAA" * 80, "format": "mp3"}},
        ],
        "text_summary": "Audio clip from call.mp3",
    }}
    live_video = {"role": "tool", "content": {
        "_multimodal": True,
        "content": [
            {"type": "text", "text": "[Video Read: /clips/demo.mp4 | 10s] " + "x" * 220},
            {"type": "text", "text": f"{VIDEO_GROUP_LABEL_PREFIX}/clips/demo.mp4 | 1 frame; with audio]"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + "B" * 300}},
            {"type": "input_audio", "input_audio": {"data": "BBBB" * 80, "format": "mp3"}},
        ],
        "text_summary": "Video clip from demo.mp4",
    }}
    list_image = {"role": "tool", "content": [
        {"type": "text", "text": "Screenshot context " + "y" * 220},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "C" * 300}},
    ]}
    list_video = {"role": "tool", "content": [
        {"type": "text", "text": "[Video Read: /clips/list.mp4] " + "z" * 220},
        {"type": "text", "text": f"{VIDEO_GROUP_LABEL_PREFIX}/clips/list.mp4 | 1 frame]"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + "D" * 300}},
    ]}

    anchor = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "synthetic-anchor"}}]}
    stripped_audio = strip_stale_audio_and_video([live_audio, anchor])[0]
    stripped_video = strip_stale_audio_and_video([live_video, anchor])[0]
    stripped_list_video = strip_stale_audio_and_video([list_video, anchor])[0]
    stripped_multimodal_image = _strip_images_from_tool_msg(live_image)
    stripped_list_image = _strip_images_from_tool_msg(list_image)
    assert stripped_multimodal_image is not None and stripped_list_image is not None

    for row, expected in (
        (live_image, "older images"),
        (list_image, "older images"),
        (stripped_multimodal_image, "older images"),
        (stripped_list_image, "older images"),
        (live_audio, "older audio/video"),
        (live_video, "older audio/video"),
        (stripped_audio, "older audio/video"),
        (stripped_video, "older audio/video"),
        (stripped_list_video, "older audio/video"),
    ):
        notice = _summary([row]).split("\nRemoved from context: ", 1)[1]
        assert notice == f"{expected}; quoted user text records what was said, not verified fact."
