"""Background completion notices must not leak the shell wrapper's control markers.

Regression (2026-12-21 investigation): a background completion notification carried
``__HERMES_PIPE_<id>__0 0__HERMES_PIPE_<id>__`` and ``__HERMES_CWD_<id>__...`` lines in
plain text. The foreground ``execute()`` strips those wrapper lines via ``_parse_cwd_marker``;
the background buffer never did, and ``format_process_notification`` embedded the raw output
into the agent's context.
"""

from agent.completion_notices.rendering import format_process_notification

_BASE = {"type": "completion", "session_id": "proc_abc", "command": "hf download x", "exit_code": 0}


def _notice(output: str) -> str:
    return format_process_notification({**_BASE, "output": output})


def test_completion_notice_strips_wrapper_control_markers():
    out = (
        "Downloading model...\n"
        "__HERMES_PIPE_ceafbb489df2__0 0__HERMES_PIPE_ceafbb489df2__\n"
        "__HERMES_CWD_ceafbb489df2__/home/franck/Projects__HERMES_CWD_ceafbb489df2__\n"
    )
    notice = _notice(out)
    assert "__HERMES_" not in notice
    assert "Downloading model..." in notice


def test_completion_notice_keeps_markerless_output_unchanged():
    out = "shard-18.parquet\nall good"
    notice = _notice(out)
    assert "Output:\nshard-18.parquet\nall good]" in notice


def test_completion_notice_strips_the_cwd_fallback_marker_family():
    out = "done\n__HERMES_CWDFB_ceafbb489df2__/home/franck__HERMES_CWDFB_ceafbb489df2__\n"
    notice = _notice(out)
    assert "__HERMES_" not in notice
    assert "done" in notice


def test_completion_notice_keeps_an_incomplete_marker_pair():
    # A truncated buffer ends mid-marker: only complete pairs are control artifacts.
    out = "done\n__HERMES_CWD_ceafbb489df2__/truncated"
    notice = _notice(out)
    assert "__HERMES_CWD_ceafbb489df2__/truncated" in notice


def test_completion_notice_strips_markers_before_the_subagent_trim():
    # The subagent path keeps only the output's last 600 characters; a marker at the tail
    # must not survive the trim into the parent's context.
    out = "x" * 700 + "\n__HERMES_CWD_ceafbb489df2__/home/franck__HERMES_CWD_ceafbb489df2__\n"
    notice = format_process_notification(
        {**_BASE, "output": out, "owner_task_id": "sa-deadbeef", "task_id": "sa-deadbeef"}
    )
    assert "__HERMES_" not in notice
