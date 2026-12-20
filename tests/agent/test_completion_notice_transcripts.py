"""Transcript references in the model-facing background batch notice."""

from pathlib import PurePosixPath, PureWindowsPath

import pytest

from agent.completion_notices.rendering import format_process_notification

_PREFIX = "Transcript path prefix (prepend to each transcript filename below): "
_FOOTER = "Full live transcript (complete tool/assistant trace): "


def _batch(paths):
    goals = [f"Inspect sample {i}\nKeep its full scope: " + "scope " * 150 for i in range(len(paths))]
    results = [
        {
            "task_index": i,
            "status": "success" if i % 2 else "completed",
            "summary": f"Answer {i}\nFull detail: " + "detail " * 350,
            "duration_seconds": i + 0.25,
            "api_calls": i + 1,
            "live_transcript": path,
        }
        for i, path in enumerate(paths)
    ]
    return {
        "type": "async_delegation",
        "delegation_id": "deleg_example",
        "is_batch": True,
        "group": "sample",
        "context": "Preserve this scope.",
        "toolsets": ["file"],
        "dispatched_at": 100,
        "completed_at": 120,
        "goals": goals,
        "results": results[::-1],
    }


def _without_transcripts(event):
    return {**event, "results": [{**result, "live_transcript": None} for result in event["results"]]}


@pytest.mark.parametrize("root", [PurePosixPath("/"), PureWindowsPath("C:/"), PureWindowsPath("//host/share/")])
def test_successful_batch_transcripts_roundtrip_without_changing_other_text(root, tmp_path):
    parent = root / tmp_path.name / "sample fixtures" / "subagent transcripts"
    files = [parent / f"task-{i}.log" for i in range(20)]
    paths = list(map(str, files))
    event = _batch(paths)

    text = format_process_notification(event)
    assert text is not None
    preamble, first_task, _ = text.partition("\n--- ✓ TASK 1/20:")
    assert first_task
    prefixes = [line.removeprefix(_PREFIX) for line in preamble.splitlines() if line.startswith(_PREFIX)]
    assert len(prefixes) == 1
    prefix = prefixes[0]
    names = [line.removeprefix(_FOOTER) for line in text.splitlines() if line.startswith(_FOOTER)]
    assert names == [file.name for file in files]
    assert [prefix + name for name in names] == paths
    expanded = text.replace(_PREFIX + prefix + "\n", "", 1).replace(_FOOTER, _FOOTER + prefix)
    assert len(text) < len(expanded)

    other_lines = [line for line in text.split("\n") if not line.startswith((_PREFIX, _FOOTER))]
    assert "\n".join(other_lines) == format_process_notification(_without_transcripts(event))


@pytest.mark.parametrize(
    "case",
    [
        "one", "short", "missing", "mixed", "mixed-drive", "relative", "multiline", "directory",
        "leading-space", "trailing-space", "failed", "truncated", "recovery",
        "handed-off", "orphaned", "unread-completion",
    ],
)
def test_other_batches_keep_original_transcript_lines(case, tmp_path):
    parent = PurePosixPath("/") / tmp_path.name / "sample fixtures" / "subagent transcripts"
    first, middle, last = [str(parent / f"task-{i}.log") for i in range(3)]
    path_cases = {
        "one": [first],
        "short": ["/x/task-0.log", "/x/task-1.log"],
        "missing": [first, None, last],
        "mixed": [first, str(parent.with_name(parent.name + " other") / "task-1.log"), last],
        "mixed-drive": [
            str(PureWindowsPath(f"{drive}:/") / tmp_path.name / "subagent transcripts" / f"task-{i}.log")
            for i, drive in enumerate("CDC")
        ],
        "relative": [first, "task-1.log", last],
        "multiline": [first, str(parent / "line\nbreak.log"), last],
        "directory": [first, f"{parent}/", last],
        "leading-space": [first, str(parent / " task-1.log"), last],
        "trailing-space": [first, str(parent / "task-1.log "), last],
    }
    paths = path_cases.get(case, [first, middle, last])
    event = _batch(paths)
    last_result_fields = {
        "failed": {"status": "failed", "error": "Sample refusal", "failure_reason": "content_policy_blocked"},
        "truncated": {"exit_reason": "max_iterations"},
        "handed-off": {"handed_off_processes": [
            {"session_id": "proc_example", "command": "example", "note": "Finish the sample"},
        ]},
        "orphaned": {"orphaned_processes": [
            {"session_id": "proc_orphan", "command": "orphan sample", "runtime_seconds": 4},
        ]},
        "unread-completion": {"unread_completions": [
            {"session_id": "proc_finished", "command": "finished sample", "exit_code": 1, "output_tail": "output"},
        ]},
    }
    event["results"][0].update(last_result_fields.get(case, {}))
    if case == "recovery":
        event.update(last_known_status="running", task_transcripts={0: paths[0]}, transcript_tails={0: "Recovered tail"})

    text = format_process_notification(event)
    assert text is not None
    assert _PREFIX not in text
    process_lines = {
        "handed-off": "Handed off to you: proc_example (example) — Finish the sample. "
                      "You own it now; its completion notice will arrive here.",
        "orphaned": "Child left 1 background process(es) running that were TERMINATED with it "
                    "(subagent process notices never reach you): proc_orphan `orphan sample` (4s). "
                    "Re-launch in this session anything you still need.",
        "unread-completion": "Child's process proc_finished `finished sample` finished (exit code 1) "
                             "but the child never read its result; output tail:\noutput",
    }
    if case in process_lines:
        assert f"\n{_FOOTER}{paths[-1]}\n{process_lines[case]}" in text
    for path in filter(None, paths):
        footer = f"\n{_FOOTER}{path}"
        assert footer in text
        text = text.replace(footer, "", 1)
    assert _FOOTER not in text
    assert text == format_process_notification(_without_transcripts(event))
