"""Planning-file discovery: TASKS.md/ROADMAP.md/PLAN.md → tasks, via the
Markdown task-list and header patterns. Pure parsing over real fixture files —
the last major non-subprocess block in task_discovery.
"""

from __future__ import annotations

from pathlib import Path

from autoschedule.discovery.task_discovery import (
    TaskDiscoveryConfig,
    TaskDiscoveryEngine,
)
from autoschedule.models import Project, TaskSource, TaskStatus


def _project(root: Path) -> Project:
    return Project.create("P", str(root))


def _engine(**overrides) -> TaskDiscoveryEngine:
    return TaskDiscoveryEngine(TaskDiscoveryConfig(**overrides))


def _parse(engine, root: Path, content: str, name: str = "TASKS.md"):
    path = root / name
    path.write_text(content)
    return engine._parse_planning_file(_project(root), path, content)


# --- the checkbox task list ------------------------------------------------


def test_open_checkbox_is_pending(tmp_path):
    tasks = _parse(_engine(), tmp_path, "- [ ] Ship the exporter\n")

    assert len(tasks) == 1
    task = tasks[0]
    assert task.status is TaskStatus.PENDING
    assert task.source == TaskSource.PLANNING_FILE
    assert task.source_reference == "TASKS.md:1"
    assert "Ship the exporter" in task.title


def test_checked_box_is_completed_with_original_status_recorded(tmp_path):
    tasks = _parse(_engine(), tmp_path, "- [x] Ship the exporter\n")

    assert tasks[0].status is TaskStatus.COMPLETED
    assert tasks[0].metadata["original_status"] == "done"


def test_metadata_records_file_and_line(tmp_path):
    tasks = _parse(
        _engine(),
        tmp_path,
        "# Notes\n\n- [ ] First task\nsome prose\n- [ ] Second task\n",
    )

    by_title = {t.title: t for t in tasks}
    assert by_title["First task"].metadata["line"] == 3
    assert by_title["Second task"].metadata["line"] == 5
    assert by_title["First task"].metadata["file"] == "TASKS.md"


def test_blank_checkbox_is_skipped(tmp_path):
    """An empty checkbox used to STEAL the next item's description (doubled
    tasks) because the whitespace run crossed newlines; the fix pins it."""
    tasks = _parse(_engine(), tmp_path, "- [ ] \n- [ ]    \n- [ ] Real\n")

    assert len(tasks) == 1
    assert tasks[0].title == "Real"


# --- the headers -----------------------------------------------------------


def test_task_keyword_header_becomes_a_task(tmp_path):
    tasks = _parse(_engine(), tmp_path, "## Implement the cache layer\n")

    titles = [t.title for t in tasks]
    assert "Implement the cache layer" in titles
    header_task = next(t for t in tasks if t.title == "Implement the cache layer")
    assert header_task.metadata["type"] == "header"


def test_plain_header_is_not_a_task(tmp_path):
    tasks = _parse(_engine(), tmp_path, "## Changelog\n## Introduction\n")

    assert tasks == []


def test_checkbox_and_header_both_discover(tmp_path):
    content = "## Add the payments flow\n\n- [ ] wire the gateway\n"
    tasks = _parse(_engine(), tmp_path, content)

    titles = [t.title for t in tasks]
    assert "Add the payments flow" in titles
    assert "wire the gateway" in titles


# --- the file-level discovery ----------------------------------------------


def test_only_configured_planning_files_are_read(tmp_path):
    (tmp_path / "TASKS.md").write_text("- [ ] in tasks\n")
    (tmp_path / "NOTES.md").write_text("- [ ] in notes\n")
    engine = _engine()

    tasks = engine._discover_planning_files(_project(tmp_path))

    titles = [t.title for t in tasks]
    assert titles == ["in tasks"]


def test_operator_can_scan_an_extra_file(tmp_path):
    (tmp_path / "ROADMAP.md").write_text("- [ ] in roadmap\n")
    engine = _engine(planning_files=["ROADMAP.md"])

    tasks = engine._discover_planning_files(_project(tmp_path))

    assert [t.title for t in tasks] == ["in roadmap"]


def test_unreadable_file_does_not_block_the_rest(tmp_path):
    """The per-file debug-swallow contract: one bad file, others still read."""
    (tmp_path / "TASKS.md").write_bytes(b"\xff\xfe invalid utf-8 \xff")
    (tmp_path / "BACKLOG.md").write_text("- [ ] from backlog\n")
    engine = _engine()

    tasks = engine._discover_planning_files(_project(tmp_path))

    assert [t.title for t in tasks] == ["from backlog"]
