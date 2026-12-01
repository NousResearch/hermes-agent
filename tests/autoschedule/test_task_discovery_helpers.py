"""Task discovery: the keyword/priority/type heuristics and the file walk they
run on. The line-coverage baseline put this module at 44% — it is 987 lines of
which the helpers and the comment-scanner are the decision core, and the
scanner is where the iter-1 regex-bug lesson lives (a single `{1,2}` inside an
f-string shifted the capture groups and discovery returned zero). Proven on a
REAL fixture tree with REAL comment styles.
"""

from __future__ import annotations

from pathlib import Path

from autoschedule.discovery.task_discovery import (
    TaskDiscoveryConfig,
    TaskDiscoveryEngine,
)
from autoschedule.models import Project, TaskType


def _project(root: Path) -> Project:
    return Project.create("P", str(root))


def _engine(**overrides) -> TaskDiscoveryEngine:
    return TaskDiscoveryEngine(TaskDiscoveryConfig(**overrides))


# --- keyword/type/priority heuristics -------------------------------------


def test_keyword_to_task_type_covers_the_operator_vocabulary():
    engine = _engine()

    assert engine._keyword_to_task_type("BUG") is TaskType.BUG
    assert engine._keyword_to_task_type("FIXME") is TaskType.BUG
    assert engine._keyword_to_task_type("TODO") is TaskType.FEATURE
    assert engine._keyword_to_task_type("NOT_IMPLEMENTED") is TaskType.FEATURE
    assert engine._keyword_to_task_type("HACK") is TaskType.TECH_DEBT
    assert engine._keyword_to_task_type("XXX") is TaskType.TECH_DEBT
    assert engine._keyword_to_task_type("PLACEHOLDER") is TaskType.FEATURE
    # Unknown keywords are UNKNOWN, never guessed upward into a real type.
    assert engine._keyword_to_task_type("WHATEVER") is TaskType.UNKNOWN


def test_infer_task_type_reads_the_text_not_the_keyword():
    engine = _engine()

    assert engine._infer_task_type("fix the login crash") is TaskType.BUG
    assert engine._infer_task_type("implement a new exporter") is TaskType.FEATURE
    assert (
        engine._infer_task_type("cleanup and refactor routing") is TaskType.REFACTORING
    )
    assert engine._infer_task_type("write spec coverage") is TaskType.TESTING
    assert engine._infer_task_type("update the readme doc") is TaskType.DOCUMENTATION
    assert engine._infer_task_type("close the auth vulnerability") is TaskType.SECURITY
    assert engine._infer_task_type("ship the cd pipeline") is TaskType.DEPLOYMENT
    assert engine._infer_task_type("research alternatives") is TaskType.RESEARCH
    assert engine._infer_task_type("zzz nothing here") is TaskType.UNKNOWN


def test_priority_from_keyword_ranks_bugs_above_placeholders():
    engine = _engine()

    assert engine._estimate_priority_from_keyword("BUG") == 8
    assert engine._estimate_priority_from_keyword("TODO") == 6
    assert engine._estimate_priority_from_keyword("HACK") == 5
    assert engine._estimate_priority_from_keyword("PLACEHOLDER") == 4
    assert engine._estimate_priority_from_keyword("UNKNOWN") == 5


def test_priority_from_text_escalates_critical_and_blocks():
    engine = _engine()

    assert engine._estimate_priority_from_text("CRITICAL data loss in production") == 9
    assert engine._estimate_priority_from_text("this blocks the release") == 7
    assert engine._estimate_priority_from_text("implement the new view") == 5
    assert engine._estimate_priority_from_text("doc cleanup style") == 3


# --- the file walk over a REAL tree ---------------------------------------


def _write_tree(root: Path) -> None:
    src = root / "src"
    src.mkdir()
    (src / "app.py").write_text("# TODO: ship the exporter\n")
    (src / "util.js").write_text("// FIXME: handle the empty payload\n")
    (src / "lib.rs").write_text("/* HACK: temporary workaround */\n")
    (root / "README.md").write_text("# not a source file\n")
    venv = root / "node_modules"
    venv.mkdir()
    (venv / "bundled.py").write_text("# TODO: inside node_modules\n")


def test_iter_source_files_skips_excluded_dirs(tmp_path):
    _write_tree(tmp_path)
    engine = _engine()

    found = {
        p.name for p in engine._iter_source_files(tmp_path, ["node_modules"], 10**7)
    }

    # Only real source extensions, and never inside the excluded directory.
    assert found == {"app.py", "util.js", "lib.rs"}
    assert "bundled.py" not in found


def test_iter_source_files_respects_the_size_limit(tmp_path):
    _write_tree(tmp_path)
    (tmp_path / "big.py").write_text("# TODO: huge\n" + "x" * 5000)
    engine = _engine()

    tiny = {p.name for p in engine._iter_source_files(tmp_path, ["node_modules"], 128)}

    assert "big.py" not in tiny
    assert "app.py" in tiny


# --- the comment scanner on the same tree ---------------------------------


def test_todo_comments_are_discovered_across_comment_styles(tmp_path):
    """The iter-1 regression, as a positive control: //, # and /* */ styles ALL
    discover — the doubled-brace regex keeps comment_prefix as group(1)."""
    _write_tree(tmp_path)
    (tmp_path / "extra.sh").write_text("# HACK: shell hack here\n")
    engine = _engine()

    tasks = engine._discover_todo_comments(_project(tmp_path))

    found = {t.title.split(":", 1)[1].strip() for t in tasks}
    assert "ship the exporter" in found
    assert "handle the empty payload" in found
    # Block comments keep the closing marker (the regex is line-oriented):
    # discovered correctly, with the artifact visible rather than trimmed.
    assert "temporary workaround */" in found
    assert "shell hack here" in found


def test_todo_comment_types_and_priorities_map_from_the_keyword(tmp_path):
    (tmp_path / "a.py").write_text("# TODO: add the thing\n# FIXME: broken now\n")
    engine = _engine()

    tasks = {
        t.title.split(":", 1)[0]: t
        for t in engine._discover_todo_comments(_project(tmp_path))
    }

    assert tasks["TODO"].task_type is TaskType.FEATURE
    assert tasks["FIXME"].task_type is TaskType.BUG


def test_noise_comments_are_not_tasks(tmp_path):
    (tmp_path / "a.py").write_text("# TODO: x\n# TODO:\n")
    engine = _engine()

    tasks = engine._discover_todo_comments(_project(tmp_path))

    # A one-character description and an empty one are both noise.
    assert len(tasks) == 0


def test_discover_tasks_respects_the_scan_switches(tmp_path):
    _write_tree(tmp_path)
    engine = _engine(
        scan_todo_comments=False,
        scan_planning_files=False,
        scan_git=False,
        scan_diagnostics=False,
    )

    tasks = engine.discover_tasks(_project(tmp_path))

    # Every source switched off means nothing discovered — OFF means OFF.
    assert tasks == []
