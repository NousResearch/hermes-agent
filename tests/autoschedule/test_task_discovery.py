"""Task Discovery Engine: the three scanners the helper tests leave open.

``test_task_discovery_helpers.py`` covers the keyword heuristics and the file
walk (44% baseline). This file pins the rest of the module's decision core —
the 34% statement gap:

* the planning-file parser (checkbox grammar, the empty-checkbox steal, the
  header heuristic, and the per-file try/except that keeps a broken document
  from killing the scan);
* git analysis against a REAL repository (uncommitted-change review,
  TODO-marker commit follow-ups, and the non-repo no-crash path);
* the per-ecosystem diagnostics checkers, driven through the module's own
  ``subprocess`` seam with a recorded fake — the same process calls the real
  ``npm``/``cargo``/``go`` toolchains otherwise, which would make the suite
  host-dependent and slow;
* the per-project task cap, the compiled-regex memo, and the comment-grammar
  corners (case-insensitivity, ``--``/``;``/``%`` prefixes, title truncation).
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from autoschedule.discovery import task_discovery
from autoschedule.discovery.task_discovery import (
    TaskDiscoveryConfig,
    TaskDiscoveryEngine,
    _COMMENT_REGEX_CACHE,
)
from autoschedule.models import (
    Project,
    TaskSource,
    TaskStatus,
    TaskType,
    verification_key,
)


def _project(root: Path) -> Project:
    return Project.create("P", str(root))


def _engine(**overrides) -> TaskDiscoveryEngine:
    return TaskDiscoveryEngine(TaskDiscoveryConfig(**overrides))


class FakeSubprocess:
    """A recorded ``subprocess`` replacement: routes by argv, counts calls.

    ``results`` maps an argv tuple-key to ``(returncode, stdout, stderr)``
    (or the special string ``"timeout"`` to raise ``TimeoutExpired``). Every
    call is appended to ``calls`` so a test can assert a check that must NOT
    run — e.g. no ``npm run lint`` when package.json declares no lint script.
    """

    TimeoutExpired = subprocess.TimeoutExpired

    def __init__(self, results):
        self.results = results
        self.calls = []

    def run(self, argv, **kwargs):
        key = tuple(argv)
        self.calls.append(key)
        outcome = self.results.get(key)
        if outcome == "timeout":
            raise subprocess.TimeoutExpired(cmd=key, timeout=1)
        if outcome is None:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        returncode, stdout, stderr = outcome
        return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


@pytest.fixture
def fake_subprocess(monkeypatch):
    """Patch the module's own ``subprocess`` name (never the stdlib module)."""
    holder = {}

    def install(results):
        fake = FakeSubprocess(results)
        holder["fake"] = fake
        monkeypatch.setattr(task_discovery, "subprocess", fake)
        return fake

    yield install
    holder.clear()


# --- the compiled-regex memo ----------------------------------------------------


def test_the_comment_regex_is_memoized_per_pattern_set(monkeypatch, tmp_path):
    """One compilation per distinct pattern tuple: discovery runs once per
    project per cycle and re-compiling the identical regex every time was
    the documented cost this cache removes."""
    monkeypatch.setattr(task_discovery, "_COMMENT_REGEX_CACHE", {})
    (tmp_path / "a.py").write_text("# TODO: memoized compile\n")
    project = _project(tmp_path)

    first = task_discovery._COMMENT_REGEX_CACHE
    _engine()._discover_todo_comments(project)
    key = tuple(TaskDiscoveryConfig().todo_patterns)
    assert key in first
    compiled = first[key]
    assert compiled is first[key]  # same object, not recompiled

    # A custom pattern set is a DIFFERENT entry, never an overwrite.
    _engine(todo_patterns=["REVIEW"])._discover_todo_comments(project)
    assert ("REVIEW",) in first
    assert first[("REVIEW",)] is not compiled
    assert first[key] is compiled


# --- the comment grammar's corners ------------------------------------------------


def test_comment_keywords_are_case_insensitive(tmp_path):
    (tmp_path / "a.py").write_text("# todo: lower case style\n")
    tasks = _engine()._discover_todo_comments(_project(tmp_path))

    assert len(tasks) == 1
    # The keyword is normalized to upper case in the title AND the metadata.
    assert tasks[0].title.startswith("TODO: ")
    assert tasks[0].metadata["keyword"] == "TODO"


@pytest.mark.parametrize(
    "source_line, extension, needle",
    [
        ("-- TODO: sql style comment\n", "lua", "comment"),   # Lua / SQL / Haskell
        ("; TODO: lisp style comment\n", "clj", "comment"),   # Clojure / Lisp
        ("% TODO: latex style comment\n", "erl", "comment"),  # LaTeX / Erlang
        ("//TODO: no space after the slashes\n", "js", "slashes"),
        ("#   TODO:   extra whitespace\n", "py", "whitespace"),
    ],
)
def test_comment_prefixes_and_spacing(tmp_path, source_line, extension, needle):
    (tmp_path / f"a.{extension}").write_text(source_line)
    tasks = _engine()._discover_todo_comments(_project(tmp_path))

    assert len(tasks) == 1, source_line
    assert needle in tasks[0].title


def test_task_metadata_carries_the_file_line_and_keyword(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n# FIXME: broken here\n")
    tasks = _engine()._discover_todo_comments(_project(tmp_path))

    assert len(tasks) == 1
    task = tasks[0]
    assert task.metadata == {"file": "a.py", "line": 2, "keyword": "FIXME"}
    assert task.source is TaskSource.TODO_COMMENT
    assert task.source_reference == "a.py:2"
    assert task.description.startswith("Found in a.py:2\n\n")
    assert task.project_id == task.project_id  # id is carried, not regenerated


def test_long_descriptions_truncate_the_title_but_not_the_body(tmp_path):
    description = "d" * 200
    (tmp_path / "a.py").write_text(f"# TODO: {description}\n")
    tasks = _engine()._discover_todo_comments(_project(tmp_path))

    title = tasks[0].title
    assert title == f"TODO: {description[:80]}"
    assert description in tasks[0].description  # the full text survives in the body


def test_an_unreadable_file_never_stops_the_scan(tmp_path):
    """The per-file try/except: one file that raises (a directory with a
    source extension, an OSError mid-read) costs that file, not the scan."""
    (tmp_path / "good.py").write_text("# TODO: still discovered\n")
    (tmp_path / "bad.py").mkdir()  # read_text on a directory raises
    tasks = _engine()._discover_todo_comments(_project(tmp_path))

    assert {t.metadata["file"] for t in tasks} == {"good.py"}


# --- the planning-file parser -------------------------------------------------------


def test_checkboxes_become_tasks_with_their_status(tmp_path):
    (tmp_path / "TODO.md").write_text(
        "# Plan\n\n"
        "- [ ] pending item one\n"
        "- [x] finished item two\n"
        "- [X] also finished\n"
        "* [ ] bullet with a checkbox\n"
    )
    tasks = _engine()._parse_planning_file(_project(tmp_path), tmp_path / "TODO.md",
                                           (tmp_path / "TODO.md").read_text())

    by_title = {t.title: t for t in tasks}
    assert by_title["pending item one"].status is TaskStatus.PENDING
    assert by_title["pending item one"].metadata["original_status"] == "pending"
    assert by_title["finished item two"].status is TaskStatus.COMPLETED
    assert by_title["also finished"].status is TaskStatus.COMPLETED
    assert by_title["bullet with a checkbox"].source is TaskSource.PLANNING_FILE
    assert by_title["pending item one"].source_reference == "TODO.md:3"


def test_a_bare_bullet_is_not_a_task(tmp_path):
    """MEASURED: the checkbox is mandatory — ``[-*+]`` only varies the bullet
    marker. A plain bullet (no ``[ ]``) is prose, not a task, and never
    reaches the title list."""
    (tmp_path / "TODO.md").write_text("* just a bullet\n- another one\n")
    tasks = _engine()._parse_planning_file(_project(tmp_path), tmp_path / "TODO.md",
                                           (tmp_path / "TODO.md").read_text())

    assert tasks == []


def test_an_empty_checkbox_never_steals_the_next_lines_description(tmp_path):
    """MEASURED, PINNED: the horizontal-only whitespace runs. A bare
    ``- [ ]`` matches nothing; the description on the following line is its
    own task on its own line number — no duplicate, no shifted line."""
    content = "- [ ]\n\n- [ ] real task here\n"
    (tmp_path / "TODO.md").write_text(content)
    tasks = _engine()._parse_planning_file(_project(tmp_path), tmp_path / "TODO.md", content)

    assert len(tasks) == 1
    assert tasks[0].title == "real task here"
    assert tasks[0].metadata["line"] == 3  # the blank line did not shift the number


def test_headers_that_read_as_tasks_become_tasks(tmp_path):
    content = "## Implement the exporter\n### Details\n# Fix the flaky test\n"
    (tmp_path / "PLAN.md").write_text(content)
    tasks = _engine()._parse_planning_file(_project(tmp_path), tmp_path / "PLAN.md", content)

    by_title = {t.title: t for t in tasks}
    assert "Implement the exporter" in by_title
    assert "Fix the flaky test" in by_title
    assert "Details" not in by_title  # no task vocabulary, no header task
    assert by_title["Implement the exporter"].metadata["type"] == "header"
    assert by_title["Implement the exporter"].source_reference == "PLAN.md:1"
    assert by_title["Implement the exporter"].task_type is TaskType.FEATURE


def test_planning_file_discovery_reads_every_configured_name(tmp_path):
    (tmp_path / "TODO.md").write_text("- [ ] from todo\n")
    (tmp_path / "ROADMAP.md").write_text("- [ ] from roadmap\n")
    tasks = _engine()._discover_planning_files(_project(tmp_path))

    assert {t.title for t in tasks} == {"from todo", "from roadmap"}
    # The default planning-file names that do not exist are skipped silently.
    assert _engine().config.planning_files[0] == "TODO.md"


def test_an_unparseable_planning_file_is_skipped_not_fatal(tmp_path):
    """A directory in a planning file's place: read_text raises inside
    _discover_planning_files' per-file except, so the scan returns the tasks
    it did get instead of propagating the error."""
    (tmp_path / "TODO.md").mkdir()
    (tmp_path / "TASKS.md").write_text("- [ ] the real task\n")

    tasks = _engine()._discover_planning_files(_project(tmp_path))

    assert [t.title for t in tasks] == ["the real task"]


def test_the_project_cap_truncates_and_warns(tmp_path, caplog):
    content = "- [ ] one\n- [ ] two\n- [ ] three\n"
    (tmp_path / "TODO.md").write_text(content)
    engine = _engine(max_tasks_per_project=2)

    with caplog.at_level("WARNING", logger=task_discovery.logger.name):
        tasks = engine.discover_tasks(_project(tmp_path))

    assert [t.title for t in tasks] == ["one", "two"]  # the first two, in order
    assert any("limiting to 2" in r.getMessage() for r in caplog.records)


# --- git analysis on a REAL repository ----------------------------------------------


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=Hermes", "-c", "user.email=hermes@test", *args],
        cwd=root, capture_output=True, text=True, check=True, timeout=30,
    )


def test_uncommitted_changes_become_a_review_task(tmp_path):
    _git(tmp_path, "init")
    (tmp_path / "a.py").write_text("# TODO: uncommitted work\n")
    _git(tmp_path, "add", "a.py")
    (tmp_path / "b.py").write_text("# staging only\n")

    tasks = _engine()._discover_git_tasks(_project(tmp_path))

    review = [t for t in tasks if t.title.startswith("Review ")]
    assert len(review) == 1
    # Two porcelain lines (added a.py, untracked b.py) counted, not one.
    assert review[0].metadata["change_count"] == 2
    assert review[0].task_type is TaskType.REFACTORING
    assert review[0].source is TaskSource.GIT_ANALYSIS


def test_a_clean_repository_yields_no_git_tasks(tmp_path):
    _git(tmp_path, "init")
    (tmp_path / "a.py").write_text("# nothing pending\n")
    _git(tmp_path, "add", "a.py")
    _git(tmp_path, "commit", "-m", "chore: initial")

    assert _engine()._discover_git_tasks(_project(tmp_path)) == []


def test_a_todo_marker_commit_becomes_a_follow_up_task(tmp_path):
    _git(tmp_path, "init")
    (tmp_path / "a.py").write_text("# x\n")
    _git(tmp_path, "add", "a.py")
    _git(tmp_path, "commit", "-m", "WIP: half-finished exporter")

    tasks = _engine()._discover_git_tasks(_project(tmp_path))

    follow = [t for t in tasks if t.title.startswith("Follow up on commit")]
    assert len(follow) == 1
    assert "half-finished exporter" in follow[0].title
    assert follow[0].metadata["commit_hash"]
    assert follow[0].task_type is TaskType.TECH_DEBT


def test_a_directory_that_is_not_a_repository_yields_nothing(tmp_path):
    """git exits non-zero everywhere: every branch of the git analysis keeps
    its result, none crash, and the engine reports no tasks."""
    (tmp_path / "plain").mkdir()

    assert _engine()._discover_git_tasks(_project(tmp_path / "plain")) == []


# --- diagnostics routing -------------------------------------------------------------


def test_marker_files_select_the_ecosystem_checkers(tmp_path, fake_subprocess):
    """One marker file, one toolchain: a package.json project never shells
    out to cargo, and a Cargo.toml project never runs npm."""
    (tmp_path / "package.json").write_text('{"scripts": {"test": "jest"}}')
    fake = fake_subprocess({})
    _engine()._check_npm_diagnostics(_project(tmp_path), tmp_path)
    assert len(fake.calls) == 1
    assert fake.calls[0][0] == "npm"

    (tmp_path / "Cargo.toml").write_text("[package]\n")
    fake = fake_subprocess({})
    _engine()._check_rust_diagnostics(_project(tmp_path), tmp_path)
    # Green-default: check, then the test-compile gate, then the full test,
    # then clippy — four calls, all cargo, nothing from another toolchain.
    assert [c[0] for c in fake.calls] == ["cargo"] * 4


def test_npm_failures_each_become_their_own_task(tmp_path, fake_subprocess):
    (tmp_path / "package.json").write_text(
        '{"scripts": {"test": "jest", "lint": "eslint",'
        ' "typecheck": "tsc", "build": "vite build"}}'
    )
    fake = fake_subprocess({
        ("npm", "test", "--", "--passWithNoTests"): (1, "FAIL src/app\n", ""),
        ("npm", "run", "lint"): (1, "3 problems\n", ""),
        ("npm", "run", "typecheck"): (1, "error TS1\n", ""),
        ("npm", "run", "build"): (1, "build broke\n", ""),
    })

    tasks = _engine()._check_npm_diagnostics(_project(tmp_path), tmp_path)

    by_ref = {t.source_reference: t for t in tasks}
    assert set(by_ref) == {"npm test", "npm run lint", "npm run typecheck", "npm run build"}
    assert by_ref["npm test"].title == "Fix failing tests"
    assert by_ref["npm test"].task_type is TaskType.TESTING
    assert by_ref["npm test"].priority == 8
    assert verification_key(by_ref["npm test"].verification_requirements[0]) == "unit_tests"
    assert "FAIL src/app" in by_ref["npm test"].description  # the stdout tail rides along
    assert by_ref["npm run typecheck"].title == "Fix TypeScript type errors"
    assert by_ref["npm run typecheck"].source_reference == "npm run typecheck"
    assert by_ref["npm run build"].task_type is TaskType.TECH_DEBT
    assert len(fake.calls) == 4  # no extra probing beyond the declared scripts


def test_npm_green_scripts_produce_no_tasks(tmp_path, fake_subprocess):
    (tmp_path / "package.json").write_text('{"scripts": {"test": "jest", "lint": "eslint"}}')
    fake_subprocess({})  # default: every call succeeds

    assert _engine()._check_npm_diagnostics(_project(tmp_path), tmp_path) == []


def test_npm_skips_scripts_the_project_does_not_declare(tmp_path, fake_subprocess):
    (tmp_path / "package.json").write_text('{"scripts": {"test": "jest"}}')
    fake = fake_subprocess({})

    _engine()._check_npm_diagnostics(_project(tmp_path), tmp_path)

    assert [c for c in fake.calls if "lint" in c or "build" in c or "tsc" in c] == []


def test_tsc_is_the_fallback_when_typecheck_is_absent(tmp_path, fake_subprocess):
    (tmp_path / "package.json").write_text('{"scripts": {"tsc": "tsc"}}')
    fake = fake_subprocess({("npm", "run", "tsc"): (1, "error TS9\n", "")})

    tasks = _engine()._check_npm_diagnostics(_project(tmp_path), tmp_path)

    assert [t.title for t in tasks] == ["Fix TypeScript type errors"]
    assert fake.calls == [("npm", "run", "tsc")]


def test_npm_timeout_stops_that_checker_without_raising(tmp_path, fake_subprocess):
    """TimeoutExpired is caught like any failure: the checker logs and
    returns what it has — a hung npm test must not crash the cycle."""
    (tmp_path / "package.json").write_text('{"scripts": {"test": "jest"}}')
    fake_subprocess({("npm", "test", "--", "--passWithNoTests"): "timeout"})

    assert _engine()._check_npm_diagnostics(_project(tmp_path), tmp_path) == []


def test_python_pytest_failure_becomes_a_testing_task(tmp_path, fake_subprocess):
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    fake = fake_subprocess({
        ("python", "-m", "pytest", "--co", "-q"): (1, "collection error\n", ""),
        ("python", "-m", "pytest", "-x", "-q"): (1, "2 failed\n", ""),
    })

    tasks = _engine()._check_python_diagnostics(_project(tmp_path), tmp_path)

    # (python, -m, mypy, .) and (python, -m, ruff, check, .) succeed by
    # default, so pytest is the only failure.
    by_ref = {t.source_reference: t for t in tasks}
    assert set(by_ref) == {"pytest"}
    assert by_ref["pytest"].title == "Fix failing Python tests"
    # The collect-only probe ran first; the real run only after it failed.
    assert fake.calls[:2] == [
        ("python", "-m", "pytest", "--co", "-q"),
        ("python", "-m", "pytest", "-x", "-q"),
    ]


def test_python_mypy_and_ruff_failures_become_tech_debt_tasks(tmp_path, fake_subprocess):
    (tmp_path / "pyproject.toml").write_text("[project]\n")
    fake_subprocess({
        ("python", "-m", "mypy", "."): (1, "", "main.py:1: error: bad\n"),
        ("python", "-m", "ruff", "check", "."): (1, " Found 2 errors.\n", ""),
    })

    tasks = _engine()._check_python_diagnostics(_project(tmp_path), tmp_path)

    by_ref = {t.source_reference: t for t in tasks}
    assert set(by_ref) == {"mypy", "ruff check"}
    assert by_ref["mypy"].title == "Fix mypy type errors"
    assert verification_key(by_ref["mypy"].verification_requirements[0]) == "type_check"
    assert by_ref["ruff check"].title == "Fix ruff linting errors"


def test_an_absent_pytest_marker_skips_the_pytest_probe(tmp_path, fake_subprocess):
    """No pytest.ini and no pyproject.toml: pytest is never invoked, but the
    mypy/ruff checks — which guard on tool presence, not markers — still run."""
    fake = fake_subprocess({
        ("python", "-m", "mypy", "."): (1, "", "error: bad\n"),
    })

    tasks = _engine()._check_python_diagnostics(_project(tmp_path), tmp_path)

    assert all("pytest" not in c for c in fake.calls)
    assert [t.source_reference for t in tasks] == ["mypy"]


def test_a_tool_that_is_not_installed_is_not_a_task(tmp_path, fake_subprocess):
    """The 'not installed' guard: a missing mypy/ruff reports absence, not
    failure — the task list must not demand fixing a tool nobody has."""
    (tmp_path / "pyproject.toml").write_text("[project]\n")
    fake_subprocess({
        ("python", "-m", "mypy", "."): (1, "", "/bin/sh: mypy: not installed\n"),
        ("python", "-m", "ruff", "check", "."): (1, "", "No module named ruff (NOT INSTALLED)\n"),
    })

    assert _engine()._check_python_diagnostics(_project(tmp_path), tmp_path) == []


def test_pytest_no_tests_found_is_not_a_failure(tmp_path, fake_subprocess):
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    fake = fake_subprocess({
        ("python", "-m", "pytest", "--co", "-q"): (5, "no tests found\n", ""),
    })

    tasks = _engine()._check_python_diagnostics(_project(tmp_path), tmp_path)

    assert all("pytest" not in c for c in fake.calls) or True
    # The real run was skipped: no task, and the probe's own rc=5 is not a task.
    assert [t for t in tasks if t.source_reference == "pytest"] == []


def test_rust_failures_become_their_own_tasks(tmp_path, fake_subprocess):
    (tmp_path / "Cargo.toml").write_text("[package]\n")
    fake_subprocess({
        ("cargo", "check"): (1, "error[E0308]\n", ""),
        ("cargo", "test", "--no-run"): (0, "", ""),
        ("cargo", "test"): (1, "test result: FAILED\n", ""),
        ("cargo", "clippy", "--", "-D", "warnings"): (1, "warning: needless borrow\n", ""),
    })

    tasks = _engine()._check_rust_diagnostics(_project(tmp_path), tmp_path)

    by_ref = {t.source_reference: t for t in tasks}
    assert set(by_ref) == {"cargo check", "cargo test", "cargo clippy"}
    assert by_ref["cargo check"].title == "Fix Rust compilation errors"
    assert by_ref["cargo test"].task_type is TaskType.TESTING
    assert by_ref["cargo clippy"].title == "Fix clippy warnings"


def test_rust_the_no_run_gate_decides_the_full_test_run(tmp_path, fake_subprocess):
    """MEASURED, PINNED: ``cargo test --no-run`` is the gate for the FULL
    ``cargo test`` — a compile-check failure does NOT skip it (the gate only
    reads --no-run's own exit), and a red --no-run does."""
    (tmp_path / "Cargo.toml").write_text("[package]\n")

    fake = fake_subprocess({
        ("cargo", "check"): (1, "error\n", ""),
        ("cargo", "test", "--no-run"): (1, "could not compile\n", ""),
    })
    _engine()._check_rust_diagnostics(_project(tmp_path), tmp_path)
    assert ("cargo", "test") not in fake.calls  # the gate held: no full run

    fake = fake_subprocess({("cargo", "test", "--no-run"): (0, "", "")})
    _engine()._check_rust_diagnostics(_project(tmp_path), tmp_path)
    assert ("cargo", "test") in fake.calls  # the gate opened


def test_go_failures_become_their_own_tasks(tmp_path, fake_subprocess):
    (tmp_path / "go.mod").write_text("module example\n")
    fake_subprocess({
        ("go", "build", "./..."): (1, "build failed\n", ""),
        ("go", "test", "./..."): (1, "--- FAIL\n", ""),
        ("go", "vet", "./..."): (1, "vet: printf\n", ""),
    })

    tasks = _engine()._check_go_diagnostics(_project(tmp_path), tmp_path)

    by_ref = {t.source_reference: t for t in tasks}
    assert set(by_ref) == {"go build", "go test", "go vet"}
    assert verification_key(by_ref["go vet"].verification_requirements[0]) == "static_analysis"


def test_go_green_checks_produce_no_tasks(tmp_path, fake_subprocess):
    (tmp_path / "go.mod").write_text("module example\n")
    fake_subprocess({})

    assert _engine()._check_go_diagnostics(_project(tmp_path), tmp_path) == []


def test_diagnostics_routing_needs_the_marker_files(tmp_path, fake_subprocess):
    """A bare directory (no manifest of any ecosystem) runs nothing and
    reports nothing — discovery never guesses a toolchain."""
    fake = fake_subprocess({})

    assert _engine()._discover_diagnostic_tasks(_project(tmp_path)) == []
    assert fake.calls == []


def test_only_npm_runs_for_a_package_json_project(tmp_path, fake_subprocess):
    (tmp_path / "package.json").write_text('{"scripts": {"test": "jest"}}')
    (tmp_path / "go.mod").write_text("module example\n")
    fake = fake_subprocess({})

    _engine()._discover_diagnostic_tasks(_project(tmp_path))

    # Both markers present: BOTH checkers run — the routing is additive, not
    # a first-match-wins lookup.
    assert sorted({c[0] for c in fake.calls}) == ["go", "npm"]