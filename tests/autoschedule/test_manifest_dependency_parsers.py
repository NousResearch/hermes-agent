"""The manifest DEPENDENCY PARSERS — what a dependency graph may contain.

`_analyze_dependencies` reads four manifest formats and merges them into one
`deps.direct` list. That list is not cosmetic: `_identify_risks` raises a
"High dependency count" risk at `len(deps.direct) > 50`, the planner ships it
as project context, and an agent reading it believes the graph. A parser that
reports the file's own SYNTAX as a dependency therefore manufactures both a
phantom risk and a missing real one.

MEASURED defect (confirmed by probe before this file existed): the two
LINE-BASED parsers — go.mod and requirements.txt — only filter a tiny blocklist
of prefixes, so ordinary files leak their own grammar:

  go.mod            -> 'require', ')', 'toolchain', 'exclude'  (4 phantoms)
                       and the SINGLE-LINE form
                       ``require github.com/stretchr/testify v1.8.4``
                       parsed to the literal 'require', silently DROPPING
                       github.com/stretchr/testify — a real module LOST.
  requirements.txt  -> '-r requirements-dev.txt', '-e .',
                       '--index-url https://pypi.org/simple',
                       'git+https://...#egg'   (pip DIRECTIVES, not packages)
                       and 'uvicorn[standard]' where 'uvicorn' was meant —
                       the extras bracket was never stripped, so the name
                       was wrong too.

package.json and Cargo.toml read dicts (`.keys()`) and were already correct;
the pyproject branch in the SAME method already strips extras with
``re.split(r"[<>=!~;\\[\\s]", ...)``, so the correct house style existed here
and the two line-based parsers simply did not use it. Regression pins for the
already-correct parsers are included so a fix cannot quietly break them.

The trailing half pins the FAIL-SAFE contract of every parser's ``except
Exception: pass`` arm: an unreadable manifest must not crash analysis and must
not report a phantom dependency. Each arm is driven the same portable way — a
DIRECTORY planted where the file is expected, so ``.exists()`` is True and
``.read_text()`` raises IsADirectoryError.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autoschedule.intelligence.project_intelligence import ProjectIntelligenceEngine
from autoschedule.models import Project


def _engine() -> ProjectIntelligenceEngine:
    return ProjectIntelligenceEngine()


def _project(root: Path, **ov) -> Project:
    kw = dict(project_id="p1", name="P", root_path=str(root))
    kw.update(ov)
    return Project(**kw)


def _write(root: Path, name: str, text: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / name).write_text(text, encoding="utf-8")


def _deps(root: Path) -> list[str]:
    return sorted(_engine().analyze_project(_project(root))["dependencies"].direct)


def _plant_dir(root: Path, name: str) -> None:
    """A DIRECTORY where a manifest is expected: exists() True, read_text() raises."""
    root.mkdir(parents=True, exist_ok=True)
    (root / name).mkdir(exist_ok=True)


# --- the go.mod block form -------------------------------------------------------------------


def test_go_mod_require_block_lists_each_module_once(tmp_path):
    """MEASURED: a ``require ( ... )`` block yields each MODULE PATH, and none of
    the block's own syntax. The shipped parser appended ``'require'`` for the
    opener and ``')'`` for the closer, so a normal go.mod reported two entries
    that are not dependencies at all."""
    _write(
        tmp_path,
        "go.mod",
        "module example.com/app\n\ngo 1.21\n\n"
        "require (\n\tgithub.com/gin-gonic/gin v1.9.0\n"
        "\tgithub.com/go-sql-driver/mysql v1.7.0\n"
        "\tgolang.org/x/text v0.12.0 // indirect\n)\n",
    )

    got = set(_deps(tmp_path))

    assert got == {
        "github.com/gin-gonic/gin",
        "github.com/go-sql-driver/mysql",
        "golang.org/x/text",
    }
    assert "require" not in got
    assert ")" not in got


def test_go_mod_single_line_require_reports_the_module_not_the_keyword(tmp_path):
    """MEASURED, REPORTED — the DATA-LOSS half of the defect. The single-line
    form ``require <module> <version>`` must report ``<module>``; the shipped
    parser reported the keyword ``'require'`` instead, so a real dependency was
    silently dropped and replaced by a literal."""
    _write(
        tmp_path,
        "go.mod",
        "module example.com/app\n\ngo 1.21\n\n"
        "require github.com/stretchr/testify v1.8.4\n",
    )

    got = _deps(tmp_path)

    assert "github.com/stretchr/testify" in got, (
        f"the single-line require form's module path was lost; got {got}"
    )
    assert "require" not in got


def test_go_mod_directives_are_not_dependencies(tmp_path):
    """MEASURED: ``module``, ``go``, ``toolchain`` and ``exclude`` announce the
    module or a constraint — they are not dependencies. The shipped parser
    emitted ``'toolchain'`` and ``'exclude'``."""
    _write(
        tmp_path,
        "go.mod",
        "module example.com/app\n\ngo 1.21\n\n"
        "toolchain go1.21.5\n\n"
        "exclude github.com/bad/pkg v1.0.0\n",
    )

    got = _deps(tmp_path)

    assert got == [], f"go.mod directives leaked into the dependency graph: {got}"


def test_go_mod_comments_are_not_dependencies(tmp_path):
    """MEASURED: ``//`` comments — both a trailing ``// indirect`` marker and a
    standalone comment line inside a ``require`` block — are not dependencies.
    The module paths survive the strip.

    The standalone form is what makes the strip LOAD-BEARING: with a trailing
    comment only, ``parts[0]`` is the module path whether or not the comment was
    stripped, so removing the strip would leave this test green and the contract
    unpinned. A standalone comment line would be appended as the literal "//"."""
    _write(
        tmp_path,
        "go.mod",
        "module example.com/app\n\n"
        "require (\n"
        "\t// core runtime dependencies\n"
        "\tgithub.com/gin-gonic/gin v1.9.0\n"
        "\tgolang.org/x/text v0.12.0 // indirect\n"
        ")\n",
    )

    got = _deps(tmp_path)

    assert got == ["github.com/gin-gonic/gin", "golang.org/x/text"]
    assert "//" not in got


def test_go_mod_unreadable_yields_no_dependencies(tmp_path):
    """MEASURED: the go.mod branch's fail-safe arm. An unreadable manifest must
    not crash ``analyze_project`` (every phase runs) and must not invent an
    entry. Driven by planting a DIRECTORY named go.mod, so ``.exists()`` is
    True and ``.read_text()`` raises IsADirectoryError."""
    _plant_dir(tmp_path, "go.mod")

    analysis = _engine().analyze_project(_project(tmp_path))

    assert analysis["dependencies"].direct == []


# --- the requirements.txt directives ----------------------------------------------------


def test_requirements_pip_directives_are_not_dependencies(tmp_path):
    """MEASURED: ``-r`` (include), ``-e`` (editable) and ``--index-url`` are
    instructions to pip, not packages. The shipped parser appended all three as
    dependencies."""
    _write(
        tmp_path,
        "requirements.txt",
        "# base\nfastapi>=0.100.0\n\n-r requirements-dev.txt\n-e .\n"
        "--index-url https://pypi.org/simple\n",
    )

    got = set(_deps(tmp_path))

    assert got == {"fastapi"}
    for directive in (
        "-r requirements-dev.txt",
        "-e .",
        "--index-url https://pypi.org/simple",
    ):
        assert directive not in got


def test_requirements_extras_are_stripped_from_the_name(tmp_path):
    """MEASURED, REPORTED — the wrong-name half of the defect.
    ``uvicorn[standard]==0.23.0`` must report ``uvicorn``; the shipped parser
    left the extras bracket in place, so the graph carried a name that matches
    no package on any index."""
    _write(tmp_path, "requirements.txt", "uvicorn[standard]==0.23.0\n")

    assert _deps(tmp_path) == ["uvicorn"]


def test_requirements_a_specifier_only_line_is_not_a_dependency(tmp_path):
    """MEASURED, REPORTED — the contract a mutation proved unpinned. A line that
    begins with a version SPECIFIER (``>=1.0``, ``===`` — a truncated or
    hand-edited requirements file) splits to an EMPTY package name. Appending it
    puts an empty-string "dependency" into the graph, which then inflates the
    dependency count that drives the maintenance risk.

    The empty-name guard is the only thing standing between that file and a
    phantom entry, and without this test removing the guard changed no
    observable: no other test in this file writes a specifier-first line."""
    _write(tmp_path, "requirements.txt", "requests\n>=1.0\n===2.0.0\n")

    got = _deps(tmp_path)

    assert got == ["requests"], f"an empty-string dependency leaked: {got}"


def test_requirements_vcs_and_url_requirements_are_not_dependencies(tmp_path):
    """MEASURED: a VCS/URL requirement is not a package name. The shipped parser
    appended ``git+https://github.com/psf/requests.git#egg``."""
    _write(
        tmp_path,
        "requirements.txt",
        "requests\ngit+https://github.com/psf/requests.git#egg=requests\n",
    )

    got = _deps(tmp_path)

    assert got == ["requests"], f"URL requirement leaked as a dependency: {got}"


def test_requirements_unreadable_yields_no_dependencies(tmp_path):
    """MEASURED: the requirements branch's fail-safe arm — an unreadable file
    contributes nothing and does not abort the other parsers."""
    _plant_dir(tmp_path, "requirements.txt")
    _write(
        tmp_path,
        "go.mod",
        "module example.com/app\n\nrequire (\n\tgithub.com/x/y v1.0.0\n)\n",
    )

    analysis = _engine().analyze_project(_project(tmp_path))

    assert analysis["dependencies"].direct == ["github.com/x/y"]


# --- the already-correct parsers are pinned -----------------------------------------------


def test_package_json_dependencies_still_parse(tmp_path):
    """MEASURED: package.json reads dicts, so it was already correct. Pinned so
    the line-based fix cannot regress it: both ``dependencies`` and
    ``devDependencies`` contribute, and the KEYS (not values) are the names."""
    _write(
        tmp_path,
        "package.json",
        '{"dependencies": {"express": "^4.18.0"},'
        ' "devDependencies": {"jest": "^29.0.0"}}\n',
    )

    got = set(_deps(tmp_path))

    assert got == {"express", "jest"}


def test_package_json_unreadable_yields_no_dependencies(tmp_path):
    """MEASURED: the package.json fail-safe arms (in both ``_detect_modules``
    and ``_analyze_dependencies``) — an unreadable file is silently skipped."""
    _plant_dir(tmp_path, "package.json")

    analysis = _engine().analyze_project(_project(tmp_path))

    assert analysis["dependencies"].direct == []
    assert analysis["architecture"].modules == []


def test_pyproject_dependencies_still_parse_and_strip_extras(tmp_path):
    """MEASURED: the pyproject branch in this same method ALREADY strips extras
    and version specifiers. Pinned as the house style the two line-based
    parsers were fixed to match — PEP 621 deps, optional-dependency groups,
    and the Poetry ``[tool.poetry.dependencies]`` layout."""
    _write(
        tmp_path,
        "pyproject.toml",
        '[project]\nname = "app"\ndependencies = [\n'
        '  "fastapi>=0.100",\n  "uvicorn[standard]==0.23.0",\n]\n\n'
        '[project.optional-dependencies]\ndev = ["pytest>=7"]\n\n'
        '[tool.poetry.dependencies]\nrequests = "^2.28"\n',
    )

    got = set(_deps(tmp_path))

    assert got == {"fastapi", "uvicorn", "pytest", "requests"}


def test_pyproject_unparseable_yields_no_dependencies(tmp_path):
    """MEASURED: the pyproject arm sets ``data = None`` on failure rather than
    raising, so an unparseable pyproject contributes nothing and does not stop
    the other parsers. The directory planted here also exercises the
    ``data is None`` branch, which a merely-invalid TOML file would not."""
    _plant_dir(tmp_path, "pyproject.toml")
    _write(tmp_path, "requirements.txt", "requests\n")

    analysis = _engine().analyze_project(_project(tmp_path))

    assert analysis["dependencies"].direct == ["requests"]


def test_cargo_toml_dependencies_still_parse(tmp_path):
    """MEASURED: Cargo.toml reads a dict, so it was already correct. Pinned
    against regression."""
    _write(
        tmp_path,
        "Cargo.toml",
        '[package]\nname = "app"\n\n[dependencies]\nserde = "1.0"\n'
        'tokio = { version = "1", features = ["full"] }\n',
    )

    got = set(_deps(tmp_path))

    assert got == {"serde", "tokio"}


def test_cargo_toml_unreadable_yields_no_dependencies(tmp_path):
    """MEASURED: the Cargo.toml fail-safe arm — an unreadable manifest
    contributes nothing, and the adjacent go.mod parser still runs, so one
    broken file cannot blank the whole dependency graph."""
    _plant_dir(tmp_path, "Cargo.toml")
    _write(
        tmp_path,
        "go.mod",
        "module example.com/app\n\nrequire (\n\tgithub.com/x/y v1.0.0\n)\n",
    )

    analysis = _engine().analyze_project(_project(tmp_path))

    assert analysis["dependencies"].direct == ["github.com/x/y"]


# --- the goal-mining fail-safe arms ------------------------------------------------------


def test_readme_unreadable_yields_no_goals(tmp_path):
    """MEASURED: the README goal arm's fail-safe — an unreadable README yields no
    goals and does not abort the ROADMAP scan that follows it."""
    _plant_dir(tmp_path, "README.md")
    _write(tmp_path, "ROADMAP.md", "## Goals\n- Ship the parser fix by Q1\n")

    goals = _engine().analyze_project(_project(tmp_path))["goals"]

    assert list(goals.short_term) == []


def test_readme_goals_are_mined_from_the_goal_section(tmp_path):
    """MEASURED: the positive half of the same contract, pinned here so the
    fail-safe test above cannot pass merely because goal mining never worked.
    A ``## Goals`` heading with long bullets lands in ``short_term``; short
    bullets and non-goal headings do not."""
    _write(
        tmp_path,
        "README.md",
        "# App\n\n## Usage\n- run it\n\n## Goals\n"
        "- Ship the dependency parser fix by Q1 2027\n"
        "- Raise manifest coverage above ninety percent\n",
    )

    goals = _engine().analyze_project(_project(tmp_path))["goals"]

    assert goals.short_term == [
        "Ship the dependency parser fix by Q1 2027",
        "Raise manifest coverage above ninety percent",
    ]


def test_roadmap_unreadable_yields_no_milestones(tmp_path):
    """MEASURED: the planning-file arm's fail-safe — an unreadable ROADMAP.md
    yields no milestones rather than crashing the analysis."""
    _plant_dir(tmp_path, "ROADMAP.md")

    goals = _engine().analyze_project(_project(tmp_path))["goals"]

    assert goals.milestones == []


def test_roadmap_milestones_are_mined(tmp_path):
    """MEASURED, REPORTED — the positive half of the same contract, needed
    because the fail-safe test above would otherwise be satisfiable by a
    milestone scraper that never extracted anything. A bullet with a due-word
    becomes a milestone tagged with its source file; a bullet without one does
    not."""
    _write(
        tmp_path,
        "ROADMAP.md",
        "## Milestones\n"
        "- Fix the go.mod parser by 2027-Q1\n"
        "- Consider a nicer README\n"
        "- Raise coverage target Q2\n",
    )

    milestones = _engine().analyze_project(_project(tmp_path))["goals"].milestones

    descriptions = [m["description"] for m in milestones]
    assert all(m["source"] == "ROADMAP.md" for m in milestones)
    assert descriptions == [
        "Fix the go.mod parser by 2027-Q1",
        "Raise coverage target Q2",
    ], f"milestone extraction mismatched: {descriptions}"


# --- the dependency count feeds the risk report -------------------------------------------


def test_phantom_dependencies_no_longer_inflate_the_risk_report(tmp_path):
    """MEASURED, REPORTED — the blast radius. ``_identify_risks`` raises
    'High dependency count' at ``len(deps.direct) > 50``, so phantom entries do
    not merely litter the list: they manufacture a risk about maintenance
    burden that does not exist. A go.mod whose ONLY real dependencies are three
    modules must not be reported as high dependency count, and the real three
    must be what the count is taken over."""
    _write(
        tmp_path,
        "go.mod",
        "module example.com/app\n\ngo 1.21\n\ntoolchain go1.21.5\n\n"
        "require (\n\tgithub.com/gin-gonic/gin v1.9.0\n"
        "\tgithub.com/go-sql-driver/mysql v1.7.0\n"
        "\tgolang.org/x/text v0.12.0 // indirect\n)\n\n"
        "require github.com/stretchr/testify v1.8.4\n\n"
        "exclude github.com/bad/pkg v1.0.0\n",
    )

    analysis = _engine().analyze_project(_project(tmp_path))
    risks = analysis["risk_factors"]

    assert sorted(analysis["dependencies"].direct) == [
        "github.com/gin-gonic/gin",
        "github.com/go-sql-driver/mysql",
        "github.com/stretchr/testify",
        "golang.org/x/text",
    ]
    assert not any("High dependency count" in r for r in risks), (
        f"a 4-module go.mod was reported as a high dependency count: {risks}"
    )
