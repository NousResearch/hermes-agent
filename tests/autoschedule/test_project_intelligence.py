"""The project-intelligence detection layer — architecture pattern, layers,
modules, entry points, communication patterns, constraints, goals, and the
risk/opportunity heuristics. The baseline put this module at 59%; it feeds the
project context every resolver reads, and it is pure filesystem logic, so every
branch is reachable on a tmp_path tree.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from autoschedule.intelligence.project_intelligence import (
    ProjectIntelligenceConfig,
    ProjectIntelligenceEngine,
)
from autoschedule.models import Project


def _engine(**cfg) -> ProjectIntelligenceEngine:
    return ProjectIntelligenceEngine(ProjectIntelligenceConfig(**cfg))


def _project(root: Path, **ov) -> Project:
    project = Project.create("P", str(root))
    project.languages.extend(ov.pop("languages", []))
    project.frameworks.extend(ov.pop("frameworks", []))
    project.detected_capabilities.extend(ov.pop("capabilities", []))
    for key, value in ov.items():
        setattr(project, key, value)
    return project


def _tree(root: Path, *dirs: str) -> Path:
    for name in dirs:
        (root / name).mkdir(parents=True, exist_ok=True)
    return root


def _file(root: Path, rel: str, content: str = "x") -> Path:
    """Write a file under *root* and return the ROOT (not the file).

    The helper's contracts must match: `_tree` returns the root too, so
    callers treat them alike. Returning the path here made every caller pass
    the FILE as the project root.
    """
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return root


def _pattern(engine, root: Path, project: Project | None = None) -> str:
    return engine._detect_architecture_pattern(root, project or _project(root))


# --- the architecture pattern -----------------------------------------------------------


def test_a_bare_directory_is_a_monolith(tmp_path):
    assert _pattern(_engine(), _tree(tmp_path)) == "monolith"


def test_a_services_directory_is_microservices(tmp_path):
    assert _pattern(_engine(), _tree(tmp_path, "services")) == "microservices"
    assert _pattern(_engine(), _tree(tmp_path, "microservices")) == "microservices"


def test_a_modules_directory_is_modular(tmp_path):
    assert _pattern(_engine(), _tree(tmp_path, "modules")) == "modular"


def test_a_packages_directory_is_modular_not_monorepo(tmp_path):
    """MEASURED, REPORTED — a dead branch. The modular check (`modules` OR
    `packages`) runs BEFORE the monorepo check (`packages` OR `apps`), so a
    project with `packages` can NEVER read 'monorepo'. Only a project with
    `apps` and WITHOUT `packages` can."""
    assert _pattern(_engine(), _tree(tmp_path, "packages")) == "modular"
    assert _pattern(_engine(), _tree(tmp_path, "packages", "apps")) == "modular"


def test_an_apps_directory_is_a_monorepo(tmp_path):
    assert _pattern(_engine(), _tree(tmp_path, "apps")) == "monorepo"


def test_three_or_more_layers_is_layered(tmp_path):
    assert _pattern(_engine(), _tree(tmp_path, "domain", "core", "api")) == "layered"


def test_one_layer_is_not_layered(tmp_path):
    assert _pattern(_engine(), _tree(tmp_path, "api")) == "monolith"


def test_a_canonical_clean_architecture_reads_as_layered(tmp_path):
    """MEASURED, REPORTED — the clean check is unreachable for a real clean
    architecture. The four canonical directories (domain, application,
    infrastructure, interfaces) are ALL in the layer list, so
    `len(layers) >= 3` fires first and the project reads 'layered'. The clean
    branch only fires when the clean dirs happen not to sum to three layers
    (e.g. domain + application = 2)."""
    engine = _engine()
    root = _tree(tmp_path, "domain", "application", "infrastructure", "interfaces")

    assert _pattern(engine, root) == "layered"
    # The same project DOES satisfy the clean predicate, so the classification
    # and the detector disagree.
    assert engine._detect_layers(root) == [
        "application",
        "domain",
        "infrastructure",
    ]


def test_clean_is_reachable_with_two_clean_dirs(tmp_path):
    engine = _engine()
    root = _tree(tmp_path, "domain", "application")

    assert _pattern(engine, root) == "clean"


def test_a_features_directory_is_feature_based(tmp_path):
    assert _pattern(_engine(), _tree(tmp_path, "features")) == "feature-based"


def test_features_with_three_layers_is_layered(tmp_path):
    """MEASURED: the layered check comes before the feature-based check, so a
    project that has both reads 'layered'."""
    engine = _engine()
    root = _tree(tmp_path, "features", "domain", "core", "api")

    assert _pattern(engine, root) == "layered"


# --- the layer detector ------------------------------------------------------------------


def test_layers_are_directories_not_files(tmp_path):
    _file(tmp_path, "domain", "not a directory")

    assert _engine()._detect_layers(tmp_path) == []


def test_the_layer_list_is_detected_in_declaration_order(tmp_path):
    root = _tree(tmp_path, "api", "presentation", "domain")

    layers = _engine()._detect_layers(root)

    # The detection order follows the module's own list, not the filesystem.
    assert layers == ["presentation", "domain", "api"]


def test_an_unlisted_directory_is_not_a_layer(tmp_path):
    root = _tree(tmp_path, "totally-unrelated")

    assert _engine()._detect_layers(root) == []


# --- the module detector --------------------------------------------------------------------


def test_module_directories_are_listed_with_their_prefix(tmp_path):
    """MEASURED, REPORTED: `path.iterdir()` returns filesystem order, NOT sorted
    order — the list is not deterministic, so any exact-sequence assertion here
    would be flaky."""
    root = _tree(tmp_path, "modules/a", "modules/b")

    assert sorted(_engine()._detect_modules(root)) == ["modules/a", "modules/b"]


def test_hidden_entries_and_files_inside_a_module_dir_are_skipped(tmp_path):
    root = _tree(tmp_path, "modules/visible")
    (root / "modules" / ".hidden").mkdir()
    (root / "modules" / "notes.txt").write_text("x")

    assert _engine()._detect_modules(root) == ["modules/visible"]


def test_a_python_package_directory_is_a_module(tmp_path):
    root = _tree(tmp_path, "pkg")
    _file(root, "pkg/__init__.py")

    assert _engine()._detect_modules(root) == ["pkg"]


def test_a_directory_with_a_pyproject_is_a_module(tmp_path):
    root = _tree(tmp_path, "tool")
    _file(root, "tool/pyproject.toml", "[project]\nname='t'\n")

    assert _engine()._detect_modules(root) == ["tool"]


def test_npm_workspaces_as_a_list_and_a_dict(tmp_path):
    root = _tree(tmp_path)
    _file(root, "package.json", json.dumps({"workspaces": ["ws1", "ws2"]}))
    assert _engine()._detect_modules(root) == ["ws1", "ws2"]

    other = _tree(tmp_path.parent / "other-tmp" / "root")
    other.mkdir(parents=True)
    _file(other, "package.json", json.dumps({"workspaces": {"packages": ["p1"]}}))
    assert _engine()._detect_modules(other) == ["p1"]


def test_a_corrupt_package_json_yields_no_npm_modules(tmp_path):
    """MEASURED, REPORTED: the whole workspaces read is inside `except Exception:
    pass`, so a corrupt package.json simply contributes NO modules rather than
    failing the analysis."""
    root = _tree(tmp_path)
    _file(root, "package.json", "{not json")

    assert _engine()._detect_modules(root) == []


# --- the entry-point detector ----------------------------------------------------------------


def test_python_entry_point_files_are_detected(tmp_path):
    root = _file(tmp_path, "main.py")
    _file(root, "cli.py")

    assert _engine()._detect_entry_points(root, _project(root)) == ["main.py", "cli.py"]


def test_pyproject_scripts_are_entry_points(tmp_path):
    root = _file(
        tmp_path,
        "pyproject.toml",
        '[project]\nname="p"\n[project.scripts]\nmycli = "p.cli:main"\n',
    )

    assert _engine()._detect_entry_points(root, _project(root)) == ["mycli"]


def test_a_corrupt_pyproject_contributes_no_entry_points(tmp_path):
    root = _file(tmp_path, "pyproject.toml", "this is not toml {{{")

    assert _engine()._detect_entry_points(root, _project(root)) == []


def test_npm_main_and_a_dict_bin_are_entry_points(tmp_path):
    root = _file(
        tmp_path,
        "package.json",
        json.dumps({"main": "lib/index.js", "bin": {"a": "bin/a.js", "b": "bin/b.js"}}),
    )

    assert _engine()._detect_entry_points(root, _project(root)) == [
        "lib/index.js",
        "a",
        "b",
    ]


def test_an_npm_string_bin_is_one_entry_point(tmp_path):
    root = _file(tmp_path, "package.json", json.dumps({"bin": "solo-cli"}))

    assert _engine()._detect_entry_points(root, _project(root)) == ["solo-cli"]


def test_go_entry_points_come_from_cmd_at_any_depth(tmp_path):
    _file(tmp_path, "cmd/svc/main.go")

    assert _engine()._detect_entry_points(tmp_path, _project(tmp_path)) == [
        "cmd/svc/main.go"
    ]


def test_java_entry_points_match_at_any_depth(tmp_path):
    _file(tmp_path, "deep/nested/Main.java")

    assert _engine()._detect_entry_points(tmp_path, _project(tmp_path)) == [
        "deep/nested/Main.java"
    ]


# --- the communication detector ------------------------------------------------------------


def test_a_rest_framework_is_rest(tmp_path):
    root = _tree(tmp_path)

    assert "REST" in _engine()._detect_communication(
        root, _project(root, frameworks=["fastapi"])
    )


def test_an_unrelated_framework_is_not_rest(tmp_path):
    root = _tree(tmp_path)

    assert (
        _engine()._detect_communication(root, _project(root, frameworks=["qt"])) == []
    )


def test_graphql_is_deduplicated_across_both_sources(tmp_path):
    """MEASURED: a graphql FRAMEWORK plus a graphql FILE yields two entries that
    collapse into one — `list(set(comm))` is the last statement."""
    root = _file(tmp_path, "schema.graphql")

    comm = _engine()._detect_communication(
        root, _project(root, frameworks=["graphql", "apollo"])
    )

    assert comm.count("GraphQL") == 1


def test_a_graphql_file_alone_is_graphql(tmp_path):
    root = _file(tmp_path, "api/schema.graphql")

    assert _engine()._detect_communication(root, _project(root)) == ["GraphQL"]


def test_a_proto_file_is_grpc(tmp_path):
    root = _file(tmp_path, "api/service.proto")

    assert _engine()._detect_communication(root, _project(root)) == ["gRPC"]


def test_aws_reads_as_websockets(tmp_path):
    """MEASURED, REPORTED — a substring false positive. The check is
    `"ws" in str(fw).lower()`, so 'aws' (which contains 'ws') is classified as
    a WebSockets project. Any framework whose name contains 'ws' — 'aws',
    'viewswift', 'newsroom' — reports a real-time channel it does not use."""
    root = _tree(tmp_path)

    comm = _engine()._detect_communication(root, _project(root, frameworks=["aws"]))

    assert "WebSockets" in comm


def test_a_message_queue_capability_is_detected(tmp_path):
    root = _tree(tmp_path)

    assert "Message Queue" in _engine()._detect_communication(
        root, _project(root, capabilities=["kafka"])
    )


# --- constraints -----------------------------------------------------------------------------


def test_technical_constraints_come_from_the_languages(tmp_path):
    engine = _engine()
    project = _project(_tree(tmp_path), languages=["python", "typescript", "rust"])

    constraints = engine._analyze_constraints(project)

    assert constraints.technical == [
        "Python version compatibility",
        "TypeScript strict mode",
        "Rust edition compatibility",
    ]


def test_a_manifest_mentioning_the_word_version_is_a_constraint(tmp_path):
    root = _file(tmp_path, "go.mod", "module x\n// version 1\n")
    engine = _engine()

    assert (
        "Version constraints in go.mod"
        in engine._analyze_constraints(_project(root)).technical
    )


def test_business_constraints_from_the_license_and_contributing(tmp_path):
    root = _tree(tmp_path)
    _file(root, "LICENSE")
    _file(root, "CONTRIBUTING.md")
    engine = _engine()

    constraints = engine._analyze_constraints(_project(root))

    assert constraints.business == [
        "Open source license compliance",
        "Contribution guidelines",
    ]


def test_security_constraints_from_the_detected_capabilities(tmp_path):
    engine = _engine()
    project = _project(
        _tree(tmp_path), capabilities=["api", "authentication", "database"]
    )

    assert engine._analyze_constraints(project).security == [
        "Authentication and authorization required",
        "Data protection and privacy",
    ]


def test_performance_and_compatibility_constraints(tmp_path):
    engine = _engine()

    rt = engine._analyze_constraints(
        _project(_tree(tmp_path), capabilities=["realtime"])
    )
    assert rt.performance == ["Low latency requirements"]

    fe = engine._analyze_constraints(
        _project(_tree(tmp_path), capabilities=["frontend"])
    )
    assert fe.compatibility == ["Cross-browser compatibility"]


def test_no_constraints_for_a_bare_project(tmp_path):
    constraints = _engine()._analyze_constraints(_project(_tree(tmp_path)))

    assert constraints.technical == []
    assert constraints.business == []
    assert constraints.security == []
    assert constraints.performance == []
    assert constraints.compatibility == []


# --- goals -------------------------------------------------------------------------------------


def test_goals_come_from_a_readme_section(tmp_path):
    root = _file(
        tmp_path,
        "README.md",
        "# Proj\n\n## Goals\n- ship the exporter by Q2\n- reduce failures\n\n## Notes\n- ignored\n",
    )
    engine = _engine()

    assert engine._analyze_goals(_project(root)).short_term == [
        "ship the exporter by Q2",
        "reduce failures",
    ]


def test_the_first_readme_wins(tmp_path):
    root = _file(tmp_path, "README.md", "## Goals\n- from markdown\n")
    _file(root, "README.rst", "## Goals\n- from rst\n")
    engine = _engine()

    assert engine._analyze_goals(_project(root)).short_term == ["from markdown"]


def test_a_short_goal_line_is_dropped(tmp_path):
    root = _file(tmp_path, "README.md", "## Goals\n- too short\n")
    engine = _engine()

    assert engine._analyze_goals(_project(root)).short_term == []


def test_milestones_come_from_a_roadmap_file(tmp_path):
    """MEASURED: a list item followed by a PLAIN line yields ONE milestone
    spanning both lines — the regex runs from a '-'/'*' item up to the next
    list item, heading, or end of file."""
    root = _file(
        tmp_path,
        "ROADMAP.md",
        "- ship the exporter by Q2\nwith the empty-input path\n- reduce failures\n",
    )
    engine = _engine()

    assert engine._analyze_goals(_project(root)).milestones == [
        {
            "description": "ship the exporter by Q2\nwith the empty-input path",
            "source": "ROADMAP.md",
        }
    ]


def test_the_second_list_item_is_swallowed_by_the_first(tmp_path):
    """MEASURED, REPORTED — a real defect. The terminator
    `(?:\\n[-*]|\\n##|\\Z)` is CONSUMED as part of the first match, so
    `re.findall` resumes scanning at the '\\n' that precedes the next item — and
    a milestone must start with '-'/'*'. The SECOND item of a roadmap is
    therefore swallowed: a two-item roadmap yields ONE milestone, and the last
    item of any roadmap is unreachable. Only a trailing PLAIN line is captured,
    and only for the FIRST item."""
    root = _file(
        tmp_path,
        "ROADMAP.md",
        "- ship the exporter by Q2\n- ship the docs by Q3\n- reduce failures\n",
    )
    engine = _engine()

    assert engine._analyze_goals(_project(root)).milestones == [
        {"description": "ship the exporter by Q2", "source": "ROADMAP.md"}
    ]


def test_a_roadmap_without_a_list_item_yields_no_milestones(tmp_path):
    """MEASURED: the regex requires a leading '-' or '*', so a plain sentence is
    not a milestone at all."""
    root = _file(tmp_path, "PLAN.md", "We will ship the exporter by Q2.\n")
    engine = _engine()

    assert engine._analyze_goals(_project(root)).milestones == []


def test_the_description_is_truncated_to_two_hundred(tmp_path):
    root = _file(tmp_path, "VISION.md", "- " + "x" * 400 + " by Q2\n")
    engine = _engine()

    assert (
        len(engine._analyze_goals(_project(root)).milestones[0]["description"]) == 200
    )


# --- the risk and opportunity heuristics ----------------------------------------------------------


def test_risks_flag_a_complex_monolith(tmp_path):
    engine = _engine()
    project = _project(
        _tree(tmp_path), capabilities=["api", "auth", "cache", "queue", "db", "web"]
    )

    risks = engine._identify_risks(
        project, {"architecture": type("A", (), {"pattern": "monolith"})()}
    )

    assert "Complex monolith - consider modularization" in risks


def test_the_documented_capability_gaps_are_all_risks(tmp_path):
    engine = _engine()
    project = _project(_tree(tmp_path))

    risks = engine._identify_risks(project, {"architecture": None})

    assert "No testing capability detected" in risks
    assert "No documentation capability detected" in risks
    assert "No CI/CD pipeline detected" in risks


def test_the_matching_capabilities_are_not_risks(tmp_path):
    engine = _engine()
    project = _project(
        _tree(tmp_path),
        capabilities=["testing", "documentation", "ci-cd"],
    )

    risks = engine._identify_risks(project, {"architecture": None})

    assert "No testing capability detected" not in risks
    assert "No documentation capability detected" not in risks
    assert "No CI/CD pipeline detected" not in risks


def test_high_dependency_count_is_a_risk(tmp_path):
    engine = _engine()
    deps = type("D", (), {"direct": list(range(60))})()
    project = _project(_tree(tmp_path))

    risks = engine._identify_risks(project, {"dependencies": deps})

    assert "High dependency count (60) - maintenance burden" in risks


def test_authentication_required_but_not_detected(tmp_path):
    engine = _engine()
    project = _project(_tree(tmp_path), capabilities=["api"])
    constraints = type(
        "C", (), {"security": ["Authentication and authorization required"]}
    )()

    risks = engine._identify_risks(project, {"constraints": constraints})

    assert "Authentication required but not detected in capabilities" in risks


def test_the_monolith_opportunity_and_the_capability_opportunities(tmp_path):
    engine = _engine()
    project = _project(_tree(tmp_path))

    opportunities = engine._identify_opportunities(
        project, {"architecture": type("A", (), {"pattern": "monolith"})()}
    )

    for expected in (
        "Consider extracting services for scalability",
        "Add automated testing",
        "Set up CI/CD pipeline",
        "Add project documentation",
        "Add Docker support for consistent deployments",
    ):
        assert expected in opportunities


def test_the_typescript_migration_opportunity(tmp_path):
    engine = _engine()
    project = _project(_tree(tmp_path), languages=["javascript"])

    assert "Consider migrating to TypeScript" in engine._identify_opportunities(
        project, {}
    )


# --- analyze_project and the context ----------------------------------------------------------


def test_analyze_project_assembles_every_section(tmp_path):
    engine = _engine()
    project = _project(
        _tree(tmp_path, "modules/a"), capabilities=["testing"], languages=["python"]
    )

    analysis = engine.analyze_project(project)

    assert analysis["architecture"].pattern == "modular"
    assert analysis["dependencies"] is not None
    assert analysis["constraints"] is not None
    assert analysis["goals"] is not None
    assert "risk_factors" in analysis
    assert "opportunities" in analysis


def test_a_disabled_section_stays_none(tmp_path):
    """MEASURED, REPORTED: `analyze_architecture=False` leaves the key at None —
    it is not removed, so consumers must distinguish None from an empty result."""
    engine = _engine(analyze_architecture=False)

    assert engine.analyze_project(_project(_tree(tmp_path)))["architecture"] is None


def test_the_context_carries_the_project_identity(tmp_path):
    engine = _engine()
    project = _project(
        _tree(tmp_path),
        languages=["python"],
        frameworks=["django"],
        capabilities=["api"],
    )

    ctx = engine.get_project_context_for_task(project, None)

    assert ctx["project_id"] == project.project_id
    assert ctx["languages"] == ["python"]
    assert ctx["frameworks"] == ["django"]
    assert ctx["capabilities"] == ["api"]
    assert ctx["root_path"] == project.root_path
