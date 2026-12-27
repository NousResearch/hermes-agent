"""Which checks a diff needs, and on which files: the changed-files scope of ``scripts/check``
and ``scripts/pre_push.py``.

A guard runs on the changed files only when its verdict for a file depends on that file alone.
It runs on the whole tree when its own code, its baseline or a file it reads for every verdict
changed (``full_guard_triggers``), or when too many files changed for an argv. Guards with no
per-file form run whole, or are skipped when nothing they judge changed (``select_fast_guards``).
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from hermes_agent.compat.paths import current_path
from scripts.check_bootstrap_entries import in_scope as _bootstrap_entries_reads
from scripts.check_detached_spawns import (
    SCAN_ROOT_FILES as _DETACHED_ROOT_FILES,
    SCAN_TREES as _DETACHED_TREES,
    SKIP_PARTS as _DETACHED_SKIP_PARTS,
)
from scripts.check_dotenv_readers import EXCLUDED_TOP_DIRS as _DOTENV_EXCLUDED
from scripts.ci.check_dockerfile_downloads import matches_dockerfile

JS_EXTS = frozenset({".js", ".jsx", ".cjs", ".mjs", ".ts", ".tsx", ".cts", ".mts"})
PATH_ARG_LIMIT = 500
# Mirrors ALL_ROOTS in scripts/check-windows-footguns.py so scoped footguns match `--all` scope.
FOOTGUN_ROOTS = (
    "hermes_cli",
    "gateway",
    "tools",
    "browser",
    "speech",
    "approval",
    "bots",
    "terminal_backends",
    "cron",
    "agent",
    "plugins",
    "scripts",
    "acp_adapter",
)
# Every path whose change re-judges the compat shims as a whole (MOVES, the required names, the
# generator, the generated .gitattributes block, the startup-file list in pyproject.toml).
_SHIMS_INPUTS = ("hermes_agent/compat/", "scripts/move/generate_shims.py", ".gitattributes", "pyproject.toml")


def footgun_py_files(paths: list[str]) -> list[str]:
    """The changed files the whole-tree footgun scan reads: Python sources (``.py``, ``.pyw``,
    ``.pyi``) under its roots."""
    prefixes = tuple(current_path(top) + "/" for top in FOOTGUN_ROOTS)
    return [rel for rel in paths if rel.startswith(prefixes) and rel.endswith((".py", ".pyw", ".pyi"))]


def detached_spawn_py_files(py_files: list[str]) -> list[str]:
    prefixes = tuple(current_path(tree) + "/" for tree in _DETACHED_TREES)
    root_files = {current_path(name) for name in _DETACHED_ROOT_FILES}
    out: list[str] = []
    for rel in py_files:
        if rel not in root_files and not rel.startswith(prefixes):
            continue
        path = Path(rel)
        if _DETACHED_SKIP_PARTS.intersection(path.parts) or path.name.startswith("test_"):
            continue
        out.append(rel)
    return out


def dotenv_py_files(py_files: list[str]) -> list[str]:
    """The changed files the whole-tree dotenv-readers scan would read (its own walk rules)."""
    return [
        rel for rel in py_files
        if not any(part in _DOTENV_EXCLUDED or part.startswith(".") for part in Path(rel).parts[:-1])
    ]


def _state_db_allowlisted(root: Path) -> set[str]:
    """Sources ``scripts/ci/state_db_access_allowlist.tsv`` names: the backend-imports guard checks
    every entry is still needed, so a change to one re-runs it whole."""
    try:
        text = (root / "scripts/ci/state_db_access_allowlist.tsv").read_text(encoding="utf-8-sig")
    except OSError:
        return set()
    rows = (line.split("\t", 1)[0].strip() for line in text.splitlines())
    return {row for row in rows if row and not row.startswith("#")}


def full_guard_triggers(changed: list[str], py_files: list[str], existing_sorted: list[str],
                        root: Path | None = None) -> dict[str, bool]:
    """Guards whose config/definition/scale changed enough to require their full-repo run."""
    too_many_py = len(py_files) > PATH_ARG_LIMIT
    changed_set = set(changed)
    # A deleted or renamed-away path may be one of a guard's configured scan roots, which only its
    # whole-tree run checks still exist (a moved root would otherwise drop out of the scan unseen).
    gone = bool(changed_set - set(existing_sorted))
    allowlisted = _state_db_allowlisted(root) if root is not None else set()
    return {
        "shebangs": len(existing_sorted) > PATH_ARG_LIMIT or "scripts/check_bash_shebangs.py" in changed_set,
        "footguns": too_many_py or "scripts/check-windows-footguns.py" in changed_set,
        "detached-spawns": too_many_py or "scripts/check_detached_spawns.py" in changed_set,
        "config-writers": too_many_py or gone or "scripts/check_config_yaml_writers.py" in changed_set,
        "config-readers": too_many_py or gone or "scripts/check_config_yaml_readers.py" in changed_set,
        "profile-create-entry": too_many_py or "scripts/check_profile_create_entry.py" in changed_set,
        "install-root": too_many_py
        or bool(
            changed_set
            & {
                "pyproject.toml",
                ".gitattributes",
                "scripts/install_root_lint.py",
                "scripts/install_root_lint_baseline.json",
            }
        ),
        "packaged-imports": too_many_py
        or "pyproject.toml" in changed_set
        or "scripts/check_packaged_imports.py" in changed_set
        or any(Path(p).name == "__init__.py" for p in changed),
        "backend-imports": too_many_py
        or bool(changed_set & allowlisted)
        or any(
            p.startswith("persistence/")
            or p
            in {
                "persistence_assembly.py",
                "hermes_state_loop_guard.py",
                "tools/session_search_tool.py",
                "scripts/ci/check_backend_imports.py",
                "scripts/ci/state_db_access_allowlist.tsv",
            }
            for p in changed
        ),
        "lazy-deps": too_many_py or "scripts/ci/check_lazy_deps_imports.py" in changed_set,
        "shims": too_many_py or any(p.startswith(_SHIMS_INPUTS) for p in changed),
        "dotenv-readers": too_many_py
        or bool(changed_set & {"scripts/check_dotenv_readers.py", current_path("hermes_cli/dotenv_parser.py")}),
    }


def select_fast_guards(
    changed: list[str],
    *,
    full_shebangs: bool = False,
    extra_full: Iterable[str] = (),
) -> list[str]:
    """Whole-tree guards a diff needs: the ones it can affect, plus ``extra_full`` (triggered)."""
    guards: list[str] = ["case-collisions"]
    has_py = any(p.endswith(".py") for p in changed)
    has_ts = any(Path(p).suffix in JS_EXTS for p in changed)
    tools_prefix = current_path("tools") + "/"
    if has_py or has_ts:
        guards.append("health")
    if full_shebangs or "scripts/check_bash_shebangs.py" in changed:
        guards.append("shebangs")
    if any(p.startswith(tools_prefix) or p == "scripts/check_tool_discovery.py" for p in changed):
        guards.append("tool-discovery")
    # Whether a module must bootstrap depends on which other files start it, so it has no per-file form.
    if any(_bootstrap_entries_reads(p) or p == "scripts/check_bootstrap_entries.py" for p in changed):
        guards.append("bootstrap-entries")
    if any(
        (p.startswith("tests/") and Path(p).name.startswith("test_") and p.endswith(".py"))
        or p == "scripts/ci/check_os_marker_fakes.py"
        for p in changed
    ):
        guards.append("os-marker-fakes")
    if any(matches_dockerfile(p) or p == "scripts/ci/check_dockerfile_downloads.py" for p in changed):
        guards.append("dockerfile-downloads")
    if any(
        Path(p).name == "AGENTS.md"
        or p.endswith("subdirectory_hints.py")
        or p == "scripts/ci/check_agents_md_size.py"
        for p in changed
    ):
        guards.append("agents-md")
    if any(
        (p.startswith("apps/desktop/src/") and Path(p).suffix in {".css", ".ts", ".tsx", ".mts"})
        or p
        in {
            "apps/desktop/DESIGN.md",
            "scripts/desktop_design_tokens_baseline.json",
            "scripts/check_desktop_design_tokens.py",
        }
        for p in changed
    ):
        guards.append("desktop-design-tokens")
    for name in extra_full:
        if name not in guards:
            guards.append(name)
    return guards


RUFF_SUFFIXES = (".py", ".pyi", ".ipynb")


def ruff_needs_full(changed: list[str]) -> bool:
    """Ruff judges each file alone, unless the config, the pinned version (pyproject) or an ignore
    file (which decides what its discovery reaches) moved."""
    names = {"pyproject.toml", "ruff.toml", ".ruff.toml", ".gitignore", ".ignore"}
    return any(Path(p).name in names for p in changed) or "scripts/code_health/ruff_runner.py" in changed
