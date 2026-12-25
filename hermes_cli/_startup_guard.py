"""Boot-time version-consistency guard for hermes_cli (partial-upgrade skew).

The bug class this kills (kanban t_03f60cb6, after the 2026-12-24 v1.1.0 skew):
a half-applied upgrade leaves the installed ``hermes-agent`` distribution — or
the loaded compat module — older than the tree the calling code runs from, and
the first tool dispatch then fails deep inside the call stack with ``cannot
import name agent_job_prefix from hermes_cli._subprocess_compat``: long after
boot, far from the cause, and silent until a turn needs the symbol.
``hermes_cli.main`` calls :func:`verify_startup_version_consistency` once per
process, right after the stale-bytecode sweep:

* the imported ``hermes-agent`` distribution version must match the version
  the tree declares in ``pyproject.toml`` (what the calling code expects), and
* the required compat symbols (``agent_job_prefix`` plus the siblings the
  dispatch path imports at module level) must resolve on the loaded module.

On mismatch it raises :class:`StartupVersionSkew` naming the loaded module
path, the loaded version, and the expected version; the boot hook prints that
and exits 1. ``hermes update`` is exempt — it is the remedy and must run on a
skewed install.

Cheap by construction: one ``importlib.metadata`` lookup, one targeted read of
the tree's ``pyproject.toml`` (no scans), and ``getattr`` checks on a module
the dispatch path imports anyway. A missing distribution (bare source
checkout) skips the version leg — never break a legitimate single-version
install. Stdlib-only, like ``hermes_cli._startup_fast``.
"""

from __future__ import annotations

import importlib.metadata
import tomllib
from pathlib import Path

__all__ = [
    "COMPAT_MODULE",
    "DISTRIBUTION",
    "REQUIRED_COMPAT_SYMBOLS",
    "StartupVersionSkew",
    "evaluate_startup_version_consistency",
    "verify_startup_version_consistency",
]

DISTRIBUTION = "hermes-agent"
COMPAT_MODULE = "hermes_cli._subprocess_compat"
# Symbols the tool-dispatch path imports from the compat module at module
# level (tools/code_kernel.py, terminal_backends/local.py). A loaded module
# missing any of these is exactly the skew that produced the 2026-12-24
# dispatch failures.
REQUIRED_COMPAT_SYMBOLS = (
    "agent_job_prefix",
    "pid_exists_stdlib",
    "popen_detached",
    "split_command_line",
)


class StartupVersionSkew(RuntimeError):
    """The loaded hermes_cli does not match the version the calling code expects."""


def evaluate_startup_version_consistency(
    *,
    loaded_version: str | None,
    expected_version: str | None,
    module_path: str,
    compat_module_path: str,
    missing_symbols: list[str],
) -> str | None:
    """Pure comparison: the error message on skew, ``None`` when consistent.

    Injectable inputs so a unit test can simulate a mismatched version without
    touching the install. A ``None`` side skips the version leg — distribution
    metadata may be absent on a bare source checkout, and an unreadable
    ``pyproject.toml`` must not block boot.
    """
    problems: list[str] = []
    if (
        loaded_version is not None
        and expected_version is not None
        and loaded_version.strip() != expected_version.strip()
    ):
        problems.append(
            f"loaded {DISTRIBUTION} distribution version {loaded_version!r} "
            f"!= tree-declared {expected_version!r}"
        )
    if missing_symbols:
        problems.append(
            "loaded compat module is missing required symbol(s): "
            + ", ".join(missing_symbols)
        )
    if not problems:
        return None
    loaded_shown = (
        loaded_version
        if loaded_version is not None
        else "<distribution metadata absent>"
    )
    expected_shown = (
        expected_version
        if expected_version is not None
        else "<tree pyproject.toml unreadable>"
    )
    return (
        "hermes_cli startup version-consistency guard: partial-upgrade skew detected.\n"
        f"  loaded module:    {module_path}\n"
        f"  compat module:    {compat_module_path}\n"
        f"  loaded version:   {loaded_shown}\n"
        f"  expected version: {expected_shown}\n"
        + "\n".join(f"  - {problem}" for problem in problems)
        + "\nRe-run the update to bring the whole tree to the same version:\n"
        "    hermes update"
    )


def _loaded_distribution_version(distribution: str = DISTRIBUTION) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _tree_declared_version(project_root: Path) -> str | None:
    """The version the calling code expects: the tree's own ``pyproject.toml``.

    One targeted read of a known path — no scans. Malformed or absent file →
    ``None`` → the version leg is skipped rather than blocking boot.
    """
    try:
        with open(project_root / "pyproject.toml", "rb") as handle:
            data = tomllib.load(handle)
    except (OSError, ValueError, tomllib.TOMLDecodeError):
        return None
    version = (data.get("project") or {}).get("version")
    return str(version) if version else None


def _missing_compat_symbols() -> tuple[list[str], str]:
    import hermes_cli._subprocess_compat as compat

    missing = [name for name in REQUIRED_COMPAT_SYMBOLS if not hasattr(compat, name)]
    return missing, getattr(compat, "__file__", "<unknown>")


def verify_startup_version_consistency(
    *,
    project_root: str | Path | None = None,
    distribution: str = DISTRIBUTION,
) -> None:
    """Boot hook payload: raise :class:`StartupVersionSkew` on skew, silent on a clean install.

    ``project_root`` defaults to the checkout the loaded package lives in (the
    tree the calling code runs from); tests may pin it explicitly.
    """
    import hermes_cli
    from hermes_cli._startup_fast import project_root_str

    root = Path(project_root) if project_root is not None else Path(project_root_str())
    try:
        missing_symbols, compat_module_path = _missing_compat_symbols()
    except ImportError:
        # The compat module the dispatch path imports at module level cannot be
        # loaded at all — the oldest and loudest form of the skew.
        missing_symbols = list(REQUIRED_COMPAT_SYMBOLS)
        compat_module_path = "<compat module import failed>"
    message = evaluate_startup_version_consistency(
        loaded_version=_loaded_distribution_version(distribution),
        expected_version=_tree_declared_version(root),
        module_path=str(getattr(hermes_cli, "__file__", "<unknown>")),
        compat_module_path=compat_module_path,
        missing_symbols=missing_symbols,
    )
    if message:
        raise StartupVersionSkew(message)
