"""The isolated environment a checkout's test suite runs under.

Activation builds it beside the checkout's install state, and CI builds it the
same way. It carries the locked project dependencies plus the ``dev`` and
``test`` groups. It is a side environment
(``ensure_project_environment``), never the selected application generation:
test-only dependencies must not enter PM facts or anything that ships.

The project itself is never installed into it: the suite imports the checkout
it runs from (its working directory leads ``sys.path``). So every checkout of a
data root whose lock, manifest, extras and interpreter match shares ONE
generation in ``installs/test-environments/gen-<identity>``, built once under a
per-identity lock and never written again; each checkout's own state folder
keeps only its selection. Ten worktrees on one lockfile build it once. Where
that sharing is not provably isolated (``pm.operations._poolable``) the checkout
keeps a private environment instead.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from pm.environments import install_state_dir, installs_root

NAME = "test-environment"
# The default developer environment includes the app's normal features.
# CI lanes pass their wider provider matrix explicitly.
DEFAULT_TEST_EXTRAS = ("all",)
GROUPS = ("dev", "test")
# Optional pm packages a checkout's developers run; user installs never request them.
DEVELOPER_TOOLS = ("just",)


def developer_tools(pinned: Sequence[str]) -> list[str]:
    """The developer tools this lockfile pins; an older lockfile without one still installs."""
    return [name for name in DEVELOPER_TOOLS if name in pinned]


def testenv_root(project_root: Path) -> Path:
    return install_state_dir(project_root) / NAME


def testenv_pool() -> Path:
    """Where the data root's shared test generations live, beside its checkouts' state folders."""
    return installs_root() / "test-environments"


def ensure_testenv(
    project_root: Path, extras: Sequence[str] | None = None, *, env: Mapping[str, str] | None = None,
) -> Path:
    """Select the shared test environment for these locked inputs, building it only if none exists."""
    from pm import ensure_project_environment
    from pm.extras import current_name

    chosen = sorted({current_name(extra) for extra in (DEFAULT_TEST_EXTRAS if extras is None else extras)})
    return ensure_project_environment(NAME, project_root, extras=chosen, groups=GROUPS,
                                      root=testenv_root(project_root), env=env, explicit=True,
                                      pool=testenv_pool())


def testenv_python(project_root: Path) -> Path | None:
    """The selected test interpreter, read without acquiring tools or writing state."""
    from pm.operations import environment_python

    return environment_python(NAME, root=testenv_root(project_root))


def collect_testenv_generations(installs: Path) -> list[Path]:
    """Reclaim idle, unselected, unleased test-environment generations under ``installs``."""
    from pm.operations import collect_project_environment_generations

    return collect_project_environment_generations(installs, NAME)


def parse_extras(value: str) -> list[str] | None:
    """An empty value selects default extras; commas and spaces separate overrides."""
    return value.replace(",", " ").split() or None
