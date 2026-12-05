"""Kanban board isolation helpers for gateway tests.

``hermes_cli.kanban_db._board_path`` resolves a board path in this order:

``HERMES_KANBAN_DB`` (a file pin) -> ``HERMES_KANBAN_BOARD`` -> ``<root>/kanban/current`` ->
``default``

The DB pin outranks ``HERMES_HOME`` outright, and every dispatched worker / delegated child exports
it (along with the delegation fence markers that make even an explicit ``board=`` resolve through
the pin). Clearing only ``HERMES_HOME`` therefore does not isolate a test: a suite run started from
inside a Hermes session seeds its fixture rows into the operator's LIVE board, and the
auto-decompose sweeper then specifies those rows and dispatches workers on them.

That is what happened on 2026-12-05: placeholder cards (``body="body"``, ``triage=True``,
``assignee="default"``) landed on the live board, boards ``work`` / ``clientb`` were created for
real, and ``kanban/current`` was moved off ``default``.

:func:`isolate_kanban_env` neutralises the pins and then *asserts* every resolved board path lands
under the test's temp home, so a fixture fails loudly instead of quietly seeding the live board.
"""

from __future__ import annotations

from pathlib import Path

#: Env pins that let a board path escape the test's temp home. ``HERMES_KANBAN_HOME`` is re-pinned
#: (not left cleared) by :func:`isolate_kanban_env`; the rest must be absent while a fixture seeds
#: boards. ``HERMES_DELEGATED_CHILD_CONTEXT`` / ``HERMES_KANBAN_TASK`` are the delegation fences
#: that make an explicit ``board=`` argument resolve through the pins instead of its own board dir.
KANBAN_PIN_ENV_VARS = (
    "HERMES_KANBAN_DB",
    "HERMES_KANBAN_BOARD",
    "HERMES_KANBAN_HOME",
    "HERMES_KANBAN_TASK",
    "HERMES_KANBAN_WORKSPACE",
    "HERMES_KANBAN_WORKSPACES_ROOT",
    "HERMES_KANBAN_LOGS_ROOT",
    "HERMES_KANBAN_ATTACHMENTS_ROOT",
    "HERMES_DELEGATED_CHILD_CONTEXT",
)


def kanban_paths() -> dict[str, Path]:
    """Every board path a fixture can write through, as currently resolved from the env."""
    from hermes_cli import kanban_db as kb

    return {
        "db(default)": kb.kanban_db_path(),
        "db(board=work)": kb.kanban_db_path("work"),
        "boards_root": kb.boards_root(),
        "board_dir(work)": kb.board_dir("work"),
        "current_board": kb.current_board_path(),
        "workspaces_root": kb.workspaces_root(),
        "attachments_root": kb.attachments_root(),
        "worker_logs_dir": kb.worker_logs_dir(),
    }


def assert_kanban_paths_isolated(home: Path) -> None:
    """Fail loudly when any board path resolves outside ``home``."""
    root = Path(home).expanduser().resolve()
    escaped = {
        name: path
        for name, path in kanban_paths().items()
        if not Path(path).expanduser().resolve().is_relative_to(root)
    }
    if escaped:
        detail = ", ".join(f"{name}={path}" for name, path in escaped.items())
        raise AssertionError(
            f"kanban fixture would write outside its temp home {root}: {detail}. "
            "Clear HERMES_KANBAN_DB / HERMES_KANBAN_BOARD / the worker fence markers and pin "
            "HERMES_KANBAN_HOME at the temp home — see tests/gateway/kanban_isolation.py."
        )


def isolate_kanban_env(monkeypatch, home: Path) -> None:
    """Pin every kanban path under ``home``, then assert nothing escaped.

    ``HERMES_KANBAN_HOME`` is set (not cleared) on purpose: leaving it unset makes the board root
    follow ``get_default_hermes_root()``, which is a second resolver that a future change can move
    without this fixture noticing. The assertion below is what makes that impossible to miss.
    """
    for var in KANBAN_PIN_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    assert_kanban_paths_isolated(home)
