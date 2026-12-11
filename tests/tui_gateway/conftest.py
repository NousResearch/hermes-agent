"""tui_gateway test fixtures.

Several files here import ``tui_gateway.server`` inside a ``patch.dict("sys.modules", {"hermes_constants":
MagicMock(...)})`` window so the module binds a fixed home. The server's import graph reaches
``agent.process_bootstrap`` → ``hermes_bootstrap``, which is process boot: PM dependency activation reads
the real install root through ``hermes_constants`` and exits the process when that is a MagicMock.
Importing it once here, before any window opens, keeps boot out of the mocked import.

The SQLite backend is loaded whole here for the same window: ``patch.dict`` restores ``sys.modules`` on exit,
dropping every module first imported inside it. When the store's repository modules (``register_repository`` at
import) and the registry in ``persistence.sqlite._backend`` land in different generations, the next import of a
dropped repository module (``hosted_rooms`` imports ``hosted_room_attachments`` lazily) registers into a registry
that still holds it: ``sqlite repository 'hosted_room_attachments' already registered`` in a later file of the
same pooled worker.
"""

import hermes_bootstrap
import persistence.sqlite

import sys
import threading
import time

import pytest

from tests.waiting import DEFAULT_TIMEOUT

# The package's first public-name read imports every repository module.
_SQLITE_BACKEND = persistence.sqlite.SQLiteBackend


_TURN_WORKER_PREFIXES = ("prompt-submit-", "prompt-turn-")


@pytest.fixture(autouse=True)
def _reopen_full_duplex_mic():
    """A test that drives ``_shutdown_sessions`` closes the one-way full-duplex mic fence; lower it after."""
    yield
    if (srv := sys.modules.get("tui_gateway.server")) is not None:
        srv._fd_closed = False


@pytest.fixture(autouse=True)
def _join_leaked_turn_workers(monkeypatch):
    """Join the turn workers a test's prompt.submit started, before its patches undo.

    prompt.submit returns while its worker (``prompt-submit-<sid>``, which then
    starts ``prompt-turn-<sid>``) is still running. Unjoined, a worker finishes
    in a LATER test and emits message.start/complete through that test's
    patched ``_emit`` (seen as a stray ``row-id-trunc-sid`` message.complete in
    test_notification_poller_live_loop_requeues_foreign_completion_for_owner
    under load). Depending on ``monkeypatch`` makes this teardown run first, so
    the worker ends against the fakes of the test that started it.
    """
    # A worker wedged by an earlier test is that test's failure, not every later test's.
    inherited = set(threading.enumerate())
    yield

    def own_workers():
        return [
            t
            for t in threading.enumerate()
            if t not in inherited and t.name.startswith(_TURN_WORKER_PREFIXES) and t.is_alive()
        ]

    deadline = time.monotonic() + DEFAULT_TIMEOUT
    while workers := own_workers():
        for thread in workers:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        if time.monotonic() >= deadline and (still := own_workers()):
            pytest.fail(f"turn workers still running at teardown: {[t.name for t in still]}")
