"""The classic CLI's session title follows a compression rotation.

A gateway-backed CLI keeps the conversation's creation id for its whole life, while every
compression moves the live segment, and the title with it, to a new row. Reading the creation
row's title made the status bar badge (and ``/title``) go blank after the first compression.

The CLI's store is its ``GatewaySessionStore`` on a connection to a real session authority in this
process; the rows are seeded and read back through the owner's storage interface handle.
"""
import threading
from datetime import datetime
from types import SimpleNamespace

import pytest

from cli import HermesCLI
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from tests.fixtures.gateway_owner import GatewayOwner
from tests.fixtures.storage_seed import seed_messages


@pytest.fixture
def owner(tmp_path, monkeypatch):
    owner = GatewayOwner(tmp_path, monkeypatch)
    yield owner
    owner.close()


def _rotated(rows, root):
    rows.sessions.set_title(root, "weekly digest")
    seed_messages(rows, root, {"role": "user", "content": "hi"})
    rows.lineage.publish_compression_child(
        root, CompressionChild(session_id="tip", source="cli"),
        [NewMessage.from_live({"role": "user", "content": "hi"})], require_compression_lease=False)
    # The rotation moves the name onto the live segment (the creation row's copy is cleared).
    rows.sessions.set_title("tip", "weekly digest")


def _cli(store):
    """The CLI on its gateway store, holding the session the owner created for it."""
    cli = HermesCLI.__new__(HermesCLI)
    cli._session_db, cli._pending_title = store, None
    cli.model, cli.agent, cli.session_start, cli.conversation_history = "m", None, datetime.now(), []
    cli.session_id = store.open_session(cli)
    return cli


def test_status_bar_and_title_command_read_the_compression_tip(owner, capsys):
    rows = owner.persistence
    cli = _cli(owner.client())
    root = cli.session_id
    _rotated(rows, root)
    assert rows.sessions.get_title(root) is None  # the precondition the CLI used to miss
    assert cli._session_db.get_session_title("tip") == "weekly digest"  # opens the reader the bar reads through
    assert cli._get_status_bar_session_title() == "weekly digest"
    cli._cmd_title("/title")
    assert "weekly digest" in capsys.readouterr().out
    cli._cmd_title("/title renamed")
    assert (rows.sessions.get_title("tip"), rows.sessions.get_title(root)) == ("renamed", None)


def test_a_paint_never_opens_the_session_reader_itself(owner, monkeypatch):
    """The prompt's first paint asks for the title before anything opened state.db here. Opening it there
    held the prompt back by the whole persistence import: the paint goes out without a title, and the
    title is painted once a worker has the reader."""
    import persistence_assembly
    opened_on, release, repaint = [], threading.Event(), threading.Event()
    open_reader = persistence_assembly.open_persistence_reader

    def held(home):
        opened_on.append(threading.current_thread())
        if threading.current_thread() is not painter:
            assert release.wait(30)
        return open_reader(home)
    painter = threading.current_thread()
    monkeypatch.setattr(persistence_assembly, "open_persistence_reader", held)
    cli = _cli(owner.client())
    cli._app = SimpleNamespace(invalidate=repaint.set)
    owner.persistence.sessions.set_title(cli.session_id, "weekly digest")

    painted = [cli._get_status_bar_session_title() for _ in range(3)]
    assert (painted, painter in opened_on) == ([""] * 3, False)
    release.set()
    assert repaint.wait(30)
    assert cli._get_status_bar_session_title() == "weekly digest"
    assert len(opened_on) == 1


def test_a_closed_reader_never_lends_a_replacement_session_the_old_title(owner, monkeypatch):
    """A snapshot restore closes the reader and can move the chat to a new session. Until the reader is
    back only the same session may keep showing its last title."""
    import persistence_assembly
    cli = _cli(owner.client())
    cli._app = None
    owner.persistence.sessions.set_title(cli.session_id, "old chat")
    assert cli._session_db.get_session_title(cli.session_id) == "old chat"
    assert cli._get_status_bar_session_title() == "old chat"

    def unavailable(_home):
        raise OSError("state.db is being replaced")
    monkeypatch.setattr(persistence_assembly, "open_persistence_reader", unavailable)
    cli._session_db.close_reader()
    cli._status_bar_title_checked_at = 0.0
    assert cli._get_status_bar_session_title() == "old chat"
    cli.session_id = "replacement"
    assert cli._get_status_bar_session_title() == ""
