"""Inheritance merges notify subscriptions on one destination by capability.

``_inherit_notify_subs`` used to copy a parent's subscriptions with a bare
``INSERT OR IGNORE ... SELECT``, so on a destination the child already held the
first row SQLite happened to scan won and a later source carrying a wake was
dropped — the gates-and-wakers case.

Inheritance now merges each destination by capability: the child sends when any
source row or its own row sends and wakes when any of them wakes, so ``notify``
+ ``wake`` = ``notify+wake``, and it never lowers a row the child already holds.
An explicit ``notify-subscribe --delivery-mode`` is still last-write-wins.

The cases below cover, in order: two sources combining on one destination in
both insert order and caller order; two destinations staying two rows; a later
``link_tasks`` raising a row the child already holds without disturbing its
cursors; a plain ``notify`` link never lowering a held ``notify+wake``; the
creator origin and a parent combining; an explicit ``add_notify_sub`` still
setting the mode exactly; a fill-only existing row; ``delivery_metadata``
merged by key; and the two cursor cases.
"""

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn

# Synthetic chat ids only: two positive DM ids. No real chat id belongs in a test.
CHAT_X = "123456789"
CHAT_Y = "987654321"

PLATFORM = "telegram"


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture
def conn(kanban_home):
    connection = kbc.connect()
    try:
        yield connection
    finally:
        connection.close()


def _parent(conn, title, chat_id=CHAT_X, mode="notify", **sub_kwargs):
    """A task whose subscription on ``chat_id`` carries ``mode``."""
    task_id = kb.create_task(conn, title=title)
    kbn.add_notify_sub(
        conn, task_id=task_id, platform=PLATFORM, chat_id=chat_id,
        delivery_mode=mode, **sub_kwargs,
    )
    return task_id


def _subs(conn, task_id):
    """``{chat_id: sub row}`` so a test names destinations, never row order."""
    return {row["chat_id"]: row for row in kbn.list_notify_subs(conn, task_id)}


def _sub(conn, task_id, chat_id):
    rows = [row for row in kbn.list_notify_subs(conn, task_id) if row["chat_id"] == chat_id]
    assert len(rows) == 1, f"expected exactly one sub on {chat_id}, found {len(rows)}"
    return rows[0]


def test_discriminator_merge_is_the_loaded_tree(kanban_home):
    """Capture discriminator: the module under test is the one holding the merge.

    Names the loaded module paths in the failure message, so a run either proves
    which tree executed or fails loudly against a tree without the change. The
    fold lives in ``kanban_db_notify``; ``kanban_db``'s facade calls it.
    """
    import inspect

    merge = getattr(kbn, "merge_inherited_notify_subs", None)
    assert merge is not None, (
        "tree under test has no inherited-subscription merge "
        f"(kanban_db loaded from {kb.__file__}, "
        f"kanban_db_notify loaded from {kbn.__file__})"
    )
    assert "notify+wake" in inspect.getsource(merge), (
        "tree under test has the pre-merge inheritance "
        f"(kanban_db loaded from {kb.__file__}, "
        f"kanban_db_notify loaded from {kbn.__file__})"
    )


@pytest.mark.parametrize("parent_order", [("a", "b"), ("b", "a")])
@pytest.mark.parametrize("insert_wake_first", [True, False])
def test_t1_notify_and_notify_wake_combine(conn, parent_order, insert_wake_first):
    """T1: ``notify`` and ``notify+wake`` on one destination give ``notify+wake``.

    Both the order the parent rows were inserted in and the order the parents
    are passed in are varied, which defeats the row scan order that used to
    decide the winner.
    """
    modes = {"a": "notify", "b": "notify+wake"}
    parents = {}
    for name in (("b", "a") if insert_wake_first else ("a", "b")):
        parents[name] = _parent(conn, f"parent-{name}", mode=modes[name])
    child = kb.create_task(conn, title="child", parents=[parents[name] for name in parent_order])
    assert _sub(conn, child, CHAT_X)["delivery_mode"] == "notify+wake"


def test_t2_notify_and_wake_combine(conn):
    """T2: ``notify`` and ``wake`` on one destination give ``notify+wake``."""
    parent_a = _parent(conn, "a", mode="notify")
    parent_b = _parent(conn, "b", mode="wake")
    child = kb.create_task(conn, title="child", parents=[parent_a, parent_b])
    assert _sub(conn, child, CHAT_X)["delivery_mode"] == "notify+wake"


def test_t3_two_destinations_stay_two_rows(conn):
    """T3: two destinations stay two rows, unchanged. Regression guard."""
    parent_a = _parent(conn, "a", chat_id=CHAT_X, mode="notify")
    parent_b = _parent(conn, "b", chat_id=CHAT_Y, mode="notify+wake")
    child = kb.create_task(conn, title="child", parents=[parent_a, parent_b])
    subs = _subs(conn, child)
    assert sorted(subs) == sorted([CHAT_X, CHAT_Y])
    assert subs[CHAT_X]["delivery_mode"] == "notify"
    assert subs[CHAT_Y]["delivery_mode"] == "notify+wake"


def test_t4_link_tasks_raises_an_existing_row_and_keeps_cursors(conn):
    """T4: a later ``link_tasks`` raises the row it already holds."""
    parent_a = _parent(conn, "a", mode="notify")
    child = kb.create_task(conn, title="child", parents=[parent_a])
    conn.execute(
        "UPDATE kanban_notify_subs SET last_event_id = 4242, last_ping_event_id = 4243 "
        "WHERE task_id = ?",
        (child,),
    )
    parent_c = _parent(conn, "c", mode="notify+wake")
    kb.link_tasks(conn, parent_c, child)
    row = _sub(conn, child, CHAT_X)
    assert row["delivery_mode"] == "notify+wake"
    assert row["last_event_id"] == 4242
    assert row["last_ping_event_id"] == 4243


def test_t5_link_tasks_never_lowers(conn):
    """T5: linking a plain ``notify`` parent never lowers a held ``notify+wake``."""
    parent_a = _parent(conn, "a", mode="notify+wake")
    child = kb.create_task(conn, title="child", parents=[parent_a])
    parent_b = _parent(conn, "b", mode="notify")
    kb.link_tasks(conn, parent_b, child)
    assert _sub(conn, child, CHAT_X)["delivery_mode"] == "notify+wake"


def test_t6_creator_origin_and_parent_combine(conn):
    """T6: ``create_task`` folds the creator's origin and the parents together."""
    creator = _parent(conn, "creator", mode="notify")
    parent = _parent(conn, "parent", mode="notify+wake")
    child = kb.create_task(
        conn, title="child", creator_task_id=creator, parents=[parent],
    )
    assert _sub(conn, child, CHAT_X)["delivery_mode"] == "notify+wake"


def test_t7_explicit_subscribe_sets_the_mode_exactly(conn):
    """T7: an explicit ``add_notify_sub`` still sets the mode exactly, lowering included."""
    parent_a = _parent(conn, "a", mode="notify+wake")
    child = kb.create_task(conn, title="child", parents=[parent_a])
    assert _sub(conn, child, CHAT_X)["delivery_mode"] == "notify+wake"
    kbn.add_notify_sub(
        conn, task_id=child, platform=PLATFORM, chat_id=CHAT_X, delivery_mode="notify",
    )
    assert _sub(conn, child, CHAT_X)["delivery_mode"] == "notify"


def test_t8_existing_columns_are_fill_only(conn):
    """T8: an empty existing column is filled; a non-empty one stays."""
    parent_a = _parent(conn, "a", mode="notify", chat_type="group")
    child = kb.create_task(conn, title="child", parents=[parent_a])
    row = _sub(conn, child, CHAT_X)
    assert row["user_id"] is None
    assert row["chat_type"] == "group"
    parent_b = _parent(
        conn, "b", mode="notify", user_id="u-123", chat_type="dm",
    )
    kb.link_tasks(conn, parent_b, child)
    row = _sub(conn, child, CHAT_X)
    assert row["user_id"] == "u-123", "an empty existing user_id takes the incoming one"
    assert row["chat_type"] == "group", "a non-empty existing chat_type is not overwritten"


def test_t9_delivery_metadata_merges_by_key(conn):
    """T9: metadata keeps existing keys and adds keys only the incoming row has."""
    parent_a = _parent(conn, "a", mode="notify", delivery_metadata={"a": 1})
    child = kb.create_task(conn, title="child", parents=[parent_a])
    assert _sub(conn, child, CHAT_X)["delivery_metadata"] == {"a": 1}
    parent_b = _parent(conn, "b", mode="notify", delivery_metadata={"a": 9, "b": 2})
    kb.link_tasks(conn, parent_b, child)
    assert _sub(conn, child, CHAT_X)["delivery_metadata"] == {"a": 1, "b": 2}


def test_t10_cursors(conn):
    """T10: a new row starts at the child's event cursor; an existing row keeps both."""
    child = kb.create_task(conn, title="child")
    parent_b = _parent(conn, "b", chat_id=CHAT_Y, mode="notify")
    kb.link_tasks(conn, parent_b, child)
    expected = conn.execute(
        "SELECT COALESCE(MAX(id), 0) FROM task_events WHERE task_id = ?", (child,),
    ).fetchone()[0]
    assert _sub(conn, child, CHAT_Y)["last_event_id"] == expected

    parent_a = _parent(conn, "a", chat_id=CHAT_X, mode="notify")
    raised = kb.create_task(conn, title="raised", parents=[parent_a])
    conn.execute(
        "UPDATE kanban_notify_subs SET last_event_id = 77, last_ping_event_id = 88 "
        "WHERE task_id = ?",
        (raised,),
    )
    parent_c = _parent(conn, "c", chat_id=CHAT_X, mode="notify+wake")
    kb.link_tasks(conn, parent_c, raised)
    row = _sub(conn, raised, CHAT_X)
    assert row["delivery_mode"] == "notify+wake"
    assert row["last_event_id"] == 77
    assert row["last_ping_event_id"] == 88
