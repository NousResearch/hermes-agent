import sqlite3
from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.owner_boot_memory import Boot, Memory
from hermes_upgrade.routines.sessions_compression_source import ROUTINE, VARIANTS

FIRST, GUARDED = VARIANTS


@pytest.fixture(params=VARIANTS, ids=lambda v: v.since)
def variant(request):
    return request.param


def _state(*boot: Boot | None) -> PassState:
    # A fresh Boot per state: it remembers the one sweep of its start.
    (boot,) = boot or (Boot(True, "default", "/abs/home"),)
    ctx = Mock(spec=StepContext)
    return PassState("1.0.2", Mock(spec=HomeView), "state.db", Memory(), ctx, Machine.current(),
                     invocation=boot)


def _schema(db: sqlite3.Connection) -> None:
    db.executescript("""
        CREATE TABLE sessions(id TEXT PRIMARY KEY, source TEXT, created_source TEXT, end_reason TEXT,
            parent_session_id TEXT, model_config TEXT, session_key TEXT, ended_at REAL,
            last_activity_at REAL, started_at REAL);
        CREATE TABLE messages(id INTEGER PRIMARY KEY, session_id TEXT, timestamp REAL);
        CREATE INDEX idx_messages_session ON messages(session_id, timestamp);
    """)


def _add(db, sid, parent=None, *, created=None, end=None, source="cli", config=None, started=1.0,
         ended=None, key=None) -> None:
    db.execute(
        "INSERT INTO sessions(id, parent_session_id, created_source, end_reason, source, model_config,"
        " started_at, ended_at, session_key) VALUES (?,?,?,?,?,?,?,?,?)",
        (sid, parent, created, end, source, config, started, 2.0 if end and ended is None else ended, key),
    )


def _created(db: sqlite3.Connection) -> dict:
    return dict(db.execute("SELECT id, created_source FROM sessions"))


def _settle(db, variant, state, expected: dict, *, due: bool = True) -> None:
    before = _created(db)
    count = db.total_changes
    assert variant.pending(db, state) is due
    assert db.total_changes == count
    variant.run(db, state)
    assert _created(db) == before | expected
    for again in (state, _state()):  # the same start's re-probe, and a later start
        assert not variant.pending(db, again)
        count = db.total_changes
        variant.run(db, again)
        assert db.total_changes == count


def test_slots() -> None:
    assert ROUTINE == "sessions-compression-source"
    assert [v.since for v in VARIANTS] == ["0.22.3", "0.23.6"]


def test_chain_takes_the_tips_surface(db, variant) -> None:
    # state-backfills.md sessions-compression-source step 3: root NULL -> mid 'unknown' -> tip 'cli'.
    _schema(db)
    _add(db, "root", end="compression")
    _add(db, "mid", "root", created="unknown", end="compression")
    _add(db, "tip", "mid", created="cli")
    _add(db, "alone", created=None)
    _settle(db, variant, _state(), {"root": "cli", "mid": "cli"})


@pytest.mark.parametrize("unset", [None, "", "unknown", "local"])
def test_every_unset_spelling_is_replaced_and_a_known_value_never(db, variant, unset) -> None:
    _schema(db)
    _add(db, "root", created=unset, end="compression")
    _add(db, "tip", "root", created="tui")
    _add(db, "known", created="gui", end="compression")
    _add(db, "known-tip", "known", created="tui")
    _settle(db, variant, _state(), {"root": "tui"})


def test_another_known_surface_is_a_boundary(db, variant) -> None:
    _schema(db)
    _add(db, "root", end="compression")
    _add(db, "mid", "root", created="gui", end="compression")
    _add(db, "tip", "mid", created="cli")
    # mid is known and differs: the walk from tip stops at it; the walk from mid stamps root 'gui'.
    _settle(db, variant, _state(), {"root": "gui"})


def test_same_surface_ancestor_is_walked_through(db, variant) -> None:
    _schema(db)
    _add(db, "root", end="compression")
    _add(db, "mid", "root", created="cli", end="compression")
    _add(db, "tip", "mid", created="cli")
    _settle(db, variant, _state(), {"root": "cli"})


@pytest.mark.parametrize(("config", "source"), [
    ('{"_branched_from":"root"}', "cli"), ('{"_delegate_from":"root"}', "cli"),
    ('{"_reset_from":"root"}', "cli"), (None, "tool"),
])
def test_fork_and_tool_children_are_no_continuation(db, variant, config, source) -> None:
    _schema(db)
    _add(db, "root", end="compression")
    _add(db, "child", "root", created="cli", config=config, source=source)
    _settle(db, variant, _state(), {}, due=False)


def test_nonpreferred_sibling_alone_is_not_pending(db, variant) -> None:
    # The candidate query matches the stamped sibling; the preferred step is the unstamped live one.
    _schema(db)
    _add(db, "root", end="compression")
    _add(db, "ended", "root", created="cli", end="agent_close", started=1.0)
    _add(db, "live", "root", created=None, started=2.0)
    _settle(db, variant, _state(), {}, due=False)


def test_preferred_child_is_compressed_then_live_then_latest(db, variant) -> None:
    _schema(db)
    _add(db, "root", end="compression")
    _add(db, "live", "root", created="tui", started=9.0)
    _add(db, "compressed", "root", created="gui", end="compression", started=1.0)
    _add(db, "next", "compressed", created="gui")
    _settle(db, variant, _state(), {"root": "gui"})


def test_inherited_marker_naming_another_row_is_not_a_fork_for_the_candidate(db, variant) -> None:
    # _non_continuation_child_sql binds markers to the parent id; the preferred step rejects any marker.
    _schema(db)
    _add(db, "root", end="compression")
    _add(db, "child", "root", created="cli", config='{"_branched_from":"elsewhere"}')
    _settle(db, variant, _state(), {}, due=False)


def test_worker_child_below_a_chat_is_followed_only_before_0_23_6(db) -> None:
    for variant, expected in ((FIRST, {"chat": "subagent"}), (GUARDED, {})):
        with sqlite3.connect(":memory:", autocommit=True) as case:
            _schema(case)
            _add(case, "chat", created=None, end="compression")
            _add(case, "worker", "chat", created="subagent")
            _settle(case, variant, _state(), expected, due=bool(expected))


@pytest.mark.parametrize(("parent", "child"), [
    ({"created": None, "source": "subagent"}, {}),  # a worker's own segments continue each other
    ({"created": None, "config": '{"_delegate_from":"x","_chat_adopted":1}'}, {"config": None}),
])
def test_guard_keeps_a_workers_own_chain(db, parent, child) -> None:
    _schema(db)
    _add(db, "root", end="compression", **parent)
    _add(db, "tip", "root", created="subagent", **child)
    expected = {"root": "subagent"}
    if (parent.get("config") or "").count("_chat_adopted"):
        expected = {}  # an adopted chat parent is not a worker: its subagent child is excluded
    _settle(db, GUARDED, _state(), expected, due=bool(expected))


def test_chat_adopted_worker_child_continues_the_chat(db) -> None:
    _schema(db)
    _add(db, "chat", end="compression")
    _add(db, "adopted", "chat", created="subagent", config='{"_chat_adopted":1}')
    _settle(db, GUARDED, _state(), {"chat": "subagent"})


@pytest.mark.parametrize("boot", [None, Boot(False, "default", "/abs/home")])
def test_no_proved_start_writes_nothing(db, variant, boot) -> None:
    _schema(db)
    _add(db, "root", end="compression")
    _add(db, "tip", "root", created="cli")
    state = _state(boot)
    image = db.serialize()
    assert not variant.pending(db, state)
    variant.run(db, state)
    assert db.serialize() == image


def test_missing_structures_are_no_work(db, variant) -> None:
    state = _state()
    assert not variant.pending(db, state)
    db.execute("CREATE TABLE sessions(id TEXT PRIMARY KEY, parent_session_id TEXT, end_reason TEXT)")
    assert not variant.pending(db, state)
    variant.run(db, state)
    db.execute("DROP TABLE sessions")
    _schema(db)
    db.execute("DROP INDEX idx_messages_session")
    _add(db, "root", end="compression")
    _add(db, "tip", "root", created="cli")
    assert not variant.pending(db, state)  # the tagged step names the index: it raises and is logged
    variant.run(db, state)
    assert _created(db) == {"root": None, "tip": "cli"}


def _damaged(state) -> list[str]:
    return [call.args[1].partition("session row(s) ")[2] for call in state.ctx.owe.call_args_list]


def test_unreadable_lineage_metadata_is_absent_and_reported_by_row(db, variant) -> None:
    # Damaged input S11: the guards read malformed or non-object JSON as no marker; rows by id only.
    _schema(db)
    _add(db, "root", end="compression")
    _add(db, "mid", "root", end="compression", config="[1]")
    _add(db, "tip", "mid", created="cli", config="{broken")
    state = _state()
    _settle(db, variant, state, {"root": "cli", "mid": "cli"})
    (call,) = state.ctx.owe.call_args_list
    kind, message = call.args
    assert kind == "damaged" and message.startswith("S11: state.db:")
    assert "broken" not in message
    assert _damaged(state) == ["mid, tip."]


@pytest.mark.parametrize("count", [1, 20, 21, 45])
def test_every_unreadable_row_is_named(db, variant, count) -> None:
    # OB-07: PASS-BRIEF "reported by name"; lines are bounded, the set of rows is not.
    _schema(db)
    for n in range(count):
        _add(db, f"parent-{n:02d}", end="compression")
        _add(db, f"child-{n:02d}", f"parent-{n:02d}", created="cli", config="malformed")
    state = _state()
    _settle(db, variant, state, {f"parent-{n:02d}": "cli" for n in range(count)})
    lines = _damaged(state)
    assert [sid for line in lines for sid in line.removesuffix(".").split(", ")] == [
        f"child-{n:02d}" for n in range(count)
    ]
    assert len(lines) == -(-count // 20)
    assert db.execute("SELECT COUNT(*) FROM sessions WHERE model_config = 'malformed'").fetchone() == (count,)


@pytest.mark.parametrize("extra", [
    {"source": "tool"}, {"source": "tool", "created": "cli"},  # the candidate query excludes it
    {"end": "agent_close"}, {"end": "agent_close", "created": "tui"},  # the preferred edge is another row
])
def test_unreadable_rows_the_stamp_never_crossed_are_not_reported(db, variant, extra) -> None:
    # v0.22.3:hermes_state_compression.py:30-50,165-176: no edge of these rows is selected.
    _schema(db)
    _add(db, "root", end="compression")
    _add(db, "tip", "root", created="cli")
    _add(db, "aside", "root", config="malformed", **extra)
    state = _state()
    _settle(db, variant, state, {"root": "cli"})
    assert _damaged(state) == []


def test_unreadable_rows_past_the_last_stamp_are_not_reported(db, variant) -> None:
    _schema(db)
    _add(db, "top", created="cli", end="compression", config="x")
    _add(db, "root", "top", end="compression")
    _add(db, "tip", "root", created="cli")
    state = _state()
    _settle(db, variant, state, {"root": "cli"})
    assert _damaged(state) == []


def test_unreadable_parent_is_reported_only_where_the_guard_reads_it(db, variant) -> None:
    # Only the 0.23.6 worker guard reads the parent's markers (v0.23.6:.../_store/compression.py:31-36).
    _schema(db)
    _add(db, "root", end="compression", config="x")
    _add(db, "tip", "root", created="cli")
    state = _state()
    _settle(db, variant, state, {"root": "cli"})
    assert _damaged(state) == (["root."] if variant is GUARDED else [])


def _long(db, edges: int) -> None:
    _schema(db)
    for n in range(edges + 1):
        _add(db, f"s{n}", f"s{n - 1}" if n else None, created="cli" if n == edges else None,
             end="compression" if n < edges else None, started=float(n))


def test_one_start_walks_at_most_a_thousand_ancestors(db, variant) -> None:
    # v0.22.3:hermes_state_compression.py:82,134-162,225-238: one candidate scan, 1,000 hops per child.
    _long(db, 1002)
    state = _state()
    assert variant.pending(db, state)
    variant.run(db, state)
    assert [k for k, v in _created(db).items() if v is None] == ["s0", "s1"]
    assert not variant.pending(db, state)  # the re-probe of the same start is not a second one
    variant.run(db, state)
    assert _created(db)["s1"] is None
    later = _state()
    assert variant.pending(db, later)
    variant.run(db, later)
    assert None not in _created(db).values()


def test_an_empty_scan_is_the_starts_only_one(db, variant) -> None:
    _schema(db)
    _add(db, "root", end="compression")
    state = _state()
    variant.run(db, state)
    _add(db, "tip", "root", created="cli")
    assert not variant.pending(db, state)
    assert variant.pending(db, _state())


def test_statement_failure_is_caught_and_the_whole_scan_rolled_back(db, variant) -> None:
    # v0.22.3:gateway/session_authority.py:1343-1347: logged, the start continues.
    _schema(db)
    for name in ("a", "b"):
        _add(db, f"{name}-root", end="compression")
        _add(db, f"{name}-tip", f"{name}-root", created="cli")
    db.execute("""CREATE TRIGGER refused BEFORE UPDATE OF created_source ON sessions WHEN old.id = 'b-root'
                  BEGIN SELECT RAISE(FAIL, 'refused'); END""")
    state = _state()
    state._slot = ROUTINE
    variant.run(db, state)
    assert _created(db) == {"a-root": None, "a-tip": "cli", "b-root": None, "b-tip": "cli"}
    assert state._caught == {ROUTINE: {"IntegrityError"}}


def test_cycle_is_bounded(db, variant) -> None:
    _schema(db)
    _add(db, "a", "b", end="compression")
    _add(db, "b", "a", created="cli", end="compression")
    state = _state()
    variant.run(db, state)
    assert _created(db) == {"a": "cli", "b": "cli"}
    assert not variant.pending(db, state)
