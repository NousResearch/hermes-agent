"""K06 first-add reads the last inserted scheduled event and the conversion-time zone."""

import sqlite3
from dataclasses import replace
from datetime import UTC, timedelta, timezone
from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState, StopMember
from hermes_upgrade.passes.board_open_memory import Memory, conversion_zone
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.routines.kanban_scheduled_deadlines import VARIANTS


@pytest.mark.parametrize(
    "config,env,expected",
    [
        (None, "", 82800),
        (b"timezone: UTC", "", 86400),
        (b"timezone: UTC\ngateway: {multiplex_profiles: true}", "HERMES_TIMEZONE=Etc/GMT+2", 86400),
        (b"timezone: UTC", "HERMES_TIMEZONE=Unknown/Zone", 82800),
    ],
)
def test_only_first_add_arms_deadline(db, config, env, expected):
    db.executescript("""
        CREATE TABLE tasks(id TEXT PRIMARY KEY, status TEXT);
        CREATE TABLE task_events(id TEXT PRIMARY KEY, task_id TEXT, kind TEXT, payload TEXT);
        INSERT INTO tasks VALUES ('zone','scheduled'),('zero','scheduled'),('invalid','scheduled'),
                                 ('ready','ready'),('no-event','scheduled'),('malformed','scheduled');
        INSERT INTO task_events VALUES
          ('e-9','zone','scheduled','{"reason":"SCHEDULED_UNTIL=2030-01-02T00:00:00Z"}'),
          ('e-10','zone','scheduled','{"reason":"SCHEDULED_UNTIL=1970-01-02"}'),
          ('e-11','zone','heartbeat','{"reason":"SCHEDULED_UNTIL=2031-02-02"}'),
          ('e-12','zero','scheduled','{"reason":"SCHEDULED_UNTIL: `1970-01-01T02:00:00+02:00` - wait"}'),
          ('e-13','invalid','scheduled','{"reason":"SCHEDULED_UNTIL=1970-01-02 9:20"}'),
          ('e-14','ready','scheduled','{"reason":"SCHEDULED_UNTIL=1970-01-02"}'),
          ('e-15','malformed','scheduled','[');
    """)
    (variant,) = VARIANTS
    ctx = Mock(spec=StepContext)
    home = Mock(spec=HomeView)
    ctx.target = "1.0.0"
    ctx.root = home
    home.is_file.side_effect = lambda name: bool(config) if name == "config.yaml" else bool(env)
    home.read_bytes.return_value = config
    home.read_text.return_value = env
    machine = replace(
        Machine.current(),
        local_zone=timezone(timedelta(hours=1)),
        hermes_env=lambda _: None,
        managed_file=lambda _: None,
        naive_timestamp=None,
    )
    state = PassState(ctx.target, home, "kanban.db", Memory(), ctx, machine)
    assert variant.pending(db, state)
    variant.run(db, state)
    assert dict(db.execute("SELECT id, scheduled_until FROM tasks")) == {
        "zone": expected,
        "zero": 0,
        "invalid": None,
        "ready": None,
        "no-event": None,
        "malformed": None,
    }
    db.execute("UPDATE tasks SET scheduled_until=NULL WHERE id='zone'")
    assert not variant.pending(db, state)
    variant.run(db, state)
    assert db.execute("SELECT scheduled_until FROM tasks WHERE id='zone'").fetchone() == (None,)


def test_known_difference_conversion_clock_does_not_observe_active_multiplex():
    # A healthy multiplex boot can ignore the retired false opt-out and use UTC
    # from YAML. The offline resolver cannot observe that runtime verdict yet.
    home = Mock(spec=HomeView)
    home.is_file.side_effect = lambda name: name in {"config.yaml", ".env"}
    home.read_bytes.return_value = b'timezone: UTC\nmultiplex_profiles: "false"'
    home.read_text.return_value = "HERMES_TIMEZONE=Etc/GMT+2"
    ctx = Mock(spec=StepContext, target="1.0.2", root=home)
    machine = replace(Machine.current(), managed_file=lambda _: None, hermes_env=lambda _: None)
    state = PassState(ctx.target, home, "kanban.db", Memory(), ctx, machine)
    assert str(conversion_zone(state)) == "Etc/GMT+2"


def test_known_difference_conversion_clock_does_not_read_last_good_config():
    # v1.0.2:hermes_cli/config_effective.py:112-149 recovers the good mapping.
    home = Mock(spec=HomeView)
    contents = {
        "config.yaml": b"timezone: [broken",
        "backups/config/config.good.yaml": b"timezone: UTC",
    }
    home.is_file.side_effect = contents.__contains__
    home.read_bytes.side_effect = contents.__getitem__
    home.glob.return_value = iter(["backups/config/config.good.yaml"])
    ctx = Mock(spec=StepContext, target="1.0.2", root=home)
    machine = replace(Machine.current(), managed_file=lambda _: None, hermes_env=lambda _: None)
    state = PassState(ctx.target, home, "kanban.db", Memory(), ctx, machine)
    assert conversion_zone(state) is None


def test_failed_backfill_rolls_back_first_add(db):
    db.executescript("""
      CREATE TABLE tasks(id TEXT PRIMARY KEY, status TEXT);
      CREATE TABLE task_events(task_id TEXT, kind TEXT, payload TEXT);
      INSERT INTO tasks VALUES('t','scheduled');
      INSERT INTO task_events VALUES('t','scheduled','{"reason":"SCHEDULED_UNTIL=1970-01-01T00:00:00Z"}');
      CREATE TRIGGER reject_update BEFORE UPDATE ON tasks BEGIN SELECT RAISE(ABORT, 'fixture'); END;
    """)
    home = Mock(spec=HomeView)
    home.is_file.return_value = False
    ctx = Mock(spec=StepContext)
    ctx.target, ctx.root = "1.0.0", home
    state = PassState("1.0.0", home, "kanban.db", Memory(), ctx)
    (variant,) = VARIANTS
    with pytest.raises(StopMember):
        variant.run(db, state)
    assert variant.pending(db, state)
    assert isinstance(db, sqlite3.Connection) and not db.in_transaction


@pytest.mark.parametrize("stamp,epoch", [("2026-03-08T02:30", 1772955000), ("2026-11-01T01:30", 1793511000)])
def test_naive_deadline_uses_injected_process_mapping(db, stamp, epoch):
    # Tagged parse (v1.0.0:kanban_db_schedule.py:36-47) delegates naive values to timestamp().
    db.executescript("""
      CREATE TABLE tasks(id, status);
      CREATE TABLE task_events(task_id, kind, payload);
      INSERT INTO tasks VALUES('t','scheduled');
    """)
    db.execute(
        "INSERT INTO task_events VALUES('t','scheduled',json_object('reason',?))",
        (f"SCHEDULED_UNTIL={stamp}",),
    )
    home = Mock(spec=HomeView)
    home.is_file.return_value = False
    ctx = Mock(spec=StepContext)
    ctx.target, ctx.root = "1.0.0", home
    seen = []

    def as_new_york_process(naive):
        seen.append(naive.isoformat(timespec="minutes"))
        return epoch

    machine = replace(
        Machine.current(),
        local_zone=UTC,
        naive_timestamp=as_new_york_process,
        managed_file=lambda _: None,
        hermes_env=lambda _: None,
    )
    (variant,) = VARIANTS
    variant.run(db, PassState("1.0.0", home, "kanban.db", Memory(), ctx, machine))
    assert seen == [stamp]
    assert db.execute("SELECT scheduled_until FROM tasks").fetchone() == (epoch,)


@pytest.mark.parametrize(
    "managed,expected",
    [
        ({"config.yaml": b'timezone: "${env: HERMES_ADMIN_ZONE}"\ngateway: {ignored: true}'}, 93600),
        (
            {"config.yaml": b'timezone: "${env: HERMES_ADMIN_ZONE}"', ".env": b"HERMES_ADMIN_ZONE=Etc/GMT+3"},
            97200,
        ),
        ({"config.yaml": b'timezone: "${vault:HERMES_ADMIN_ZONE}"'}, 86407),
        ({"config.yaml": b"timezone: [invalid"}, 86400),
    ],
)
def test_effective_timezone_managed_leaves_and_reference_sources(db, managed, expected):
    # v1.0.2:hermes_time.py:87-126, config_effective.py:138-143, managed_scope.py:184-206.
    db.executescript("""
      CREATE TABLE tasks(id, status);
      CREATE TABLE task_events(task_id, kind, payload);
      INSERT INTO tasks VALUES('t','scheduled');
      INSERT INTO task_events VALUES('t','scheduled','{"reason":"SCHEDULED_UNTIL=1970-01-02"}');
    """)
    home = Mock(spec=HomeView)
    home.is_file.return_value = True
    home.read_text.return_value = (
        "HERMES_TIMEZONE=Etc/GMT+7\nHERMES_ADMIN_ZONE=Etc/GMT+9\nHERMES_USER_ZONE=UTC\n"
    )
    home.read_bytes.return_value = b'timezone: "${env:HERMES_USER_ZONE}"\ngateway: {multiplex_profiles: true}'
    ctx = Mock(spec=StepContext)
    ctx.target, ctx.root = "1.0.2", home
    machine = replace(
        Machine.current(),
        managed_file=managed.get,
        hermes_env={"HERMES_ADMIN_ZONE": "Etc/GMT+2"}.get,
        naive_timestamp=lambda _: 86407,
    )
    (variant,) = VARIANTS
    variant.run(db, PassState("1.0.2", home, "kanban.db", Memory(), ctx, machine))
    assert db.execute("SELECT scheduled_until FROM tasks").fetchone() == (expected,)
