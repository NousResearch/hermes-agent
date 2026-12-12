"""A session store's release is not the release of its independent components."""

import sqlite3
from contextlib import closing, contextmanager
from unittest.mock import Mock

import pytest
from harness import stage

from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run
from hermes_upgrade.passes.api import Binding, Group, Member, Pass, Registry, Slot, Variant

TARGET = "0.21.0"


@pytest.mark.parametrize("component", ["delivery_obligations", "hosted_rooms"])
@pytest.mark.parametrize("shape", ["absent", "older", "later", "unsupported", "too-new", "legacy"])
def test_component_veto(tmp_path, component, shape):
    root = stage("0.20.0", "1.0.2", tmp_path)
    store = root / "state.db"
    with closing(sqlite3.connect(store, autocommit=True)) as db:
        if shape == "absent":
            db.execute(f"drop table {component}")
        elif shape == "older":
            if component == "delivery_obligations":
                db.execute("alter table delivery_obligations drop column adapter_profile")
            else:
                db.execute("drop index idx_hosted_room_events_kind")
                db.execute("drop table hosted_room_owed_revokes")
        elif shape in {"unsupported", "too-new"}:
            db.execute("update schema_version set version=?", (24 if shape == "unsupported" else 36,))

    @contextmanager
    def opener(ctx, member, write, machine):
        assert member.key == "state.db"
        yield member.home.store(member.key) if write else member.home.store_reader(member.key), None

    def pending(db, state):
        return not db.execute("select 1 from sqlite_schema where name='worked'").fetchone()

    def action(db, state):
        db.execute("create table worked (value)")

    install = discover(root)
    evidence = detect(install)
    key = f"state.db:{component}"
    target = "0.20.5" if component == "delivery_obligations" else TARGET
    if shape == "absent":
        assert evidence.level("root", key) is None
    elif shape == "older":
        assert evidence.level("root", key) == ("0.20.0" if component == "delivery_obligations" else TARGET)
    elif shape == "later":
        assert evidence.later_than("root", key, target)
    if shape in {"older", "absent", "later", "legacy"}:
        assert evidence.later_than("root", "state.db", target)
    def room_members(ctx):
        yield Member(ctx.home, "state.db", evidence_key=key)

    enumerated = shape != "legacy" and component == "hosted_rooms"
    spec = Pass(
        "toy", "root", "sqlite connection", "family" if enumerated else "fixed",
        "placements" if enumerated else "state.db",
    )
    binding = Binding(
        opener,
        groups={target: (Group("flip", "flip", "autocommit", "fixture"),)},
        members=room_members if enumerated else None,
        evidence_key=key if shape != "legacy" and not enumerated else None,
    )
    only = Registry(
        {target: {"toy": (Slot("flip", None, target),)}},
        {"toy": spec},
        {"toy": binding},
        [Variant("flip", target, pending, run=action)],
    )
    reporter = Mock(spec=Reporter)
    run(install, [Migration("0.20.0", target, only.steps(target))], reporter=reporter, evidence=evidence)
    with closing(sqlite3.connect(store)) as db:
        assert pending(db, None) == (shape not in {"older", "absent"})
    assert reporter.step_finished.call_args.kwargs["skipped"] == (shape not in {"older", "absent"})
