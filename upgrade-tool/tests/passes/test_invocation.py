"""Per-member invocation state persists through reopen; stop orders the explicit writer."""

from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import Mock

import pytest

from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, run
from hermes_upgrade.passes.api import Binding, Pass, Registry, Slot, Variant


@dataclass
class Work:
    count: int


def test_invocation_shares_state_only_within_one_member(tmp_path):
    for key in ("one", "two"):
        (tmp_path / key).write_text("0")
    made, opened, seen = [], [], []

    def invocation(ctx, member, machine):
        token = object()
        made.append(token)
        return token

    @contextmanager
    def opener(ctx, member, write, machine):
        work = Work(int(member.home.read_text(member.key)))
        extra = object()
        opened.append(extra)
        yield work, extra

    def pending(work, state):
        seen.append((state.key, state.invocation))
        return work.count < 2

    def action(work, state):
        work.count += 1

    def save(work, state, stopped):
        assert not stopped
        state.home.write_text(state.key, str(work.count))

    from hermes_upgrade.passes.api import Member

    def members(ctx):
        for key in ("one", "two"):
            yield Member(ctx.home, key)

    binding = Binding(
        opener, members=members, invocation=invocation, save=save, progress_key=lambda w: w.count
    )
    execute(tmp_path, binding, pending, action, datum_kind="family")
    assert [(tmp_path / key).read_text() for key in ("one", "two")] == ["2", "2"]
    assert len(made) == 3  # independent needed probe, then one per apply member
    assert seen == [("one", made[0]), ("one", made[1]), ("two", made[2]),
                    ("one", made[1]), ("one", made[1]), ("two", made[2]), ("two", made[2])]
    assert len(opened) == len(set(opened)) == len(seen) + 4


@pytest.mark.parametrize("outcome", ["stop", "raise", "success"])
def test_save_runs_after_stop_but_before_context_exit(tmp_path, outcome):
    (tmp_path / "one").write_text("0")
    events = []

    @contextmanager
    def opener(ctx, member, write, machine):
        try:
            yield Work(int(member.home.read_text(member.key))), None
        finally:
            if write:
                events.append("exit")

    def action(work, state):
        events.append("action")
        work.count = 1
        if outcome == "stop":
            state.stop("toy", "writer stopped")
        if outcome == "raise":
            raise ValueError("unexpected")

    def save(work, state, stopped):
        events.append(("save", stopped))
        if not stopped:
            state.home.write_text(state.key, str(work.count))

    binding = Binding(opener, save=save)
    if outcome == "raise":
        with pytest.raises(MigrationRolledBackError, match="unexpected"):
            execute(tmp_path, binding, lambda w, s: w.count == 0, action)
        assert events == ["action", "exit"]
    else:
        execute(tmp_path, binding, lambda w, s: w.count == 0, action)
        assert events == ["action", ("save", outcome == "stop"), "exit"]
    assert (tmp_path / "one").read_text() == ("1" if outcome == "success" else "0")


def execute(root, binding, pending, action, *, datum_kind="fixed"):
    target = "0.20.1"
    compiled = Registry({target: {"toy": (Slot("toy", None, target),)}},
                        {"toy": Pass("toy", "root", "file tree", datum_kind, "one")},
                        {"toy": binding}, [Variant("toy", target, pending, run=action)])
    install = discover(root)
    return run(install, [Migration("0.20.0", target, compiled.steps(target))],
               reporter=Mock(spec=Reporter), evidence=detect(install))
