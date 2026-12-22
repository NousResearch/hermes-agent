"""A cache miss is not pending work without a prompt request."""

from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import Member, PassState
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.prompt_index import BINDING
from hermes_upgrade.routines.skills_create_index import VARIANTS


def test_generations():
    assert [v.since for v in VARIANTS] == ["0.20.0", "0.21.5", "0.21.6", "0.22.6"]
    assert all(v.routine == "skills-create-index" for v in VARIANTS)


@pytest.mark.parametrize("variant", VARIANTS, ids=lambda v: v.since)
def test_no_cache_access(variant):
    home = Mock(spec=HomeView)
    member = Member(home, ".skills_prompt_snapshot.json")
    ctx = Mock(spec=StepContext, home=home)
    machine = Mock(spec=Machine)
    target = "0.20.1" if variant.since == "0.20.0" else variant.since
    for write in (False, True, False, True):
        with BINDING.open_work(ctx, member, write, machine) as (work, memory):
            state = PassState(target, home, member.key, memory, ctx, machine)
            assert variant.pending(work, state) is False
            if write:
                assert variant.run(work, state) is None
            assert not state.held
    assert not home.mock_calls and not ctx.mock_calls and not machine.mock_calls
