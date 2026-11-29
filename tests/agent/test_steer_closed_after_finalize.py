"""A /steer arriving after the turn's last drain is refused, never buffered where nothing reads it.

The finalizer's ``_drain_leftover_steer`` is the turn's last drain. Before the buffer closed there,
``steer()`` kept answering True for the rest of the claim (memory sync, background-review spawn,
settlement), so a surface told its steer was delivered while the text sat in a buffer the next turn
would splice mid-history or drop. A False reply makes every surface queue it as the next prompt.
"""
from __future__ import annotations

import pytest

from tests.agent.test_steer import _bare_agent


def test_leftover_drain_hands_back_the_steer_then_refuses_new_ones():
    agent = _bare_agent()
    assert agent.steer("landed after the last tool batch") is True

    assert agent._drain_leftover_steer() == "landed after the last tool batch"

    assert agent.steer("arrived while the turn was settling") is False
    assert agent._drain_pending_steer() is None


def test_a_refused_steer_does_not_mark_the_turn_as_steered():
    agent = _bare_agent()
    agent._drain_leftover_steer()
    agent._turn_user_intervened = False

    agent.steer("too late")

    assert agent._turn_user_intervened is False


def test_reopen_steering_takes_steers_again_for_the_next_turn():
    agent = _bare_agent()
    agent._drain_leftover_steer()
    assert agent.steer("closed") is False

    agent.reopen_steering()

    assert agent.steer("next turn") is True
    assert agent._drain_pending_steer() == "next turn"


def test_a_mid_turn_drain_does_not_close_the_buffer():
    agent = _bare_agent()
    agent.steer("first")
    assert agent._drain_pending_steer() == "first"

    assert agent.steer("second") is True


@pytest.mark.parametrize("ticket", [None, "adm-1"])
def test_a_ticketed_steer_after_close_is_refused_so_the_admission_stays_queued(ticket):
    agent = _bare_agent()
    agent._drain_leftover_steer()

    assert agent.steer("queued prompt", ticket=ticket) is False
    assert agent.withdraw_steer(ticket) is False
