"""Guard: /bg agent construction must skip the post-turn memory/skill review fork.

One-off /bg runs deliver a single report; the review fork adds cost with no follow-on session.
Cron already passes ``skip_background_review=True`` for the same contract — this pins the /bg
call site so a move of agent construction does not silently re-enable the fork.
"""

import inspect

import pytest


def test_bg_agent_build_skips_background_review():
    from gateway.run_turn import GatewayTurnMixin

    inner = getattr(GatewayTurnMixin, "_run_background_task_inner", None)
    if inner is None:  # pragma: no cover - fails loudly if the bg path is renamed
        pytest.fail("_run_background_task_inner vanished — re-check where /bg builds its agent")
    src = inspect.getsource(inner)
    assert "AIAgent(" in src, "the /bg agent build moved out of this function"
    assert "skip_background_review=True" in src, (
        "/bg must not fork the post-turn review — restore the kwarg or document the change")


def test_cron_path_still_skips_background_review():
    """The precedent this patch follows; if cron ever drops it, the /bg pin needs re-justifying."""
    from cron import scheduler

    src = inspect.getsource(scheduler)
    assert "skip_background_review=True" in src
