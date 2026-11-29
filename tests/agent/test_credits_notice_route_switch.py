"""A Nous credits line belongs to the Nous route: a ``/model`` switch off Nous clears it (in place, or through the
agent the switch rebuilt), a switch between Nous models keeps it."""

import time
from unittest.mock import MagicMock, patch

import pytest

from agent.credits_tracker import CreditsState
from tests.agent.test_primary_runtime_restore import _make_agent

NOUS_URL = "https://inference-api.nousresearch.com/v1"


@pytest.fixture
def depleted_nous_agent():
    agent = _make_agent(provider="nous", base_url=NOUS_URL)
    shown, cleared = [], []
    agent.notice_callback, agent.notice_clear_callback = shown.append, cleared.append
    agent._credits_notices_enabled_cache = True
    agent._credits_state = CreditsState(version=1, paid_access=False, captured_at=time.time(), from_header=True)
    with patch("agent.credits_tracker.is_free_tier_model", return_value=False), \
            patch("agent.credits_tracker.rewarm_pricing_before_depleted_notice", return_value=False):
        agent._emit_credits_notices()
        assert [n.key for n in shown] == ["credits.depleted"]
        yield agent, shown, cleared


def _switch(agent, model, provider, base_url):
    with patch("agent.model_metadata.get_model_context_length", return_value=131_072), \
            patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
        agent.switch_model(model, provider, api_key="sk-x", base_url=base_url)


def test_switch_off_nous_clears_the_credits_line_and_forgets_the_account_state(depleted_nous_agent):
    agent, shown, cleared = depleted_nous_agent
    _switch(agent, "other-model", "custom", "https://other.example/v1")
    assert cleared == ["credits.depleted"]
    assert agent.get_credits_state() is None
    agent._emit_credits_notices()  # the next turn on the new route has nothing to show
    assert [n.key for n in shown] == ["credits.depleted"]


def test_the_off_route_clear_is_scoped_to_the_session_that_left_nous(depleted_nous_agent):
    """Another session of the same viewer may still be on Nous and still need the line: the clear says it is this
    session's (a one-argument callback still gets the plain clear: the test above)."""
    agent, _shown, plain = depleted_nous_agent
    scoped = []
    agent.notice_clear_callback = lambda key, scope=None: scoped.append((key, scope))
    _switch(agent, "other-model", "custom", "https://other.example/v1")
    assert scoped == [("credits.depleted", "session")] and plain == []


def test_switch_between_nous_models_keeps_the_credits_line(depleted_nous_agent):
    agent, _shown, cleared = depleted_nous_agent
    _switch(agent, "Hermes-4-405B", "nous", NOUS_URL)
    assert cleared == [] and agent.get_credits_state().depleted


def test_an_agent_rebuilt_off_nous_clears_the_line_its_predecessor_showed():
    """The gateway retires the agent on ``/model``; the viewer still shows the old agent's line until the new
    agent's first turn clears it."""
    from agent.credits_tracker import seed_credits_at_session_start
    with patch("agent.credits_tracker.is_free_tier_model", return_value=False), \
            patch("agent.credits_tracker.rewarm_pricing_before_depleted_notice", return_value=False):
        retired = _make_agent(provider="nous", base_url=NOUS_URL)
        retired.notice_callback, retired.notice_clear_callback = (lambda _n: None), (lambda _k: None)
        retired._credits_notices_enabled_cache = True
        retired._credits_state = CreditsState(version=1, paid_access=False, captured_at=time.time(), from_header=True)
        retired._emit_credits_notices()
    agent = _make_agent(provider="custom", base_url="https://other.example/v1")
    agent.session_id = retired.session_id
    cleared = []
    agent.notice_callback, agent.notice_clear_callback = (lambda _n: None), cleared.append
    seed_credits_at_session_start(agent)
    seed_credits_at_session_start(agent)  # every turn calls it; the clear goes out once
    assert cleared == ["credits.depleted"]


def test_a_line_survives_a_rebuilt_nous_agent_that_does_not_reshow_it():
    """Nous agent A shows the line; rebuilt Nous agent B (fresh latch) re-evaluates without re-showing it; agent C
    off Nous still clears it, because only an explicit clear forgets a shown line."""
    from agent.credits_tracker import seed_credits_at_session_start
    depleted = CreditsState(version=1, paid_access=False, captured_at=time.time(), from_header=True)
    with patch("agent.credits_tracker.rewarm_pricing_before_depleted_notice", return_value=False):
        sid = None
        for free in (False, True):  # A: paid model shows it; B: a free model, so the policy stays silent
            with patch("agent.credits_tracker.is_free_tier_model", return_value=free):
                nous = _make_agent(provider="nous", base_url=NOUS_URL)
                nous.session_id = sid = sid or nous.session_id
                nous.notice_callback, nous.notice_clear_callback = (lambda _n: None), (lambda _k: None)
                nous._credits_notices_enabled_cache = True
                nous._credits_state = depleted
                nous._emit_credits_notices()
    off = _make_agent(provider="custom", base_url="https://other.example/v1")
    off.session_id = sid
    cleared = []
    off.notice_callback, off.notice_clear_callback = (lambda _n: None), cleared.append
    seed_credits_at_session_start(off)
    assert cleared == ["credits.depleted"]


def test_a_replaced_line_is_still_remembered_as_shown():
    """A band change clears and re-shows ``credits.usage`` in one pass; the viewer still shows it afterwards."""
    from agent.credits_tracker import forget_session_notices, remember_shown_notices
    remember_shown_notices("sid-replace", ["credits.usage"], [])
    remember_shown_notices("sid-replace", ["credits.usage"], ["credits.usage"])
    assert forget_session_notices("sid-replace") == {"credits.usage"}
